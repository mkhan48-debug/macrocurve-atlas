"""End-to-end orchestration for reproducible demo research runs."""

from __future__ import annotations

import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from macrocurve.config import ProjectPaths, load_yaml
from macrocurve.demo import DEMO_SEED, build_demo_features, generate_demo_data
from macrocurve.evaluation import (
    ModelRunMetadata,
    classification_metrics,
    regression_metrics,
    reliability_table,
    walk_forward_classification,
    walk_forward_regression,
)
from macrocurve.models import (
    MajorityClassClassifier,
    PersistenceRegressor,
    PreviousActionClassifier,
    build_elastic_net,
    build_gradient_boosting_classifier,
    build_gradient_boosting_regressor,
    build_multinomial_logit,
    build_ridge,
)

CLASSES = ("cut", "hold", "hike")
TEST_START = pd.Timestamp("2022-01-01")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def prepare_data(*, source: str = "demo", paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Prepare raw data.

    Demo mode is fully executable. Live clients are intentionally invoked by source-specific
    modules so users can freeze and review each external snapshot before feature generation.
    """

    paths = (paths or ProjectPaths()).ensure()
    if source != "demo":
        raise ValueError(
            "The integrated CLI accepts source='demo'. For live retrieval, use the typed "
            "clients in macrocurve.data, freeze the raw files, then run 'macrocurve features'."
        )
    return generate_demo_data(paths)


def prepare_features(paths: ProjectPaths | None = None) -> pd.DataFrame:
    paths = (paths or ProjectPaths()).ensure()
    return build_demo_features(paths)


def _segment(date: pd.Series) -> pd.Series:
    dates = pd.to_datetime(date)
    return pd.Series(
        np.select(
            [dates <= pd.Timestamp("2015-12-31"), dates <= pd.Timestamp("2021-12-31")],
            ["train", "validation"],
            default="locked_test",
        ),
        index=date.index,
    )


def _policy_specs(model_config: dict[str, Any]) -> list[tuple[str, str, list[str], Any, int]]:
    feature_sets = model_config["feature_sets"]
    yield_only = list(feature_sets["yield_only"])
    macro_only = list(feature_sets["macro_only"])
    full = list(feature_sets["full"])
    return [
        ("majority_baseline", "baseline", ["yield_2y"], MajorityClassClassifier(), 0),
        ("previous_action_baseline", "baseline", ["yield_2y"], PreviousActionClassifier(), 0),
        ("yield_only_logistic", "yield_only", yield_only, build_multinomial_logit(), 20),
        ("macro_only_logistic", "macro_only", macro_only, build_multinomial_logit(), 20),
        ("full_logistic", "full", full, build_multinomial_logit(), 20),
        (
            "gradient_boosting",
            "full",
            full,
            build_gradient_boosting_classifier(max_iter=80, max_leaf_nodes=9, min_samples_leaf=10),
            0,
        ),
    ]


def train_models(paths: ProjectPaths | None = None) -> dict[str, int]:
    """Fit chronological policy and yield models and save every out-of-sample forecast."""

    paths = (paths or ProjectPaths()).ensure()
    feature_path = paths.processed / "demo_meeting_features.csv"
    if not feature_path.exists():
        prepare_features(paths)
    frame = pd.read_csv(
        feature_path, parse_dates=["decision_date", "information_cutoff", "treasury_predictor_date"]
    )
    model_config = load_yaml("model.yaml")

    policy_predictions: list[pd.DataFrame] = []
    policy_folds: list[pd.DataFrame] = []
    for model_name, feature_set_name, features, estimator, calibration_size in _policy_specs(
        model_config
    ):
        result = walk_forward_classification(
            frame,
            feature_cols=features,
            estimator=estimator,
            min_train_size=60,
            classes=CLASSES,
            calibration_size=calibration_size,
            calibration_method="sigmoid",
        )
        prediction = result.predictions.copy()
        prediction["model"] = model_name
        prediction["feature_set"] = feature_set_name
        prediction["evaluation_segment"] = _segment(prediction["decision_date"])
        prediction["dataset_kind"] = "deterministic_synthetic_demo"
        policy_predictions.append(prediction)
        folds = result.folds.copy()
        folds["model"] = model_name
        folds["feature_set"] = feature_set_name
        policy_folds.append(folds)

    policy_output = pd.concat(policy_predictions, ignore_index=True)
    policy_output.to_csv(
        paths.processed / "demo_policy_predictions.csv", index=False, date_format="%Y-%m-%d"
    )
    pd.concat(policy_folds, ignore_index=True).to_csv(
        paths.processed / "demo_policy_folds.csv", index=False, date_format="%Y-%m-%d"
    )

    full_features = list(model_config["feature_sets"]["full"])
    regression_specs = [
        ("persistence", PersistenceRegressor(), 20),
        ("ridge", build_ridge(alpha=10.0), 24),
        ("elastic_net", build_elastic_net(alpha=0.02, l1_ratio=0.25), 24),
        (
            "gradient_boosting",
            build_gradient_boosting_regressor(max_iter=80, max_leaf_nodes=9, min_samples_leaf=10),
            24,
        ),
    ]
    regression_targets = list(model_config["regression"]["targets"])
    yield_predictions: list[pd.DataFrame] = []
    yield_folds: list[pd.DataFrame] = []
    for target in regression_targets:
        for model_name, estimator, calibration_size in regression_specs:
            result = walk_forward_regression(
                frame,
                feature_cols=full_features,
                target_col=target,
                date_col="decision_date",
                estimator=estimator,
                min_train_size=80,
                calibration_size=calibration_size,
                interval_alpha=0.20,
            )
            prediction = result.predictions.copy()
            prediction["model"] = model_name
            prediction["target"] = target
            prediction["horizon_business_days"] = 20
            prediction["evaluation_segment"] = _segment(prediction["decision_date"])
            prediction["dataset_kind"] = "deterministic_synthetic_demo"
            yield_predictions.append(prediction)
            folds = result.folds.copy()
            folds["model"] = model_name
            folds["target"] = target
            yield_folds.append(folds)

    yield_output = pd.concat(yield_predictions, ignore_index=True)
    yield_output.to_csv(
        paths.processed / "demo_yield_forecasts.csv", index=False, date_format="%Y-%m-%d"
    )
    pd.concat(yield_folds, ignore_index=True).to_csv(
        paths.processed / "demo_yield_folds.csv", index=False, date_format="%Y-%m-%d"
    )

    # Persist transparent final-demo fits for inspection, never as locked-test evidence.
    final_policy = build_multinomial_logit().fit(frame[full_features], frame["target_action_class"])
    joblib.dump(final_policy, paths.artifacts / "models" / "demo_full_logistic.joblib")
    scaled_coefficients = (
        pd.DataFrame(
            final_policy.named_steps["model"].coef_.T,
            index=full_features,
            columns=final_policy.named_steps["model"].classes_,
        )
        .rename_axis("feature")
        .reset_index()
    )
    scaled_coefficients.to_csv(paths.processed / "demo_policy_coefficients.csv", index=False)
    for target in regression_targets:
        model = build_ridge(alpha=10.0).fit(frame[full_features], frame[target])
        joblib.dump(model, paths.artifacts / "models" / f"demo_ridge_{target}.joblib")

    return {
        "policy_predictions": len(policy_output),
        "yield_predictions": len(yield_output),
        "policy_folds": sum(len(part) for part in policy_folds),
        "yield_folds": sum(len(part) for part in yield_folds),
    }


def evaluate_models(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Evaluate only the predeclared locked test period and save diagnostics."""

    paths = (paths or ProjectPaths()).ensure()
    policy_path = paths.processed / "demo_policy_predictions.csv"
    yield_path = paths.processed / "demo_yield_forecasts.csv"
    if not policy_path.exists() or not yield_path.exists():
        train_models(paths)
    policy = pd.read_csv(policy_path, parse_dates=["decision_date"])
    yields = pd.read_csv(yield_path, parse_dates=["decision_date"])

    policy_metrics: dict[str, Any] = {}
    for model_name, predictions in policy.loc[
        policy["evaluation_segment"] == "locked_test"
    ].groupby("model"):
        probabilities = predictions[[f"prob_{label}" for label in CLASSES]].to_numpy(float)
        policy_metrics[str(model_name)] = classification_metrics(
            predictions["actual"],
            predictions["prediction"],
            probabilities,
            labels=CLASSES,
        )

    regression_scorecard: dict[str, Any] = {}
    locked_yields = yields.loc[yields["evaluation_segment"] == "locked_test"]
    for (target, model_name), predictions in locked_yields.groupby(["target", "model"]):
        interval_kwargs: dict[str, Any] = {}
        if {"lower", "upper"}.issubset(predictions.columns) and predictions[
            ["lower", "upper"]
        ].notna().all().all():
            interval_kwargs = {"lower": predictions["lower"], "upper": predictions["upper"]}
        regression_scorecard[f"{target}:{model_name}"] = regression_metrics(
            predictions["actual"],
            predictions["prediction"],
            value_to_basis_points=1.0,
            **interval_kwargs,
        )

    metrics: dict[str, Any] = {
        "dataset_kind": "deterministic_synthetic_demo",
        "warning": "Synthetic demonstration results. Do not cite as historical performance.",
        "locked_test_start": TEST_START.date().isoformat(),
        "locked_test_end": str(policy["decision_date"].max().date()),
        "classification": policy_metrics,
        "regression": regression_scorecard,
    }
    _write_json(paths.processed / "demo_metrics.json", metrics)
    metric_rows: list[dict[str, Any]] = []
    for model_name, score in policy_metrics.items():
        for metric_name in (
            "balanced_accuracy",
            "macro_f1",
            "log_loss",
            "brier",
            "expected_calibration_error",
        ):
            metric_rows.append(
                {
                    "task": "policy",
                    "model": model_name,
                    "metric": metric_name,
                    "value": score[metric_name],
                    "dataset_kind": "deterministic_synthetic_demo",
                }
            )
    for key, score in regression_scorecard.items():
        target, model_name = key.split(":", 1)
        for metric_name, value in score.items():
            if metric_name == "n_observations":
                continue
            metric_rows.append(
                {
                    "task": "yield",
                    "model": model_name,
                    "target": target,
                    "metric": metric_name,
                    "value": value,
                    "dataset_kind": "deterministic_synthetic_demo",
                }
            )
    pd.DataFrame(metric_rows).to_csv(paths.processed / "demo_metrics.csv", index=False)

    full = policy.loc[
        (policy["model"] == "full_logistic") & (policy["evaluation_segment"] == "locked_test")
    ].copy()
    reliability = reliability_table(
        full["actual"],
        full[[f"prob_{label}" for label in CLASSES]].to_numpy(float),
        labels=CLASSES,
        n_bins=8,
    )
    reliability.to_csv(paths.processed / "demo_reliability.csv", index=False)

    rolling = locked_yields.copy()
    rolling["absolute_error_bp"] = (rolling["actual"] - rolling["prediction"]).abs()
    rolling = rolling.sort_values("decision_date")
    rolling["rolling_mae_8"] = rolling.groupby(["target", "model"])["absolute_error_bp"].transform(
        lambda values: values.rolling(8, min_periods=3).mean()
    )
    rolling.to_csv(paths.processed / "demo_rolling_errors.csv", index=False, date_format="%Y-%m-%d")

    manifest_path = paths.metadata / "source_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    run_records: list[dict[str, Any]] = []
    model_config = load_yaml("model.yaml")
    full_features = list(model_config["feature_sets"]["full"])
    for model_name, score in policy_metrics.items():
        run_records.append(
            ModelRunMetadata.capture(
                data_snapshot_id=str(manifest.get("data_snapshot_id", "unavailable")),
                train_end="2015-12-31",
                validation_end="2021-12-31",
                test_start=TEST_START,
                test_end=policy["decision_date"].max(),
                feature_set=full_features
                if "full" in model_name or model_name == "gradient_boosting"
                else ["see_model_config"],
                model_name=model_name,
                hyperparameters={"walk_forward": "expanding", "min_train_size": 60},
                random_seed=DEMO_SEED,
                metrics=score,
                repository=paths.root,
            ).as_dict()
        )
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    _write_json(
        paths.metadata / "model_runs.json", {"environment": environment, "runs": run_records}
    )
    return metrics


def audit_pipeline(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Run human-readable leakage and provenance assertions against saved artifacts."""

    paths = (paths or ProjectPaths()).ensure()
    feature_path = paths.processed / "demo_meeting_features.csv"
    audit_path = paths.processed / "demo_feature_audit.csv"
    if not feature_path.exists() or not audit_path.exists():
        prepare_features(paths)
    features = pd.read_csv(
        feature_path,
        parse_dates=["decision_date", "information_cutoff", "treasury_predictor_date"],
    )
    audit = pd.read_csv(
        audit_path,
        parse_dates=[
            "decision_date",
            "information_cutoff",
            "reference_period",
            "release_timestamp",
            "vintage_date",
        ],
    )
    checks = {
        "macro_releases_before_cutoff": bool(
            (audit["release_timestamp"] <= audit["information_cutoff"]).all()
        ),
        "macro_vintages_before_cutoff": bool(
            (audit["vintage_date"] <= audit["information_cutoff"]).all()
        ),
        "reference_periods_before_cutoff": bool(
            (audit["reference_period"] <= audit["information_cutoff"]).all()
        ),
        "treasury_predictors_before_decision": bool(
            (features["treasury_predictor_date"] < features["decision_date"]).all()
        ),
        "cutoffs_before_decision": bool(
            (features["information_cutoff"] < features["decision_date"]).all()
        ),
        "chronological_meetings": bool(features["decision_date"].is_monotonic_increasing),
        "no_duplicate_meeting_rows": bool(features["decision_date"].is_unique),
    }
    fold_paths = [
        paths.processed / "demo_policy_folds.csv",
        paths.processed / "demo_yield_folds.csv",
    ]
    for fold_path in fold_paths:
        if fold_path.exists():
            folds = pd.read_csv(fold_path, parse_dates=["forecast_date", "train_end"])
            checks[f"training_precedes_forecast:{fold_path.stem}"] = bool(
                (folds["train_end"] < folds["forecast_date"]).all()
            )
    prediction_path = paths.processed / "demo_policy_predictions.csv"
    if prediction_path.exists():
        predictions = pd.read_csv(prediction_path)
        probability_sum = predictions[[f"prob_{label}" for label in CLASSES]].sum(axis=1)
        checks["policy_probabilities_sum_to_one"] = bool(
            np.allclose(probability_sum, 1.0, atol=1e-7)
        )
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "meeting_rows": len(features),
        "audit_rows": len(audit),
        "checked_at": datetime.now(UTC).isoformat(),
    }
    _write_json(paths.metadata / "audit_report.json", report)
    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"Leakage audit failed: {failed}")
    return report


def run_all(paths: ProjectPaths | None = None) -> dict[str, Any]:
    paths = (paths or ProjectPaths()).ensure()
    manifest = prepare_data(paths=paths)
    features = prepare_features(paths)
    trained = train_models(paths)
    metrics = evaluate_models(paths)
    audit = audit_pipeline(paths)
    return {
        "snapshot_id": manifest["data_snapshot_id"],
        "meeting_rows": len(features),
        **trained,
        "metrics_file": str(paths.processed / "demo_metrics.json"),
        "audit_passed": audit["passed"],
        "dataset_kind": metrics["dataset_kind"],
    }


def clean_generated(paths: ProjectPaths | None = None) -> list[str]:
    """Remove only known generated demo artifacts, preserving checked-in source files."""

    paths = (paths or ProjectPaths()).ensure()
    removed: list[str] = []
    for directory in (
        paths.raw,
        paths.interim,
        paths.processed,
        paths.metadata,
        paths.artifacts / "models",
        paths.artifacts / "figures",
    ):
        if not directory.exists():
            continue
        for path in directory.iterdir():
            if path.name == ".gitkeep" or not path.is_file():
                continue
            path.unlink()
            removed.append(str(path.relative_to(paths.root)))
    for path in (
        paths.root / "reports" / "research_memo.pdf",
        paths.root / "slides" / "macrocurve_atlas.pdf",
    ):
        if path.exists() and path.is_file():
            path.unlink()
            removed.append(str(path.relative_to(paths.root)))
    build_dir = paths.root / "work" / "artifacts"
    if build_dir.exists():
        shutil.rmtree(build_dir)
        removed.append(str(build_dir.relative_to(paths.root)))
    return removed
