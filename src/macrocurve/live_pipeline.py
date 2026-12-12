"""End-to-end orchestration for the frozen real-data research experiment."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from macrocurve.config import ProjectPaths, load_yaml
from macrocurve.data.fomc import FOMCClient
from macrocurve.data.rtdsm import RTDSMClient
from macrocurve.data.schemas import validate_macro_observations
from macrocurve.data.treasury import TreasuryArchiveClient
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
from macrocurve.research import LiveRunConfig, assemble_research_dataset

CLASSES = ("cut", "hold", "hike")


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


def _load_live_inputs(paths: ProjectPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    macro_path = paths.interim / "live_macro_observations.parquet"
    curve_path = paths.processed / "treasury_curve.parquet"
    policy_path = paths.processed / "policy_events.csv"
    missing = [path for path in (macro_path, curve_path, policy_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing live inputs; run `macrocurve data --source live` first: "
            + ", ".join(str(path) for path in missing)
        )
    return (
        pd.read_parquet(macro_path),
        pd.read_parquet(curve_path),
        pd.read_csv(policy_path),
    )


def prepare_live_data(
    paths: ProjectPaths | None = None,
    *,
    start_year: int = 1994,
    end_year: int = 2024,
) -> dict[str, Any]:
    """Download and freeze the official sources for the historical experiment."""

    if end_year > 2024:
        raise ValueError("The consolidated Treasury archive is frozen through 2024")
    paths = (paths or ProjectPaths()).ensure()
    raw_live = paths.raw / "live"
    raw_live.mkdir(parents=True, exist_ok=True)
    retrieved_at = pd.Timestamp(datetime.now(UTC))

    macro, macro_sources = RTDSMClient().fetch_all(
        start_vintage=f"{start_year - 1}-01-01",
        end_vintage=f"{end_year}-12-31",
        raw_directory=raw_live / "rtdsm",
        retrieved_at=retrieved_at,
    )
    events, effective_rate, policy_sources = FOMCClient().fetch(
        start_year=start_year,
        end_year=end_year,
        raw_directory=raw_live / "fomc",
    )
    macro = validate_macro_observations(pd.concat([macro, effective_rate], ignore_index=True))
    curve, treasury_source = TreasuryArchiveClient().fetch(
        start=f"{start_year - 1}-01-01",
        end=f"{end_year}-12-31",
        raw_path=raw_live / "treasury_yield_curve_1990_2024.csv",
    )

    macro.to_parquet(paths.interim / "live_macro_observations.parquet", index=False)
    macro.to_parquet(paths.processed / "macro_vintages.parquet", index=False)
    curve.to_parquet(paths.processed / "treasury_curve.parquet", index=False)
    events.to_csv(paths.processed / "policy_events.csv", index=False, date_format="%Y-%m-%d")

    sources = [*macro_sources, *policy_sources, treasury_source]
    identity = hashlib.sha256(
        "".join(sorted(str(source["sha256"]) for source in sources)).encode("utf-8")
    ).hexdigest()[:16]
    manifest = {
        "data_snapshot_id": f"macrocurve-live-{identity}",
        "snapshot_id": f"macrocurve-live-{identity}",
        "dataset_kind": "historical_point_in_time",
        "retrieved_at": retrieved_at.isoformat(),
        "coverage": {
            "start_year": start_year,
            "end_year": end_year,
            "policy_events": len(events),
            "macro_revision_rows": len(macro),
            "treasury_curve_rows": len(curve),
        },
        "cutoff_convention": "23:59:59 ET on the prior business day",
        "sources": sources,
        "limitations": [
            "RTDSM quarterly vintage columns are conservatively timestamped at mid-quarter.",
            "RTDSM monthly vintage columns are conservatively timestamped on day 15.",
            "The consolidated Treasury archive used by this frozen experiment ends in 2024.",
        ],
    }
    _write_json(paths.metadata / "source_manifest.json", manifest)
    return manifest


def prepare_live_features(paths: ProjectPaths | None = None) -> pd.DataFrame:
    """Assemble auditable, pre-decision features and realized market targets."""

    paths = (paths or ProjectPaths()).ensure()
    macro, curve, events = _load_live_inputs(paths)
    base = LiveRunConfig.from_project_configs()
    config = replace(
        base,
        require_complete_macro_snapshot=False,
        test_end="2024-12-31",
    )
    dataset = assemble_research_dataset(macro, curve, events, config=config)
    features = dataset.meeting_features
    features.to_csv(paths.processed / "meeting_features.csv", index=False, date_format="%Y-%m-%d")
    dataset.macro_vintage_audit.to_parquet(paths.processed / "audit_trail.parquet", index=False)
    dataset.treasury_curve_audit.to_parquet(
        paths.processed / "treasury_audit.parquet", index=False
    )
    features[
        ["treasury_predictor_date", "curve_level", "curve_slope", "curve_curvature"]
    ].rename(columns={"treasury_predictor_date": "date"}).to_csv(
        paths.processed / "curve_factors.csv", index=False, date_format="%Y-%m-%d"
    )
    run_manifest = dataset.manifest()
    _write_json(paths.processed / "run_manifest.json", run_manifest)
    return features


def _segment(value: pd.Series) -> pd.Series:
    dates = pd.to_datetime(value)
    return pd.Series(
        np.select(
            [dates <= pd.Timestamp("2015-12-31"), dates <= pd.Timestamp("2021-12-31")],
            ["train", "validation"],
            default="locked_test",
        ),
        index=value.index,
    )


def _policy_specs(model_config: dict[str, Any]) -> list[tuple[str, str, list[str], Any, int]]:
    sets = model_config["feature_sets"]
    return [
        ("majority_baseline", "baseline", ["yield_2y"], MajorityClassClassifier(), 0),
        (
            "previous_action_baseline",
            "baseline",
            ["yield_2y"],
            PreviousActionClassifier(),
            0,
        ),
        (
            "yield_only_logistic",
            "yield_only",
            list(sets["yield_only"]),
            build_multinomial_logit(),
            20,
        ),
        (
            "macro_only_logistic",
            "macro_only",
            list(sets["macro_only"]),
            build_multinomial_logit(),
            20,
        ),
        ("full_logistic", "full", list(sets["full"]), build_multinomial_logit(), 20),
        (
            "gradient_boosting",
            "full",
            list(sets["full"]),
            build_gradient_boosting_classifier(
                max_iter=80, max_leaf_nodes=9, min_samples_leaf=10
            ),
            0,
        ),
    ]


def train_live_models(paths: ProjectPaths | None = None) -> dict[str, int]:
    """Generate strictly chronological forecasts from the real feature table."""

    paths = (paths or ProjectPaths()).ensure()
    feature_path = paths.processed / "meeting_features.csv"
    if not feature_path.exists():
        prepare_live_features(paths)
    frame = pd.read_csv(feature_path, parse_dates=["decision_date"])
    config = load_yaml("model.yaml")

    policy_predictions: list[pd.DataFrame] = []
    policy_folds: list[pd.DataFrame] = []
    for model_name, feature_set, features, estimator, calibration_size in _policy_specs(config):
        result = walk_forward_classification(
            frame,
            feature_cols=features,
            estimator=estimator,
            min_train_size=60,
            classes=CLASSES,
            outcome_available_col="policy_target_available_date",
            calibration_size=calibration_size,
            calibration_method="sigmoid",
        )
        prediction = result.predictions.copy()
        prediction["model"] = model_name
        prediction["feature_set"] = feature_set
        prediction["evaluation_segment"] = _segment(prediction["decision_date"])
        prediction["dataset_kind"] = "historical_point_in_time"
        policy_predictions.append(prediction)
        fold = result.folds.copy()
        fold["model"] = model_name
        fold["feature_set"] = feature_set
        policy_folds.append(fold)

    full_features = list(config["feature_sets"]["full"])
    regression_specs = [
        ("persistence", PersistenceRegressor(), 20),
        ("ridge", build_ridge(alpha=10.0), 24),
        ("elastic_net", build_elastic_net(alpha=0.02, l1_ratio=0.25), 24),
        (
            "gradient_boosting",
            build_gradient_boosting_regressor(
                max_iter=80, max_leaf_nodes=9, min_samples_leaf=10
            ),
            24,
        ),
    ]
    yield_predictions: list[pd.DataFrame] = []
    yield_folds: list[pd.DataFrame] = []
    for target in config["regression"]["targets"]:
        for model_name, estimator, calibration_size in regression_specs:
            result = walk_forward_regression(
                frame,
                feature_cols=full_features,
                target_col=target,
                date_col="decision_date",
                estimator=estimator,
                min_train_size=80,
                outcome_available_col="yield_target_available_date",
                calibration_size=calibration_size,
                interval_alpha=0.20,
            )
            prediction = result.predictions.copy()
            prediction["model"] = model_name
            prediction["target"] = target
            prediction["horizon_business_days"] = 20
            prediction["evaluation_segment"] = _segment(prediction["decision_date"])
            prediction["dataset_kind"] = "historical_point_in_time"
            yield_predictions.append(prediction)
            fold = result.folds.copy()
            fold["model"] = model_name
            fold["target"] = target
            yield_folds.append(fold)

    policy = pd.concat(policy_predictions, ignore_index=True)
    yields = pd.concat(yield_predictions, ignore_index=True)
    policy.to_csv(paths.processed / "policy_predictions.csv", index=False, date_format="%Y-%m-%d")
    yields.to_csv(paths.processed / "yield_forecasts.csv", index=False, date_format="%Y-%m-%d")
    pd.concat(policy_folds, ignore_index=True).to_csv(
        paths.processed / "policy_folds.csv", index=False, date_format="%Y-%m-%d"
    )
    pd.concat(yield_folds, ignore_index=True).to_csv(
        paths.processed / "yield_folds.csv", index=False, date_format="%Y-%m-%d"
    )

    final_policy = build_multinomial_logit().fit(
        frame[full_features], frame["target_action_class"]
    )
    joblib.dump(final_policy, paths.artifacts / "models" / "live_full_logistic.joblib")
    coefficients = pd.DataFrame(
        final_policy.named_steps["model"].coef_.T,
        index=full_features,
        columns=final_policy.named_steps["model"].classes_,
    ).rename_axis("feature")
    coefficients.reset_index().to_csv(
        paths.processed / "policy_coefficients.csv", index=False
    )
    return {
        "policy_predictions": len(policy),
        "yield_predictions": len(yields),
        "policy_folds": sum(len(part) for part in policy_folds),
        "yield_folds": sum(len(part) for part in yield_folds),
    }


def evaluate_live_models(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Score only the predeclared 2022-2024 locked test period."""

    paths = (paths or ProjectPaths()).ensure()
    policy_path = paths.processed / "policy_predictions.csv"
    yield_path = paths.processed / "yield_forecasts.csv"
    if not policy_path.exists() or not yield_path.exists():
        train_live_models(paths)
    policy = pd.read_csv(policy_path, parse_dates=["decision_date"])
    yields = pd.read_csv(yield_path, parse_dates=["decision_date"])
    locked_policy = policy.loc[policy["evaluation_segment"] == "locked_test"]
    locked_yields = yields.loc[yields["evaluation_segment"] == "locked_test"]
    if locked_policy.empty or locked_yields.empty:
        raise ValueError("The locked test period contains no forecasts")

    policy_metrics: dict[str, Any] = {}
    for model_name, predictions in locked_policy.groupby("model"):
        probabilities = predictions[[f"prob_{label}" for label in CLASSES]].to_numpy(float)
        policy_metrics[str(model_name)] = classification_metrics(
            predictions["actual"],
            predictions["prediction"],
            probabilities,
            labels=CLASSES,
        )
    regression_scorecard: dict[str, Any] = {}
    for (target, model_name), predictions in locked_yields.groupby(["target", "model"]):
        interval: dict[str, Any] = {}
        if {"lower", "upper"}.issubset(predictions.columns) and predictions[
            ["lower", "upper"]
        ].notna().all().all():
            interval = {"lower": predictions["lower"], "upper": predictions["upper"]}
        regression_scorecard[f"{target}:{model_name}"] = regression_metrics(
            predictions["actual"],
            predictions["prediction"],
            value_to_basis_points=1.0,
            **interval,
        )
    metrics = {
        "dataset_kind": "historical_point_in_time",
        "locked_test_start": "2022-01-01",
        "locked_test_end": str(locked_policy["decision_date"].max().date()),
        "n_locked_policy_events": int(locked_policy["decision_date"].nunique()),
        "classification": policy_metrics,
        "regression": regression_scorecard,
    }
    _write_json(paths.processed / "metrics.json", metrics)

    rows: list[dict[str, Any]] = []
    for model_name, score in policy_metrics.items():
        for metric_name in (
            "balanced_accuracy",
            "macro_f1",
            "log_loss",
            "brier",
            "expected_calibration_error",
        ):
            rows.append(
                {
                    "task": "policy",
                    "model": model_name,
                    "metric": metric_name,
                    "value": score[metric_name],
                    "dataset_kind": "historical_point_in_time",
                }
            )
    for key, score in regression_scorecard.items():
        target, model_name = key.split(":", 1)
        for metric_name, value in score.items():
            if metric_name == "n_observations":
                continue
            rows.append(
                {
                    "task": "yield",
                    "model": model_name,
                    "target": target,
                    "metric": metric_name,
                    "value": value,
                    "dataset_kind": "historical_point_in_time",
                }
            )
    pd.DataFrame(rows).to_csv(paths.processed / "evaluation_metrics.csv", index=False)
    full = locked_policy.loc[locked_policy["model"] == "full_logistic"]
    reliability_table(
        full["actual"],
        full[[f"prob_{label}" for label in CLASSES]].to_numpy(float),
        labels=CLASSES,
        n_bins=8,
    ).to_csv(paths.processed / "reliability.csv", index=False)
    rolling = locked_yields.copy()
    rolling["absolute_error_bp"] = (rolling["actual"] - rolling["prediction"]).abs()
    rolling = rolling.sort_values("decision_date")
    rolling["rolling_mae_8"] = rolling.groupby(["target", "model"])[
        "absolute_error_bp"
    ].transform(lambda values: values.rolling(8, min_periods=3).mean())
    rolling.to_csv(paths.processed / "rolling_errors.csv", index=False, date_format="%Y-%m-%d")

    manifest = json.loads((paths.metadata / "source_manifest.json").read_text(encoding="utf-8"))
    config = load_yaml("model.yaml")
    records = []
    for model_name, score in policy_metrics.items():
        records.append(
            ModelRunMetadata.capture(
                data_snapshot_id=manifest["data_snapshot_id"],
                train_end="2015-12-31",
                validation_end="2021-12-31",
                test_start="2022-01-01",
                test_end=locked_policy["decision_date"].max(),
                feature_set=list(config["feature_sets"]["full"]),
                model_name=model_name,
                hyperparameters={"walk_forward": "expanding", "min_train_size": 60},
                random_seed=int(config["random_seed"]),
                metrics=score,
                repository=paths.root,
            ).as_dict()
        )
    _write_json(
        paths.metadata / "model_runs.json",
        {
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "created_at": datetime.now(UTC).isoformat(),
            },
            "runs": records,
        },
    )
    return metrics


def audit_live_pipeline(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Re-run source, cutoff, target-availability and fold-order assertions."""

    paths = (paths or ProjectPaths()).ensure()
    feature_path = paths.processed / "meeting_features.csv"
    audit_path = paths.processed / "audit_trail.parquet"
    if not feature_path.exists() or not audit_path.exists():
        prepare_live_features(paths)
    features = pd.read_csv(feature_path)
    audit = pd.read_parquet(audit_path)
    release = pd.to_datetime(audit["release_timestamp"], utc=True)
    cutoff = pd.to_datetime(audit["information_cutoff"], utc=True)
    checks = {
        "macro_releases_before_cutoff": bool((release <= cutoff).all()),
        "treasury_predictors_before_decision": bool(
            (
                pd.to_datetime(features["treasury_predictor_date"])
                < pd.to_datetime(features["decision_date"])
            ).all()
        ),
        "yield_targets_after_decision": bool(
            (
                pd.to_datetime(features.loc[features["yield_targets_complete"], "yield_target_date"])
                >= pd.to_datetime(
                    features.loc[features["yield_targets_complete"], "decision_date"]
                )
            ).all()
        ),
        "chronological_meetings": bool(
            pd.to_datetime(features["decision_date"]).is_monotonic_increasing
        ),
        "no_duplicate_meeting_rows": bool(features["decision_date"].is_unique),
        "dataset_is_real": bool(features["dataset_kind"].eq("live_point_in_time").all()),
    }
    for name in ("policy_folds.csv", "yield_folds.csv"):
        path = paths.processed / name
        if path.exists():
            fold = pd.read_csv(path)
            checks[f"training_precedes_forecast:{path.stem}"] = bool(
                (pd.to_datetime(fold["train_end"]) < pd.to_datetime(fold["forecast_date"])).all()
            )
    predictions = paths.processed / "policy_predictions.csv"
    if predictions.exists():
        frame = pd.read_csv(predictions)
        sums = frame[[f"prob_{label}" for label in CLASSES]].sum(axis=1)
        checks["policy_probabilities_sum_to_one"] = bool(np.allclose(sums, 1.0, atol=1e-7))
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "meeting_rows": len(features),
        "audit_rows": len(audit),
        "checked_at": datetime.now(UTC).isoformat(),
    }
    _write_json(paths.metadata / "audit_report.json", report)
    if not report["passed"]:
        raise AssertionError(
            "Live pipeline audit failed: "
            + ", ".join(name for name, passed in checks.items() if not passed)
        )
    return report


def run_live_all(paths: ProjectPaths | None = None) -> dict[str, Any]:
    paths = (paths or ProjectPaths()).ensure()
    manifest = prepare_live_data(paths)
    features = prepare_live_features(paths)
    trained = train_live_models(paths)
    metrics = evaluate_live_models(paths)
    audit = audit_live_pipeline(paths)
    return {
        "snapshot_id": manifest["data_snapshot_id"],
        "meeting_rows": len(features),
        **trained,
        "metrics_file": str(paths.processed / "metrics.json"),
        "audit_passed": audit["passed"],
        "dataset_kind": metrics["dataset_kind"],
    }
