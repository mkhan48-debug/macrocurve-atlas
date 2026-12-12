"""Command-line interface for the complete MacroCurve Atlas workflow."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from typing import Any

from macrocurve import __version__
from macrocurve.live_pipeline import (
    audit_live_pipeline,
    evaluate_live_models,
    prepare_live_data,
    prepare_live_features,
    run_live_all,
    train_live_models,
)
from macrocurve.pipeline import (
    audit_pipeline,
    clean_generated,
    evaluate_models,
    prepare_data,
    prepare_features,
    run_all,
    train_models,
)


def _print(payload: Any) -> None:
    if hasattr(payload, "shape"):
        payload = {"rows": int(payload.shape[0]), "columns": int(payload.shape[1])}
    print(json.dumps(payload, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="macrocurve",
        description="Vintage-aware monetary-policy and yield-curve research",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data = subparsers.add_parser("data", help="prepare raw data")
    data.add_argument("--source", choices=("demo", "live"), default="demo")
    for command, help_text in (
        ("features", "build release-aware meeting features"),
        ("train", "run expanding-window model fits"),
        ("evaluate", "score the locked test predictions"),
        ("audit", "run leakage and provenance assertions"),
        ("all", "run data, features, training, evaluation, and audit"),
    ):
        action = subparsers.add_parser(command, help=help_text)
        action.add_argument("--source", choices=("demo", "live"), default="demo")
    subparsers.add_parser("clean", help="remove known generated demo artifacts")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    live = getattr(args, "source", "demo") == "live"
    commands: dict[str, Callable[[], Any]] = {
        "data": prepare_live_data if live else lambda: prepare_data(source="demo"),
        "features": prepare_live_features if live else prepare_features,
        "train": train_live_models if live else train_models,
        "evaluate": evaluate_live_models if live else evaluate_models,
        "audit": audit_live_pipeline if live else audit_pipeline,
        "all": run_live_all if live else run_all,
        "clean": clean_generated,
    }
    try:
        _print(commands[args.command]())
    except (ValueError, FileNotFoundError, AssertionError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
