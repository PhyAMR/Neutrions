"""Persistence helpers for trained models and evaluation artifacts."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import optuna

from .config import json_safe, resolve_path
from .models.base import BaseModel


log = logging.getLogger("neutrions.artifacts")


def make_run_dir(model_name: str, config: dict) -> Path:
    """Create and return a timestamped output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = resolve_path(config["outputs"]["root"]) / model_name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    log.info("Run directory: %s", run_dir)
    return run_dir


def save_run_artifacts(
    run_dir: Path,
    model: BaseModel,
    calibrator: Any,
    threshold: float,
    metrics: dict,
    raw_test_metrics: dict,
    feature_names: list[str],
    resolved_params: dict,
    calibration_method: str,
    best_params: dict,
    study: optuna.Study | None,
    config: dict,
) -> None:
    """Persist the established model, calibrator, metrics, and study files."""
    if config["outputs"].get("save_model", True):
        if hasattr(model, "feature_names"):
            model.feature_names = list(feature_names)
        model.save(run_dir / "model")
        joblib.dump(calibrator, run_dir / "model" / "calibrator.joblib")
        manifest = {
            "feature_names": list(feature_names),
            "dtype": "float32",
            "calibration_method": calibration_method,
            "threshold": threshold,
            "resolved_params": resolved_params,
        }
        with (run_dir / "model" / "inference_config.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(json_safe(manifest), file, indent=2)

    if config["outputs"].get("save_metrics", True):
        with (run_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(
                json_safe({
                    "threshold": threshold,
                    "test_metrics": metrics,
                    "raw_test_metrics": raw_test_metrics,
                    "best_params": best_params,
                    "resolved_params": resolved_params,
                }),
                file,
                indent=2,
            )
        log.info("Metrics saved → %s/metrics.json", run_dir)

    if config["outputs"].get("save_study", True) and study is not None:
        study_records = [
            {"number": trial.number, "value": trial.value, "params": trial.params}
            for trial in study.trials
            if trial.value is not None
        ]
        with (run_dir / "optuna_study.json").open("w", encoding="utf-8") as file:
            json.dump(json_safe(study_records), file, indent=2)
        log.info("Optuna study saved → %s/optuna_study.json", run_dir)
