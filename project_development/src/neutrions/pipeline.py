"""Linear training, calibration, evaluation, and persistence stages."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Optional, Type

import numpy as np
import optuna
import tensorflow as tf
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit

from .artifacts import make_run_dir, save_run_artifacts
from .config import configure_named_logger, load_config, resolve_path
from .dataset import load_false_training_pairs, load_training_pairs
from .evaluation import (
    evaluate,
    get_calibrator,
    optimal_asimov_threshold,
    optimal_cost_threshold,
    optimal_f1_threshold,
    optimal_fixed_efficiency_threshold,
    optimal_gmean_threshold,
    optimal_punzi_threshold,
    optimal_significance_threshold,
)
from .models.base import BaseModel
from .splitting import (
    SplitPlan,
    build_chronological_split_plan,
)


log = logging.getLogger("neutrions.pipeline")


def _load_data(
    config: dict,
    *,
    features_path: str | Path | None = None,
    labels_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, np.ndarray] | None]:
    X, y, feature_names, metadata = load_training_pairs(
        config,
        features_path=features_path,
        labels_path=labels_path,
    )
    log.info(
        "Data loaded: %d samples, %d features | "
        "positives: %d (%.1f%%) negatives: %d (%.1f%%)",
        len(X),
        len(feature_names),
        y.sum(),
        100 * y.mean(),
        (y == 0).sum(),
        100 * (1 - y.mean()),
    )
    return X, y, feature_names, metadata


def _load_false_training_data(
    config: dict,
    expected_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    X_false, y_false, metadata = load_false_training_pairs(
        config, expected_feature_names
    )
    if len(y_false) == 0:
        raise ValueError(
            "False-event training data is empty after false_ibd == 0 filtering."
        )
    return X_false, y_false, metadata


def _stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Stratified four-way split: train, validation, calibration, and test."""
    seed = config["data"]["random_seed"]
    ratios = config["data"]["splits"]

    test_size = ratios["test"]
    sss_test = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed,
    )
    rest_idx, test_idx = next(sss_test.split(X, y))
    X_rest, y_rest = X[rest_idx], y[rest_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    cal_size_of_rest = ratios["calibration"] / (1 - test_size)
    sss_cal = StratifiedShuffleSplit(
        n_splits=1,
        test_size=cal_size_of_rest,
        random_state=seed,
    )
    tv_idx, cal_idx = next(sss_cal.split(X_rest, y_rest))
    X_tv, y_tv = X_rest[tv_idx], y_rest[tv_idx]
    X_cal, y_cal = X_rest[cal_idx], y_rest[cal_idx]

    val_size_of_tv = ratios["val"] / (ratios["train"] + ratios["val"])
    sss_val = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_size_of_tv,
        random_state=seed,
    )
    train_idx, val_idx = next(sss_val.split(X_tv, y_tv))

    splits = {
        "train": (X_tv[train_idx], y_tv[train_idx]),
        "val": (X_tv[val_idx], y_tv[val_idx]),
        "calibration": (X_cal, y_cal),
        "test": (X_test, y_test),
    }
    for name, (X_split, y_split) in splits.items():
        log.info(
            "Split %-13s : %7d rows | pos=%.1f%%",
            name,
            len(X_split),
            100 * y_split.mean(),
        )
    return splits


def _build_splits(
    X: np.ndarray,
    y: np.ndarray,
    metadata: dict[str, np.ndarray] | None,
    config: dict,
    training_only_mask: np.ndarray | None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], SplitPlan | None, int | None]:
    """Build the configured split set and retain its shared split plan."""
    strategy = config["data"].get("split_strategy", "stratified_random")
    if strategy == "stratified_random":
        return _stratified_split(X, y, config), None, None
    if strategy != "chronological_time_blocks":
        raise ValueError(
            f"Unknown split strategy {strategy!r}. "
            "Choose 'stratified_random' or 'chronological_time_blocks'."
        )
    if metadata is None:
        raise ValueError("Chronological grouped splitting requires endpoint metadata.")

    parameters_path = resolve_path(config["data"]["parameters_path"])
    if not parameters_path.exists():
        raise FileNotFoundError(
            f"Preprocessing parameters not found: {parameters_path}. "
            "Regenerate processed data with the current preprocessing script."
        )
    with np.load(parameters_path) as parameters:
        time_origin = int(parameters["time_origin"])
    plan = build_chronological_split_plan(
        y,
        metadata,
        config,
        time_origin=time_origin,
        training_only_mask=training_only_mask,
    )
    return plan.materialize(X, y), plan, time_origin


def _run_hpo(
    model_cls: Type[BaseModel],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    config: dict,
) -> tuple[dict[str, Any], optuna.Study]:
    """Run seeded Optuna search using the model's parameter contract."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    hpo_config = config["optuna"]
    metric = hpo_config["metric"]
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]

    def objective(trial: optuna.Trial) -> float:
        params = model_cls.resolve_params(model_cls.suggest_params(trial))
        model = model_cls(params)
        model.fit(X_train, y_train, X_val, y_val, trial=trial)
        probabilities = model.predict_proba(X_val)
        scores = evaluate(y_val, probabilities, threshold=0.5)
        return scores[metric]

    sampler = optuna.samplers.TPESampler(seed=config["data"]["random_seed"])
    pruner = (
        optuna.pruners.MedianPruner()
        if hpo_config.get("pruning", True)
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(
        direction=hpo_config["direction"],
        sampler=sampler,
        pruner=pruner,
        study_name=hpo_config.get("study_name"),
        storage=hpo_config.get("storage"),
        load_if_exists=True,
    )
    log.info(
        "Starting HPO: %d trials, metric=%s, direction=%s …",
        hpo_config["n_trials"],
        metric,
        hpo_config["direction"],
    )
    study.optimize(
        objective,
        n_trials=hpo_config["n_trials"],
        timeout=hpo_config.get("timeout"),
        n_jobs=hpo_config.get("n_jobs", 1),
        show_progress_bar=False,
    )
    log.info(
        "HPO complete. Best %s=%.4f | params: %s",
        metric,
        study.best_value,
        study.best_params,
    )
    return study.best_params, study


def _select_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    config: dict,
) -> float:
    """Select the configured operating threshold from calibration scores."""
    threshold_config = config["threshold"]
    strategy = threshold_config["strategy"]
    n_steps = threshold_config.get("n_steps", 500)

    if strategy == "cost":
        threshold, best = optimal_cost_threshold(
            y_true,
            y_prob,
            fp_cost=threshold_config["fp_cost"],
            fn_cost=threshold_config["fn_cost"],
            n_steps=n_steps,
        )
        log.info("Threshold (cost strategy): %.4f  cost=%.1f", threshold, best)
    elif strategy == "f1":
        threshold, best = optimal_f1_threshold(y_true, y_prob, n_steps)
        log.info("Threshold (F1 strategy): %.4f  F1=%.4f", threshold, best)
    elif strategy == "gmean":
        threshold, best = optimal_gmean_threshold(y_true, y_prob, n_steps)
        log.info("Threshold (G-mean strategy): %.4f  G-mean=%.4f", threshold, best)
    elif strategy == "significance":
        threshold, best = optimal_significance_threshold(y_true, y_prob, n_steps)
        log.info(
            "Threshold (significance strategy): %.4f  significance=%.4f",
            threshold,
            best,
        )
    elif strategy == "asimov":
        threshold, best = optimal_asimov_threshold(y_true, y_prob, n_steps)
        log.info("Threshold (Asimov strategy): %.4f  Z_A=%.4f", threshold, best)
    elif strategy == "punzi":
        punzi_a = float(threshold_config.get("punzi_a", 3.0))
        threshold, best = optimal_punzi_threshold(
            y_true, y_prob, punzi_a=punzi_a, n_steps=n_steps
        )
        log.info("Threshold (Punzi strategy): %.4f  figure=%.4f", threshold, best)
    elif strategy == "fixed_efficiency":
        target_efficiency = float(threshold_config.get("target_efficiency", 0.95))
        threshold, best = optimal_fixed_efficiency_threshold(
            y_true,
            y_prob,
            target_efficiency=target_efficiency,
            n_steps=n_steps,
        )
        log.info(
            "Threshold (fixed-efficiency strategy): %.4f  recall=%.4f",
            threshold,
            best,
        )
    else:
        raise ValueError(
            f"Unknown threshold strategy {strategy!r}. "
            "Choose from: cost | f1 | gmean | significance | asimov | "
            "punzi | fixed_efficiency"
        )
    return threshold


def _oof_calibrated_probabilities(
    raw_probabilities: np.ndarray,
    y_true: np.ndarray,
    calibration_method: str,
    calibration_block_ids: np.ndarray,
) -> np.ndarray:
    """Generate grouped out-of-fold calibrated probabilities."""
    raw_probabilities = np.asarray(raw_probabilities, dtype=np.float64).ravel()
    y_true = np.asarray(y_true).ravel()
    calibration_block_ids = np.asarray(calibration_block_ids).ravel()
    if (
        len(raw_probabilities) != len(y_true)
        or len(y_true) != len(calibration_block_ids)
    ):
        raise ValueError("OOF calibration inputs must have identical row counts.")

    unique_blocks = np.unique(calibration_block_ids)
    oof = np.empty(len(y_true), dtype=np.float64)
    if len(unique_blocks) >= 2:
        n_splits = min(5, len(unique_blocks))
        if n_splits >= 2:
            folds = GroupKFold(n_splits=n_splits).split(
                raw_probabilities,
                y_true,
                groups=calibration_block_ids,
            )
            for train_indices, heldout_indices in folds:
                fold_calibrator = get_calibrator(calibration_method)
                if np.unique(y_true[train_indices]).size < 2:
                    oof[heldout_indices] = raw_probabilities[heldout_indices]
                else:
                    fold_calibrator.fit(
                        raw_probabilities[train_indices],
                        y_true[train_indices],
                    )
                    oof[heldout_indices] = fold_calibrator.predict(
                        raw_probabilities[heldout_indices]
                    )
            return oof

    cut = len(y_true) // 2
    if cut == 0 or cut == len(y_true):
        return raw_probabilities.copy()
    oof[:cut] = raw_probabilities[:cut]
    first_calibrator = get_calibrator(calibration_method)
    if np.unique(y_true[cut:]).size >= 2:
        first_calibrator.fit(raw_probabilities[cut:], y_true[cut:])
        oof[:cut] = first_calibrator.predict(raw_probabilities[:cut])
    oof[cut:] = raw_probabilities[cut:]
    second_calibrator = get_calibrator(calibration_method)
    if np.unique(y_true[:cut]).size >= 2:
        second_calibrator.fit(raw_probabilities[:cut], y_true[:cut])
        oof[cut:] = second_calibrator.predict(raw_probabilities[cut:])
    return oof


def _load_training_population(
    config: dict,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    dict[str, np.ndarray] | None,
    np.ndarray | None,
]:
    """Load on-time pairs and append sanitized off-time rows for training."""
    X, y, feature_names, metadata = _load_data(config)
    strategy = config["data"].get("split_strategy", "stratified_random")
    training_only_mask = None
    if config["data"].get("include_false_events", False):
        if strategy != "chronological_time_blocks":
            raise ValueError(
                "False-event augmentation requires split_strategy="
                "'chronological_time_blocks' to prevent shared-event leakage."
            )
        if metadata is None:
            raise ValueError(
                "False-event augmentation requires endpoint metadata for "
                "chronological splitting."
            )
        X_false, y_false, false_metadata = _load_false_training_data(
            config,
            feature_names,
        )
        if false_metadata.keys() != metadata.keys():
            raise ValueError(
                "On-time and false-event endpoint metadata schemas differ."
            )

        on_time_count = len(y)
        X = np.concatenate((X, X_false), axis=0)
        y = np.concatenate((y, y_false), axis=0)
        metadata = {
            key: np.concatenate((metadata[key], false_metadata[key]))
            for key in metadata
        }
        training_only_mask = np.concatenate((
            np.zeros(on_time_count, dtype=bool),
            np.ones(len(y_false), dtype=bool),
        ))
        log.info(
            "Added %d off-window pairs as training-only negative examples.",
            len(y_false),
        )
    return X, y, feature_names, metadata, training_only_mask


def _fit_final_model(
    model_cls: Type[BaseModel],
    params: dict,
    feature_names: list[str],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> BaseModel:
    """Fit the selected model on training rows with validation early stopping."""
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    log.info("Fitting final model on training data with validation early stopping …")
    model = model_cls(params)
    if hasattr(model, "feature_names"):
        model.feature_names = list(feature_names)
    model.fit(X_train, y_train, X_val, y_val)
    return model


def _calibrate_and_select_threshold(
    model: BaseModel,
    X_calibration: np.ndarray,
    y_calibration: np.ndarray,
    config: dict,
    calibration_block_ids: np.ndarray,
) -> tuple[Any, float, str]:
    """Select the threshold from grouped OOF scores, then fit final calibration."""
    calibration_config = config["calibration"]
    method = (
        calibration_config["method"]
        if len(y_calibration) >= calibration_config.get("min_isotonic_samples", 1000)
        else "platt"
    )
    log.info("Calibrating probabilities with %s …", method)
    calibrator = get_calibrator(method)
    raw_calibration = model.predict_proba(X_calibration)
    oof_probabilities = _oof_calibrated_probabilities(
        raw_calibration,
        y_calibration,
        method,
        calibration_block_ids,
    )
    threshold = _select_threshold(y_calibration, oof_probabilities, config)
    calibrator.fit(raw_calibration, y_calibration)
    return calibrator, threshold, method


def run(
    model_cls: Type[BaseModel],
    *,
    config_path: str | Path = "training.yaml",
    best_params: Optional[dict] = None,
    skip_hpo: bool = False,
) -> dict[str, Any]:
    """Execute the staged training, calibration, evaluation, and save pipeline."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = config["data"]["random_seed"]
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    X, y, feature_names, metadata, training_only_mask = _load_training_population(
        config
    )
    strategy = config["data"].get("split_strategy", "stratified_random")
    splits, split_plan, _ = _build_splits(
        X,
        y,
        metadata,
        config,
        training_only_mask,
    )
    X_calibration, y_calibration = splits["calibration"]
    X_test, y_test = splits["test"]

    study = None
    if best_params is not None:
        log.info("Using provided best_params — skipping HPO.")
        params = best_params
        raw_best_params = dict(best_params)
    elif skip_hpo:
        log.info("HPO skipped — using model defaults.")
        params = {}
        raw_best_params = {}
    else:
        params, study = _run_hpo(model_cls, splits, config)
        raw_best_params = dict(study.best_params)

    params = model_cls.resolve_params(params)
    resolved_params = dict(params)
    model = _fit_final_model(model_cls, params, feature_names, splits)

    if strategy == "chronological_time_blocks":
        if split_plan is None:
            raise AssertionError("Chronological execution requires a split plan.")
        calibration_block_ids = split_plan.calibration_block_ids
    else:
        calibration_block_ids = np.zeros(len(y_calibration), dtype=np.int64)
    calibrator, threshold, calibration_method = _calibrate_and_select_threshold(
        model,
        X_calibration,
        y_calibration,
        config,
        calibration_block_ids,
    )

    raw_test = model.predict_proba(X_test)
    calibrated_test = calibrator.predict(raw_test)
    metrics = evaluate(y_test, calibrated_test, threshold=threshold)
    raw_test_metrics = evaluate(y_test, raw_test, threshold=0.5)

    elapsed = time.perf_counter() - started
    log.info(
        "Test results — PR-AUC: %.4f  ROC-AUC: %.4f  "
        "F1: %.4f  MCC: %.4f  G-mean: %.4f  (threshold=%.3f)",
        metrics["pr_auc"],
        metrics["roc_auc"],
        metrics["f1"],
        metrics["mcc"],
        metrics["g_mean"],
        metrics["threshold"],
    )
    log.info("Total pipeline time: %.1f s", elapsed)

    run_dir = make_run_dir(model_cls.__name__, config)
    save_run_artifacts(
        run_dir,
        model,
        calibrator,
        threshold,
        metrics,
        raw_test_metrics,
        feature_names,
        resolved_params,
        calibration_method,
        raw_best_params,
        study,
        config,
    )
    return {
        "model": model,
        "calibrator": calibrator,
        "threshold": threshold,
        "metrics": metrics,
        "study": study,
        "run_dir": run_dir,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training the configured MLP."""
    parser = argparse.ArgumentParser(description="Train and evaluate the IBD classifier.")
    parser.add_argument(
        "--config",
        default=str(resolve_path("training.yaml")),
        help="Path to the YAML training configuration.",
    )
    parser.add_argument(
        "--skip-hpo",
        action="store_true",
        help="Skip Optuna search and use model defaults.",
    )
    args = parser.parse_args(argv)
    configure_named_logger(
        "neutrions",
        log_file=resolve_path("logs/trainer.log"),
    )
    from .models import MLPModel

    run(MLPModel, config_path=args.config, skip_hpo=args.skip_hpo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
