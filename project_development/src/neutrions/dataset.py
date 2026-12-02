"""Shared schemas and row-aligned readers for processed paired-event data."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import resolve_path
from .features import DERIVED_FEATURE_SOURCES, augment_derived_features


log = logging.getLogger("neutrions.dataset")

_INDIVIDUAL_BASE = ("t", "E", "x", "y", "z", "r", "r2", "phi", "D")
EVENTS_INDIV_COLS = [
    *(f"{name}_1" for name in _INDIVIDUAL_BASE),
    *(f"{name}_2" for name in _INDIVIDUAL_BASE),
    "dwall_1",
    "dwall_2",
]
EVENTS_DELTA_COLS = [f"d{name}" for name in _INDIVIDUAL_BASE] + ["dR"]
EVENTS_COUNTS_COLS = [
    "k_window", "dt_shifted", "n_before", "n_on", "n_gap",
    "n_in_window", "is_dc",
]
EVENTS_FEATURE_COLS = EVENTS_INDIV_COLS + EVENTS_DELTA_COLS + EVENTS_COUNTS_COLS
EVENTS_LABEL_COLS = [
    "event_id_1", "event_id_2",
    "time_block_id_1", "time_block_id_2",
    "pair_id_1", "pair_id_2",
    "label_1", "label_2",
    "label_name_1", "label_name_2",
    "is_ibd", "false_ibd", "pair_type",
]

TOTAL_FEATURE_COLS = [
    "time", "energy", "x", "y", "z", "r", "r2", "phi", "distance",
]
TOTAL_LABEL_COLS = [
    "pair_id", "label", "label_name", "event_id", "time_block_id",
]
PAIRED_FEATURE_COLUMNS = frozenset(EVENTS_FEATURE_COLS)
PAIRED_LABEL_COLUMNS = frozenset(EVENTS_LABEL_COLS)
FEATURE_COLUMNS = frozenset((*TOTAL_FEATURE_COLS, *EVENTS_FEATURE_COLS))
LABEL_COLUMNS = frozenset((*TOTAL_LABEL_COLS, *EVENTS_LABEL_COLS))

RAW_DIR = resolve_path("data/raw/training")
PROCESSED_DIR = resolve_path("data/processed")
RAW_FILES = {
    "events": RAW_DIR / "events.parquet",
    "truth": RAW_DIR / "truth.parquet",
}
PROCESSED_FILES = {
    "total_features": PROCESSED_DIR / "total_features.parquet",
    "total_labels": PROCESSED_DIR / "total_labels.parquet",
    "events_features": PROCESSED_DIR / "events_features.parquet",
    "events_labels": PROCESSED_DIR / "events_labels.parquet",
    "false_events_features": PROCESSED_DIR / "false_events_features.parquet",
    "false_events_labels": PROCESSED_DIR / "false_events_labels.parquet",
    "parameters": PROCESSED_DIR / "parameters.npz",
}


def read_parquet(
    path: str | Path,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read a Parquet table with optional column projection."""
    parquet_path = resolve_path(path)
    projected_columns = list(columns) if columns is not None else None
    return pq.read_table(parquet_path, columns=projected_columns).to_pandas()


def select_feature_columns(
    feature_path: str | Path,
    include: Sequence[str] | None,
    exclude: Sequence[str] | None = None,
) -> list[str]:
    """Resolve ordered model features against a Parquet schema."""
    path = resolve_path(feature_path)
    available = pq.read_schema(path).names
    excluded = set(exclude or ())
    if include:
        missing = [
            name for name in include
            if name not in available and name not in DERIVED_FEATURE_SOURCES
        ]
        if missing:
            raise ValueError(
                f"Configured feature columns are missing from {path}: "
                + ", ".join(missing)
            )
        selected = [name for name in include if name not in excluded]
    else:
        selected = [name for name in available if name not in excluded]
    if not selected:
        raise ValueError("Feature selection produced no model input columns.")
    return selected


def read_pair_table(
    feature_path: str | Path,
    label_path: str | Path,
    *,
    feature_columns: Sequence[str] | None = None,
    label_columns: Sequence[str] | None = None,
    auxiliary_feature_columns: Sequence[str] = (),
    optional_label_columns: Sequence[str] = (),
    sample: int | None = None,
    random_state: int = 42,
    sanitize_false_ibd: bool = False,
) -> pd.DataFrame:
    """Read projected, row-aligned paired features and labels.

    Feature columns retain the caller's requested order. Auxiliary columns
    are appended only when not already requested. Sampling occurs after the
    aligned tables are joined, matching the prior diagnostics behavior.
    """
    feature_path = resolve_path(feature_path)
    label_path = resolve_path(label_path)
    feature_schema = pq.read_schema(feature_path).names
    label_schema = pq.read_schema(label_path).names

    selected_features = (
        list(feature_columns) if feature_columns is not None else list(feature_schema)
    )
    auxiliary_features = [
        name for name in auxiliary_feature_columns if name not in selected_features
    ]
    requested_features = selected_features + auxiliary_features
    missing_features = [
        name for name in requested_features
        if name not in feature_schema and name not in DERIVED_FEATURE_SOURCES
    ]
    if missing_features:
        raise ValueError(
            f"Required feature columns are missing from {feature_path}: "
            + ", ".join(missing_features)
        )

    source_columns: list[str] = []
    for name in requested_features:
        sources = DERIVED_FEATURE_SOURCES.get(name, (name,))
        for source in sources:
            if source not in source_columns:
                source_columns.append(source)
    missing_sources = [name for name in source_columns if name not in feature_schema]
    if missing_sources:
        raise ValueError(
            f"Required feature source columns are missing from {feature_path}: "
            + ", ".join(missing_sources)
        )

    required_labels = list(label_columns) if label_columns is not None else list(label_schema)
    missing_labels = [name for name in required_labels if name not in label_schema]
    if missing_labels:
        raise ValueError(
            f"Required label columns are missing from {label_path}: "
            + ", ".join(missing_labels)
        )
    projected_labels = required_labels + [
        name for name in optional_label_columns
        if name in label_schema and name not in required_labels
    ]
    if (
        sanitize_false_ibd
        and "false_ibd" in label_schema
        and "false_ibd" not in projected_labels
    ):
        projected_labels.append("false_ibd")

    features = read_parquet(feature_path, columns=source_columns)
    labels = read_parquet(label_path, columns=projected_labels)
    if len(features) != len(labels):
        raise ValueError(
            f"Features and labels row counts differ: {len(features)} != {len(labels)}."
        )

    features = augment_derived_features(features, requested_features)
    features = features[requested_features]
    data = pd.concat(
        (features.reset_index(drop=True), labels.reset_index(drop=True)),
        axis=1,
    )
    if sample is not None:
        if sample <= 0:
            raise ValueError("sample must be a positive integer.")
        if len(data) > sample:
            data = data.sample(
                n=sample,
                random_state=random_state,
            ).reset_index(drop=True)

    if sanitize_false_ibd:
        if "false_ibd" in data.columns:
            keep = data["false_ibd"].to_numpy() == 0
            dropped = int((~keep).sum())
            log.info("Dropped %d off-time rows where false_ibd != 0.", dropped)
            data = data.loc[keep].reset_index(drop=True)
        else:
            log.warning(
                "Off-time labels have no false_ibd column; only target-label "
                "validation can sanitize this dataset."
            )
    return data


def load_training_pairs(
    config: dict[str, Any],
    *,
    features_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    sanitize_false_ibd: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, np.ndarray] | None]:
    """Load ordered training features, binary targets, and split metadata."""
    data_config = config["data"]
    feature_path = resolve_path(features_path or data_config["features_path"])
    label_path = resolve_path(labels_path or data_config["labels_path"])
    feature_names = select_feature_columns(
        feature_path,
        config.get("features", {}).get("include"),
        config.get("features", {}).get("exclude"),
    )

    metadata_columns: list[str] = []
    auxiliary_features: list[str] = []
    if (
        data_config.get("split_strategy", "stratified_random")
        == "chronological_time_blocks"
    ):
        metadata_columns = [
            "event_id_1", "event_id_2",
            "time_block_id_1", "time_block_id_2",
        ]
        auxiliary_features = ["t_1"]
    target_column = data_config["target_col"]
    frame = read_pair_table(
        feature_path,
        label_path,
        feature_columns=feature_names,
        label_columns=[target_column, *metadata_columns],
        auxiliary_feature_columns=auxiliary_features,
        sanitize_false_ibd=sanitize_false_ibd,
    )
    metadata = None
    if metadata_columns:
        metadata = {name: frame[name].to_numpy() for name in metadata_columns}
        metadata["t_1"] = frame["t_1"].to_numpy()

    positive_label = data_config["positive_label"]
    y = (frame[target_column] == positive_label).astype(int).to_numpy()
    X = frame.iloc[:, :len(feature_names)].to_numpy(dtype=np.float64)
    return X, y, feature_names, metadata


def load_false_training_pairs(
    config: dict[str, Any],
    expected_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load sanitized off-time negative pairs and their chronological metadata."""
    data_config = config["data"]
    missing_paths = [
        key for key in ("false_features_path", "false_labels_path")
        if key not in data_config
    ]
    if missing_paths:
        raise ValueError(
            "Using false-event pairs requires data.false_features_path and "
            "data.false_labels_path in the training config."
        )
    X, y, feature_names, metadata = load_training_pairs(
        config,
        features_path=data_config["false_features_path"],
        labels_path=data_config["false_labels_path"],
        sanitize_false_ibd=True,
    )
    if feature_names != expected_feature_names:
        raise ValueError(
            "On-time and false-event feature columns or their order differ."
        )
    if metadata is None:
        raise ValueError(
            "False-event training requires endpoint IDs, time-block IDs, and "
            "anchor timestamps for chronological splitting."
        )
    if np.any(y != 0):
        raise ValueError(
            "False-event pairs must all have the configured negative target "
            "label; regenerate the processed false-event labels."
        )
    if len(y) == 0:
        raise ValueError(
            "False-event training data is empty after false_ibd == 0 filtering."
        )
    return X, y, metadata
