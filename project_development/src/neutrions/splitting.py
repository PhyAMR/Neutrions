"""Chronological, event-disjoint split planning."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .constants import N_OFF_WINDOWS, PAIR_THRESHOLD_NS


log = logging.getLogger("neutrions.splitting")
SPLIT_NAMES = ("train", "val", "calibration", "test")


@dataclass(frozen=True)
class SplitPlan:
    """Computed row indices and diagnostics for one chronological split."""

    occupied_blocks: np.ndarray
    cut_blocks: np.ndarray
    cut_times: np.ndarray
    split_indices: Mapping[str, np.ndarray]
    calibration_block_ids: np.ndarray
    requested_splits: tuple[str, ...]
    block_counts: np.ndarray
    cross_split_pair_count: int
    guard_pair_count: int
    excluded_true_pair_count: int
    heldout_training_only_count: int

    def materialize(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return only requested split arrays; unrequested X rows are untouched."""
        return {
            name: (X[self.split_indices[name]], y[self.split_indices[name]])
            for name in self.requested_splits
        }


def build_chronological_split_plan(
    y: np.ndarray,
    metadata: dict[str, np.ndarray],
    config: dict,
    time_origin: int,
    training_only_mask: np.ndarray | None = None,
    return_splits: tuple[str, ...] | None = None,
) -> SplitPlan:
    """Build the canonical chronological split plan from labels and metadata."""
    data_config = config["data"]
    ratios = data_config["splits"]
    fractions = np.asarray([ratios[name] for name in SPLIT_NAMES], dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Grouped split fractions must be positive and sum to 1.0.")

    requested_splits = SPLIT_NAMES if return_splits is None else return_splits
    unknown_splits = set(requested_splits).difference(SPLIT_NAMES)
    if unknown_splits:
        raise ValueError(f"Unknown requested split names: {sorted(unknown_splits)}.")

    block_duration_ns = int(data_config["block_duration_ns"])
    boundary_guard_ns = int(data_config.get("boundary_guard_ns", 0))
    minimum_guard_ns = (N_OFF_WINDOWS + 1) * PAIR_THRESHOLD_NS
    if block_duration_ns <= 0:
        raise ValueError("block_duration_ns must be positive.")
    if boundary_guard_ns < minimum_guard_ns:
        raise ValueError(
            "boundary_guard_ns must be at least "
            f"(N_OFF_WINDOWS + 1) * PAIR_THRESHOLD_NS = {minimum_guard_ns} ns."
        )
    if training_only_mask is not None and training_only_mask.shape != y.shape:
        raise ValueError("training_only_mask must have one value per input row.")

    block_1 = metadata["time_block_id_1"].astype(np.int64, copy=False)
    block_2 = metadata["time_block_id_2"].astype(np.int64, copy=False)
    occupied_blocks = np.unique(np.concatenate((block_1, block_2)))
    if len(occupied_blocks) < 20:
        raise ValueError(
            f"Only {len(occupied_blocks)} occupied time blocks; at least 20 are "
            "required for the configured four-way chronological split."
        )

    cut_indices = np.floor(np.cumsum(fractions[:-1]) * len(occupied_blocks)).astype(int)
    block_counts = np.diff(np.concatenate(([0], cut_indices, [len(occupied_blocks)])))
    if np.any(block_counts == 0):
        raise ValueError("The number of occupied blocks is too small for these split ratios.")

    cut_blocks = occupied_blocks[cut_indices]
    split_by_block_1 = np.searchsorted(cut_blocks, block_1, side="right")
    split_by_block_2 = np.searchsorted(cut_blocks, block_2, side="right")
    same_split = split_by_block_1 == split_by_block_2

    cut_times = time_origin + cut_blocks * block_duration_ns
    anchor_times = metadata["t_1"]
    safe_context = np.ones(len(y), dtype=bool)
    for boundary in cut_times:
        safe_context &= (
            (anchor_times < boundary - boundary_guard_ns)
            | (anchor_times >= boundary + boundary_guard_ns)
        )

    keep = same_split & safe_context
    row_indices = {
        name: np.flatnonzero(keep & (split_by_block_1 == split_number))
        for split_number, name in enumerate(SPLIT_NAMES)
    }

    seen_event_ids: dict[str, np.ndarray] = {}
    selected_indices: dict[str, np.ndarray] = {}
    for name in SPLIT_NAMES:
        indices = row_indices[name]
        if training_only_mask is not None and name != "train":
            indices = indices[~training_only_mask[indices]]

        event_ids = np.unique(np.concatenate((
            metadata["event_id_1"][indices],
            metadata["event_id_2"][indices],
        )))
        for other_name, other_ids in seen_event_ids.items():
            if np.intersect1d(event_ids, other_ids, assume_unique=True).size:
                raise RuntimeError(
                    f"Raw event IDs overlap between {other_name!r} and {name!r} splits."
                )
        seen_event_ids[name] = event_ids

        if len(indices) == 0 or np.unique(y[indices]).size < 2:
            raise ValueError(
                f"Grouped split {name!r} has {len(indices)} usable rows or only "
                "one class after applying training-only data rules. "
                "Adjust the split ratios, block duration, or training data."
            )
        selected_indices[name] = indices
        log.info(
            "Split %-13s : %7d rows | pos=%.1f%% | blocks=%d",
            name,
            len(indices),
            100 * y[indices].mean(),
            block_counts[SPLIT_NAMES.index(name)],
        )

    heldout_training_only = 0
    if training_only_mask is not None:
        heldout_training_only = sum(
            len(row_indices[name]) - len(selected_indices[name])
            for name in SPLIT_NAMES
            if name != "train"
        )
        log.info(
            "Excluded %d training-only pairs from validation/calibration/test.",
            heldout_training_only,
        )

    cross_split_count = int((~same_split).sum())
    guard_count = int((same_split & ~safe_context).sum())
    excluded_true_pairs = int(np.asarray(y)[~keep].sum())
    log.info(
        "Grouped split excluded %d cross-split pairs and %d guard-region pairs "
        "(%d positive IBD pairs total).",
        cross_split_count,
        guard_count,
        excluded_true_pairs,
    )

    calibration_indices = selected_indices["calibration"]
    calibration_block_ids = block_1[calibration_indices]
    requested_indices = {
        name: selected_indices[name]
        for name in requested_splits
    }
    return SplitPlan(
        occupied_blocks=occupied_blocks,
        cut_blocks=cut_blocks,
        cut_times=np.asarray(cut_times),
        split_indices=requested_indices,
        calibration_block_ids=calibration_block_ids,
        requested_splits=tuple(requested_splits),
        block_counts=block_counts,
        cross_split_pair_count=cross_split_count,
        guard_pair_count=guard_count,
        excluded_true_pair_count=excluded_true_pairs,
        heldout_training_only_count=heldout_training_only,
    )


def chronological_time_block_split(
    X: np.ndarray,
    y: np.ndarray,
    metadata: dict[str, np.ndarray],
    config: dict,
    time_origin: int,
    training_only_mask: np.ndarray | None = None,
    return_splits: tuple[str, ...] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compatibility helper that plans and materializes requested splits."""
    plan = build_chronological_split_plan(
        y,
        metadata,
        config,
        time_origin=time_origin,
        training_only_mask=training_only_mask,
        return_splits=return_splits,
    )
    return plan.materialize(X, y)
