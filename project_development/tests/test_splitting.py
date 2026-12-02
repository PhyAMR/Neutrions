from __future__ import annotations

import unittest

import numpy as np

from neutrions.constants import N_OFF_WINDOWS, PAIR_THRESHOLD_NS
from neutrions.splitting import build_chronological_split_plan


def _legacy_indices(
    y: np.ndarray,
    metadata: dict[str, np.ndarray],
    config: dict,
    time_origin: int,
    training_only_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Frozen pre-extraction index calculation used as the golden oracle."""
    split_names = ["train", "val", "calibration", "test"]
    ratios = config["data"]["splits"]
    fractions = np.asarray([ratios[name] for name in split_names], dtype=float)
    block_1 = metadata["time_block_id_1"].astype(np.int64, copy=False)
    block_2 = metadata["time_block_id_2"].astype(np.int64, copy=False)
    occupied = np.unique(np.concatenate([block_1, block_2]))
    cut_indices = np.floor(np.cumsum(fractions[:-1]) * len(occupied)).astype(int)
    cut_blocks = occupied[cut_indices]
    split_1 = np.searchsorted(cut_blocks, block_1, side="right")
    split_2 = np.searchsorted(cut_blocks, block_2, side="right")
    same_split = split_1 == split_2
    cut_times = time_origin + cut_blocks * config["data"]["block_duration_ns"]
    safe = np.ones(len(y), dtype=bool)
    guard = config["data"]["boundary_guard_ns"]
    for boundary in cut_times:
        safe &= (
            (metadata["t_1"] < boundary - guard)
            | (metadata["t_1"] >= boundary + guard)
        )
    keep = same_split & safe
    result = {}
    for split_number, name in enumerate(split_names):
        indices = np.flatnonzero(keep & (split_1 == split_number))
        if training_only_mask is not None and name != "train":
            indices = indices[~training_only_mask[indices]]
        result[name] = indices
    return result


class ChronologicalSplitPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.duration = 1_000_000_000
        self.guard = (N_OFF_WINDOWS + 1) * PAIR_THRESHOLD_NS
        self.config = {
            "data": {
                "splits": {
                    "train": 0.60,
                    "val": 0.15,
                    "calibration": 0.10,
                    "test": 0.15,
                },
                "block_duration_ns": self.duration,
                "boundary_guard_ns": self.guard,
            }
        }
        feature_times: list[int] = []
        block_ids: list[int] = []
        event_ids_1: list[int] = []
        event_ids_2: list[int] = []
        labels: list[int] = []
        for block in range(20):
            for label in (0, 1):
                feature_times.append(block * self.duration + self.duration // 2)
                block_ids.append(block)
                event_ids_1.append(10_000 + 2 * len(labels))
                event_ids_2.append(10_001 + 2 * len(labels))
                labels.append(label)

        self.boundary = 12 * self.duration
        self.edge_indices = []
        for offset in (-self.guard - 1, -self.guard, self.guard - 1, self.guard):
            self.edge_indices.append(len(labels))
            feature_times.append(self.boundary + offset)
            block_ids.append(11 if offset < 0 else 12)
            event_ids_1.append(50_000 + len(labels) * 2)
            event_ids_2.append(50_001 + len(labels) * 2)
            labels.append(len(labels) % 2)

        self.y = np.asarray(labels, dtype=np.int64)
        self.X = np.arange(len(labels), dtype=np.int64).reshape(-1, 1)
        self.metadata = {
            "event_id_1": np.asarray(event_ids_1, dtype=np.int64),
            "event_id_2": np.asarray(event_ids_2, dtype=np.int64),
            "time_block_id_1": np.asarray(block_ids, dtype=np.int64),
            "time_block_id_2": np.asarray(block_ids, dtype=np.int64),
            "t_1": np.asarray(feature_times, dtype=np.int64),
        }

    def test_indices_match_golden_and_guard_edges_are_exact(self) -> None:
        expected = _legacy_indices(
            self.y, self.metadata, self.config, time_origin=0
        )
        plan = build_chronological_split_plan(
            self.y, self.metadata, self.config, time_origin=0
        )
        actual = plan.materialize(self.X, self.y)
        for name, indices in expected.items():
            self.assertTrue(np.array_equal(actual[name][0][:, 0], indices), name)
        self.assertEqual(plan.cut_blocks.tolist(), [12, 15, 17])
        self.assertTrue(np.array_equal(
            plan.calibration_block_ids,
            self.metadata["time_block_id_1"][expected["calibration"]],
        ))

        left_safe, left_edge, right_edge, right_safe = self.edge_indices
        self.assertIn(left_safe, plan.split_indices["train"])
        self.assertNotIn(left_edge, np.concatenate(tuple(plan.split_indices.values())))
        self.assertNotIn(right_edge, np.concatenate(tuple(plan.split_indices.values())))
        self.assertIn(right_safe, plan.split_indices["val"])

    def test_training_only_rows_are_removed_before_event_disjointness(self) -> None:
        initial = build_chronological_split_plan(
            self.y, self.metadata, self.config, time_origin=0
        )
        val_index = int(initial.split_indices["val"][0])
        train_index = int(initial.split_indices["train"][0])
        metadata = {key: value.copy() for key, value in self.metadata.items()}
        metadata["event_id_1"][val_index] = metadata["event_id_1"][train_index]
        training_only = np.zeros(len(self.y), dtype=bool)
        training_only[val_index] = True

        plan = build_chronological_split_plan(
            self.y,
            metadata,
            self.config,
            time_origin=0,
            training_only_mask=training_only,
            return_splits=("train", "val"),
        )
        materialized = plan.materialize(self.X, self.y)
        self.assertEqual(set(materialized), {"train", "val"})
        self.assertEqual(set(plan.split_indices), {"train", "val"})
        self.assertNotIn(val_index, plan.split_indices["val"])
        self.assertEqual(plan.heldout_training_only_count, 1)

    def test_guard_below_full_off_time_context_is_rejected(self) -> None:
        config = {
            "data": {
                **self.config["data"],
                "boundary_guard_ns": self.guard - 1,
            }
        }
        with self.assertRaisesRegex(ValueError, "boundary_guard_ns"):
            build_chronological_split_plan(
                self.y, self.metadata, config, time_origin=0
            )


if __name__ == "__main__":
    unittest.main()
