from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neutrions.dataset import (
    load_false_training_pairs,
    load_training_pairs,
    read_pair_table,
)
from neutrions.features import augment_derived_features


def _write_fixture(
    root: Path,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = pd.DataFrame({
        "t_1": [100.0, 200.0, 300.0, 400.0, 500.0],
        "E_1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "E_2": [1.1, 2.1, 3.1, 4.1, 5.1],
        "dphi": [0.1, 2 * np.pi - 0.1, 0.3, 0.4, 0.5],
        "dt_shifted": [0.0, 1.0, 10.0, 100.0, 1_000.0],
        "unused": [99, 98, 97, 96, 95],
    })
    labels = pd.DataFrame({
        "is_ibd": [0, 1, 0, 0, 1],
        "false_ibd": [0, 1, 0, 1, 0],
        "event_id_1": [10, 20, 30, 40, 50],
        "event_id_2": [11, 21, 31, 41, 51],
        "time_block_id_1": [1, 2, 3, 4, 5],
        "time_block_id_2": [1, 2, 3, 4, 5],
    })
    false_features = features.copy()
    false_features["E_1"] += 10_000
    false_labels = labels.copy()
    false_labels["is_ibd"] = 0
    paths: dict[str, str] = {}
    for name, frame in (
        ("features", features),
        ("labels", labels),
        ("false_features", false_features),
        ("false_labels", false_labels),
    ):
        path = root / f"{name}.parquet"
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
        paths[name] = str(path)

    config = {
        "data": {
            "features_path": paths["features"],
            "labels_path": paths["labels"],
            "false_features_path": paths["false_features"],
            "false_labels_path": paths["false_labels"],
            "target_col": "is_ibd",
            "positive_label": 1,
            "split_strategy": "chronological_time_blocks",
        },
        "features": {
            "include": ["E_2", "cos_dphi", "log1p_dt_shifted", "E_1"],
            "exclude": [],
        },
    }
    return config, features, labels, false_features, false_labels


def _legacy_training_load(
    config: dict,
    feature_path: str,
    label_path: str,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, np.ndarray]]:
    """Reproduce the pre-centralization trainer projection and row alignment."""
    feature_names = list(config["features"]["include"])
    source_columns = ["E_2", "dphi", "dt_shifted", "E_1", "t_1"]
    feature_frame = pq.read_table(
        feature_path, columns=source_columns
    ).to_pandas()
    label_names = [
        "is_ibd", "event_id_1", "event_id_2",
        "time_block_id_1", "time_block_id_2",
    ]
    label_frame = pq.read_table(label_path, columns=label_names).to_pandas()
    feature_frame = augment_derived_features(feature_frame, feature_names)
    feature_frame = feature_frame[feature_names]
    target = (label_frame["is_ibd"] == 1).astype(int).to_numpy()
    metadata = {
        name: label_frame[name].to_numpy()
        for name in label_names[1:]
    }
    metadata["t_1"] = pq.read_table(feature_path, columns=["t_1"]).to_pandas()[
        "t_1"
    ].to_numpy()
    return feature_frame.to_numpy(dtype=np.float64), target, feature_names, metadata


class DatasetTests(unittest.TestCase):
    def test_training_loader_matches_legacy_columns_targets_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config, _, _, _, _ = _write_fixture(Path(temp_dir))
            expected_X, expected_y, expected_names, expected_metadata = (
                _legacy_training_load(
                    config,
                    config["data"]["features_path"],
                    config["data"]["labels_path"],
                )
            )
            actual_X, actual_y, actual_names, actual_metadata = load_training_pairs(
                config
            )

        self.assertEqual(actual_names, expected_names)
        self.assertEqual(actual_X.dtype, np.float64)
        self.assertTrue(np.array_equal(actual_X, expected_X))
        self.assertTrue(np.array_equal(actual_y, expected_y))
        self.assertIsNotNone(actual_metadata)
        for name, expected in expected_metadata.items():
            self.assertTrue(np.array_equal(actual_metadata[name], expected), name)

    def test_false_sanitization_and_raw_audit_rows_match_legacy_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config, features, labels, false_features, false_labels = _write_fixture(
                Path(temp_dir)
            )
            expected_X, expected_y, feature_names, expected_metadata = (
                _legacy_training_load(
                    config,
                    config["data"]["false_features_path"],
                    config["data"]["false_labels_path"],
                )
            )
            keep = false_labels["false_ibd"].to_numpy() == 0
            actual_X, actual_y, actual_metadata = load_false_training_pairs(
                config, feature_names
            )
            audit_rows = read_pair_table(
                config["data"]["false_features_path"],
                config["data"]["false_labels_path"],
                feature_columns=["E_1"],
                label_columns=["is_ibd", "time_block_id_1"],
                optional_label_columns=["false_ibd"],
            )

            self.assertEqual(len(audit_rows), len(labels))
            self.assertEqual(
                int((audit_rows["false_ibd"] != 0).sum()),
                int((false_labels["false_ibd"] != 0).sum()),
            )
            self.assertEqual(len(actual_y), int(keep.sum()))
            self.assertEqual(int((~keep).sum()), 2)
            self.assertTrue(np.array_equal(actual_X, expected_X[keep]))
            self.assertTrue(np.array_equal(actual_y, expected_y[keep]))
            for name, expected in expected_metadata.items():
                self.assertTrue(
                    np.array_equal(actual_metadata[name], expected[keep]),
                    name,
                )

            sampled = read_pair_table(
                config["data"]["features_path"],
                config["data"]["labels_path"],
                feature_columns=["E_1"],
                label_columns=["is_ibd"],
                sample=3,
                random_state=42,
            )
            legacy_joined = features[["E_1"]].join(labels[["is_ibd"]])
            expected_sample = legacy_joined.sample(
                n=3, random_state=42
            ).reset_index(drop=True)
            pd.testing.assert_frame_equal(sampled, expected_sample)

    def test_reader_preserves_projection_and_sampling_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config, features, labels, _, _ = _write_fixture(Path(temp_dir))
            actual = read_pair_table(
                config["data"]["features_path"],
                config["data"]["labels_path"],
                feature_columns=["E_2", "E_1"],
                label_columns=["is_ibd"],
                sample=3,
                random_state=17,
            )
            expected = features[["E_2", "E_1"]].join(labels[["is_ibd"]])
            expected = expected.sample(n=3, random_state=17).reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
