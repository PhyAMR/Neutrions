from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from neutrions.models.base import BaseModel
from neutrions.pipeline import run


class _DeterministicModel(BaseModel):
    def fit(self, X_train, y_train, X_val, y_val, trial=None):
        return self

    def predict_proba(self, X):
        return 1.0 / (1.0 + np.exp(-X[:, 0]))

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "fixed_model.txt").write_text("deterministic", encoding="utf-8")


class PipelineRefactorTests(unittest.TestCase):
    def test_fixed_seed_metrics_and_artifacts_are_reproducible(self) -> None:
        rng = np.random.default_rng(84)
        y = np.tile([0, 1], 200)
        rng.shuffle(y)
        features = pd.DataFrame({
            "E_1": (2.0 * y + rng.normal(0.0, 0.7, len(y))).astype(np.float32),
        })
        labels = pd.DataFrame({"is_ibd": y})

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            feature_path = root / "events_features.parquet"
            label_path = root / "events_labels.parquet"
            pq.write_table(pa.Table.from_pandas(features, preserve_index=False), feature_path)
            pq.write_table(pa.Table.from_pandas(labels, preserve_index=False), label_path)

            results = []
            run_dirs = []
            for repetition in range(2):
                config = {
                    "data": {
                        "features_path": str(feature_path),
                        "labels_path": str(label_path),
                        "target_col": "is_ibd",
                        "positive_label": 1,
                        "random_seed": 13,
                        "splits": {
                            "train": 0.60,
                            "val": 0.15,
                            "calibration": 0.10,
                            "test": 0.15,
                        },
                    },
                    "features": {"include": ["E_1"], "exclude": []},
                    "calibration": {
                        "method": "platt",
                        "min_isotonic_samples": 1_000,
                    },
                    "threshold": {"strategy": "f1", "n_steps": 100},
                    "outputs": {
                        "root": str(root / f"outputs-{repetition}"),
                        "save_model": True,
                        "save_metrics": True,
                        "save_study": True,
                    },
                }
                config_path = root / f"training-{repetition}.yaml"
                config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
                result = run(
                    _DeterministicModel,
                    config_path=config_path,
                    skip_hpo=True,
                )
                results.append(result)
                run_dirs.append(result["run_dir"])

            self.assertEqual(results[0]["metrics"], results[1]["metrics"])
            for result, run_dir in zip(results, run_dirs):
                persisted = json.loads(
                    (run_dir / "metrics.json").read_text(encoding="utf-8")
                )
                self.assertEqual(
                    persisted["test_metrics"],
                    result["metrics"],
                )
                self.assertTrue((run_dir / "model" / "fixed_model.txt").exists())
                self.assertTrue(
                    (run_dir / "model" / "calibrator.joblib").exists()
                )
                manifest = json.loads(
                    (run_dir / "model" / "inference_config.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(manifest["feature_names"], ["E_1"])
                self.assertEqual(manifest["calibration_method"], "platt")


if __name__ == "__main__":
    unittest.main()
