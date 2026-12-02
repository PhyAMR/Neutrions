from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from neutrions.preprocessing import _find_false_pairs, _find_forward_pairs


def _fixture() -> pd.DataFrame:
    threshold = 100
    times = [
        0,
        threshold,
        threshold + 1,
        2 * threshold,
        11 * threshold,
        11 * threshold + 1,
    ]
    return pd.DataFrame(
        {
            "time": times,
            "label": [0] * len(times),
            "pair_id": np.arange(len(times)),
            "event_id": 1000 + np.arange(len(times)),
            "time_block_id": np.zeros(len(times), dtype=np.int64),
            "x": np.arange(len(times), dtype=np.float64) * 0.25,
            "energy": np.arange(len(times), dtype=np.float64) + 1.0,
        }
    )


def _brute_force_pairs(
    df: pd.DataFrame,
    *,
    threshold: int,
    false_pairs: bool,
    n_off: int = 10,
) -> pd.DataFrame:
    ordered = df.sort_values(["time", "label"], kind="stable").reset_index(drop=True)
    all_columns = ordered.columns.tolist()
    numeric_columns = [
        column
        for column in ordered.select_dtypes(include=[np.number]).columns
        if column not in {"time", "label", "pair_id", "event_id", "time_block_id"}
    ]
    rows = []
    for i, anchor in ordered.iterrows():
        prior_nearby = sum(
            anchor["time"] - ordered.loc[j, "time"] <= threshold
            for j in range(i)
        )
        forward_partners = [
            j
            for j in range(i + 1, len(ordered))
            if ordered.loc[j, "time"] - anchor["time"] <= threshold
        ]
        if false_pairs:
            partner_indices = [
                j
                for j in range(i + 1, len(ordered))
                if threshold < ordered.loc[j, "time"] - anchor["time"]
                <= (n_off + 1) * threshold
            ]
            counts = [0] * (n_off + 1)
            for j in partner_indices:
                delta = int(ordered.loc[j, "time"] - anchor["time"])
                counts[int(np.ceil(delta / threshold)) - 1] += 1
            n_on = len(forward_partners)
        else:
            partner_indices = forward_partners
            counts = []
            n_on = len(forward_partners)

        for j in partner_indices:
            partner = ordered.iloc[j]
            delta = int(partner["time"] - anchor["time"])
            if false_pairs:
                k_window = int(np.ceil(delta / threshold)) - 1
                dt_shifted = delta - k_window * threshold
                n_gap = n_on + sum(counts[:k_window])
                n_in_window = counts[k_window]
            else:
                k_window = 0
                dt_shifted = delta
                n_gap = 0
                n_in_window = len(forward_partners)

            row = {
                **{f"{column}_1": anchor[column] for column in all_columns},
                **{f"{column}_2": partner[column] for column in all_columns},
                "delta_t": delta,
                **{
                    f"delta_{column}": partner[column] - anchor[column]
                    for column in numeric_columns
                },
                "n_in_window": n_in_window,
                "n_before": prior_nearby,
                "k_window": k_window,
                "dt_shifted": dt_shifted,
                "n_gap": n_gap,
                "n_on": n_on,
            }
            rows.append(row)
    return pd.DataFrame(rows)


class PairSearchEquivalenceTests(unittest.TestCase):
    def test_pair_scans_match_brute_force_with_multiple_flushes(self) -> None:
        threshold = 100
        fixture = _fixture()
        with tempfile.TemporaryDirectory() as temp_dir:
            forward_path = _find_forward_pairs(
                fixture,
                threshold=threshold,
                flush_every=2,
                out_path=Path(temp_dir) / "forward.parquet",
            )
            false_path = _find_false_pairs(
                fixture,
                threshold=threshold,
                flush_every=2,
                out_path=Path(temp_dir) / "false.parquet",
                n_off=10,
            )

            actual_forward = pd.read_parquet(forward_path)
            actual_false = pd.read_parquet(false_path)

        expected_forward = _brute_force_pairs(
            fixture, threshold=threshold, false_pairs=False
        )
        expected_false = _brute_force_pairs(
            fixture, threshold=threshold, false_pairs=True
        )
        assert_frame_equal(
            actual_forward.reset_index(drop=True),
            expected_forward[actual_forward.columns].reset_index(drop=True),
            check_dtype=False,
        )
        assert_frame_equal(
            actual_false.reset_index(drop=True),
            expected_false[actual_false.columns].reset_index(drop=True),
            check_dtype=False,
        )


if __name__ == "__main__":
    unittest.main()
