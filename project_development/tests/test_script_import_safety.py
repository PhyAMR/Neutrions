from __future__ import annotations

import importlib
import inspect
import unittest
from unittest.mock import patch

import pandas as pd

from neutrions import visualization as plots


class ScriptImportSafetyTests(unittest.TestCase):
    def test_cylinder_import_performs_no_parquet_or_html_io(self) -> None:
        with (
            patch("pyarrow.parquet.read_table") as read_table,
            patch("plotly.graph_objects.Figure.write_html") as write_html,
        ):
            from neutrions.diagnostics import cylinder

            importlib.reload(cylinder)

        read_table.assert_not_called()
        write_html.assert_not_called()

    def test_plot_combos_uses_current_schema_and_propagates_errors(self) -> None:
        default_combos = inspect.signature(plots.plot_all_combos).parameters[
            "combos"
        ].default
        self.assertIn("dt", default_combos)
        self.assertIn("dE", default_combos)
        self.assertNotIn("delta_t", default_combos)

        frame = pd.DataFrame({"is_ibd": [0, 1]})
        with (
            patch.object(plots.pw, "overwrite_axisgrid"),
            patch.object(
                plots,
                "plot_joint_threshold_split",
                side_effect=ValueError("schema mismatch"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                plots.plot_all_combos(
                    frame,
                    combos=["dt", "dE"],
                )


if __name__ == "__main__":
    unittest.main()
