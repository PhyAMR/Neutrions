# Presentation workspace

This is a clean starter workspace, separate from the existing code in
[`project_development/`](../project_development/). Its Python environment has
no Neutrions package or legacy project dependencies installed.

Activate the environment from the repository root:

```bash
source project_presentation/.venv/bin/activate
```

Raw input data is available under `data/raw/`. The raw files are hard-linked
to `project_development/data/raw/` to avoid duplicating their disk usage;
modifying a linked file's contents affects both workspaces. Processed data and
outputs for new presentation work belong in `data/processed/` and `outputs/`.

## Joint feature plots

`plot_joint_features` compares two chosen columns with scatter points, KDE
contours, and marginal histograms, grouped by a chosen column:

```python
from visualization import plot_joint_features

fig, axes = plot_joint_features(
    on_pairs, "E_1", "E_2", "is_ibd",
    row_col="dR", threshold_row=1.0,
    col_col="dt_shifted", threshold_col=[0, 500_000, 2_000_001],
)
```

Omit the threshold arguments for a single panel. Row thresholds split at
`<=` and `>`; column edges define half-open intervals `[low, high)`, so values
outside the edges are excluded from those panels. The default upper quantile
clips scatter and contours, while marginal histograms use the sampled panel
data within global bin ranges. Set `sample_size=None, quantile=1` to avoid
sampling and quantile clipping. Groups too small or singular for joint KDE
are still plotted as points, with a warning. The function returns a Matplotlib
figure and a two-dimensional array of joint axes.
