"""Plotting functions for the presentation project."""

import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure


_JOINT_STYLE = {
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.linewidth': 0.4,
    'grid.alpha': 0.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'legend.title_fontsize': 10,
    'lines.linewidth': 1.5,
    'lines.markersize': 4,
}

plt.rcParams.update(_JOINT_STYLE)


def plot_joint_features(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_col: str | None,
    *,
    row_col: str | None = None,
    threshold_row: float | None = None,
    col_col: str | None = None,
    threshold_col: list[float] | None = None,
    sample_size: int | None = 200_000,
    quantile: float = 0.9,
) -> tuple[Figure, np.ndarray]:
    """Plot one feature pair, optionally grouped and split into threshold panels.

    Row panels use <= and > threshold_row; column panels use consecutive
    half-open intervals in threshold_col. Sampling is per category (or across
    all rows when group_col is None). Scatter and joint KDE are clipped at
    global and per-category panel quantiles;
    marginal histograms use the sampled panel data with global bin ranges.
    Returns the figure and a 2-D array of joint axes.
    """
    if x_col == y_col:
        raise ValueError('x_col and y_col must be different.')
    if (row_col is None) != (threshold_row is None):
        raise ValueError('row_col and threshold_row must be provided together.')
    if (col_col is None) != (threshold_col is None):
        raise ValueError('col_col and threshold_col must be provided together.')
    if not 0 < quantile <= 1:
        raise ValueError('quantile must be in (0, 1].')
    if sample_size is not None and (
        not isinstance(sample_size, (int, np.integer)) or sample_size < 1
    ):
        raise ValueError('sample_size must be a positive integer or None.')
    if threshold_row is not None and not np.isfinite(threshold_row):
        raise ValueError('threshold_row must be finite.')
    if threshold_col is not None:
        edges = np.asarray(threshold_col, dtype=float)
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError('threshold_col must contain at least two finite, increasing edges.')

    columns = list(dict.fromkeys(c for c in (x_col, y_col, group_col, row_col, col_col) if c is not None))
    missing = set(columns) - set(df.columns)
    if missing:
        raise KeyError(f'DataFrame is missing columns: {sorted(missing)}')
    data = df[columns].dropna().copy()
    if data.empty:
        raise ValueError('No rows have all required values.')
    plot_group_col = group_col
    if plot_group_col is None:
        plot_group_col = '__plot_group'
        while plot_group_col in data.columns:
            plot_group_col += '_'
        data[plot_group_col] = 'All data'

    numeric_cols = list(dict.fromkeys(c for c in (x_col, y_col, row_col, col_col) if c is not None))
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='raise')
        if not np.isfinite(data[col].to_numpy()).all():
            raise ValueError(f"Column '{col}' contains infinite values.")

    if sample_size is not None:
        data = pd.concat([
            group.sample(n=min(len(group), sample_size), random_state=42)
            for _, group in data.groupby(plot_group_col, sort=False, observed=True)
        ])
    categories = list(pd.unique(data[plot_group_col]))
    colours = sns.color_palette('pastel', n_colors=len(categories))
    palette = dict(zip(categories, colours))
    marker_shapes = ['o', 's', '^', 'D', 'v', 'P']
    markers = {cat: marker_shapes[i % len(marker_shapes)] for i, cat in enumerate(categories)}
    x_min, x_lim = data[x_col].min(), data[x_col].quantile(quantile)
    y_min, y_lim = data[y_col].min(), data[y_col].quantile(quantile)

    rows = [(None, 'All Data')] if row_col is None else [
        (data[row_col] <= threshold_row, f'{row_col} ≤ {threshold_row}'),
        (data[row_col] > threshold_row, f'{row_col} > {threshold_row}'),
    ]
    cols = [(None, '')] if col_col is None else [
        ((data[col_col] >= lo) & (data[col_col] < hi), f'{lo:g} ≤ {col_col} < {hi:g}')
        for lo, hi in zip(edges[:-1], edges[1:])
    ]

    with plt.rc_context(_JOINT_STYLE):
        fig = plt.figure(figsize=(15 * len(cols), 15 * len(rows)), layout='constrained')
        grid = fig.add_gridspec(len(rows), len(cols))
        axes = np.empty((len(rows), len(cols)), dtype=object)
        for i, (row_mask, row_title) in enumerate(rows):
            for j, (col_mask, col_title) in enumerate(cols):
                mask = pd.Series(True, index=data.index)
                if row_mask is not None:
                    mask &= row_mask
                if col_mask is not None:
                    mask &= col_mask
                subset = data.loc[mask]
                panel = grid[i, j].subgridspec(4, 4, wspace=0.05, hspace=0.05)
                ax = fig.add_subplot(panel[1:, :3])
                ax_x = fig.add_subplot(panel[0, :3], sharex=ax)
                ax_y = fig.add_subplot(panel[1:, 3], sharey=ax)
                axes[i, j] = ax
                ax_x.tick_params(axis='both', labelbottom=False, labelleft=False, bottom=False, left=False)
                ax_y.tick_params(axis='both', labelbottom=False, labelleft=False, bottom=False, left=False)
                ax_x.set_title(f'{row_title}  {col_title}'.strip(), fontsize=10)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                if subset.empty:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                    continue

                cuts = subset.groupby(plot_group_col, observed=True)[[x_col, y_col]].transform(
                    lambda values: values.quantile(quantile)
                )
                scatter = subset[
                    (subset[x_col] <= cuts[x_col]) & (subset[y_col] <= cuts[y_col])
                    & (subset[x_col] <= x_lim) & (subset[y_col] <= y_lim)
                ]
                if scatter.empty:
                    warnings.warn(
                        f'No points remain after quantile clipping in {row_title} {col_title}.',
                        UserWarning,
                        stacklevel=2,
                    )
                if not scatter.empty:
                    sns.scatterplot(
                        data=scatter, x=x_col, y=y_col, hue=plot_group_col, style=plot_group_col,
                        palette=palette, markers=markers, ax=ax, alpha=0.4, s=15, linewidth=0,
                    )
                    kde_groups = []
                    skipped = []
                    for category, group in scatter.groupby(plot_group_col, sort=False, observed=True):
                        points = group[[x_col, y_col]].to_numpy(dtype=float)
                        if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
                            skipped.append(category)
                        else:
                            kde_groups.append(group)
                    if skipped:
                        warnings.warn(
                            f'Joint KDE omitted for singular or small groups in {row_title} {col_title}: {skipped}',
                            UserWarning,
                            stacklevel=2,
                        )
                    if kde_groups:
                        sns.kdeplot(
                            data=pd.concat(kde_groups), x=x_col, y=y_col,
                            hue=plot_group_col, palette=palette,
                            ax=ax, levels=[0.1, 0.25, 0.5, 0.75, 0.9], alpha=0.8, legend=False,
                        )
                    if group_col is None:
                        ax.get_legend().remove()
                    else:
                        sns.move_legend(
                            ax, loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0,
                            title=group_col, framealpha=0.9, edgecolor='0.7',
                        )
                sns.histplot(
                    data=subset, x=x_col, hue=plot_group_col, ax=ax_x, palette=palette,
                    element='step', fill=False, linewidth=2,
                    binrange=(x_min, x_lim) if x_min < x_lim else None,
                    kde=subset[x_col].nunique() > 1, legend=False,
                )
                sns.histplot(
                    data=subset, y=y_col, hue=plot_group_col, ax=ax_y, palette=palette,
                    element='step', fill=False, linewidth=2,
                    binrange=(y_min, y_lim) if y_min < y_lim else None,
                    kde=subset[y_col].nunique() > 1, legend=False,
                )
                ax_x.set(xlabel='', ylabel='')
                ax_y.set(xlabel='', ylabel='')
        return fig, axes


def plot_energy_distribution(
    df: pd.DataFrame,
    *,
    bins: int = 100,
    ax: Axes | None = None,
) -> Axes:
    """Plot raw event energies by label, with a logarithmic count axis."""
    if 'energy' not in df.columns:
        raise KeyError("DataFrame must contain an 'energy' column.")
    if 'label_name' not in df.columns:
        raise KeyError("DataFrame must contain a 'label_name' column.")
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer.')

    plot_data = df[['energy', 'label_name']].copy()
    plot_data['energy'] = pd.to_numeric(plot_data['energy'], errors='raise')
    plot_data = plot_data.dropna(subset=['energy', 'label_name'])
    if plot_data.empty:
        raise ValueError("No rows have both energy and label_name values to plot.")
    energy = plot_data['energy'].to_numpy()
    if not np.isfinite(energy).all():
        raise ValueError("The 'energy' column contains infinite values.")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        data=plot_data,
        x='energy',
        hue='label_name',
        bins=bins,
        element='step',
        fill=False,
        ax=ax,
    )
    ax.set_yscale('log')
    ax.set_title('Raw Event Energy Distribution by Label')
    ax.set_xlabel('Energy')
    ax.set_ylabel('Number of events (log scale)')
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title('Label')
    ax.figure.tight_layout()
    plt.show()
    return ax


def plot_pair_energy_distribution(
    on_pairs: pd.DataFrame,
    off_pairs: pd.DataFrame,
    *,
    n_off_windows: int,
    bins: int = 100,
    axes: tuple[Axes, Axes] | None = None,
) -> tuple[Axes, Axes]:
    """Compare E_2 distributions and show the off-time-subtracted excess.

    The off-time histogram is scaled by ``n_off_windows`` to match one
    on-time window. The residual error bars use an independent-Poisson
    approximation; candidate pairs can share events, so treat them cautiously.
    """
    required_columns = {'E_2'}
    for name, pairs in (('on_pairs', on_pairs), ('off_pairs', off_pairs)):
        missing = required_columns.difference(pairs.columns)
        if missing:
            raise KeyError(f"{name} is missing required columns: {sorted(missing)}")
    if not isinstance(n_off_windows, (int, np.integer)) or n_off_windows < 1:
        raise ValueError('n_off_windows must be a positive integer.')
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer.')

    on_energy = pd.to_numeric(on_pairs['E_2'], errors='raise').dropna().to_numpy(dtype=float)
    off_energy = pd.to_numeric(off_pairs['E_2'], errors='raise').dropna().to_numpy(dtype=float)
    if on_energy.size + off_energy.size == 0:
        raise ValueError('No pair energies are available to plot.')
    if not np.isfinite(on_energy).all() or not np.isfinite(off_energy).all():
        raise ValueError('Pair energies contain infinite values.')

    all_energy = np.concatenate((on_energy, off_energy))
    bin_edges = np.histogram_bin_edges(all_energy, bins=bins)
    on_counts, _ = np.histogram(on_energy, bins=bin_edges)
    off_counts_raw, _ = np.histogram(off_energy, bins=bin_edges)
    off_counts = off_counts_raw / n_off_windows
    excess = on_counts - off_counts
    excess_uncertainty = np.sqrt(on_counts + off_counts_raw / n_off_windows**2)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    if axes is None:
        _, (ax_counts, ax_excess) = plt.subplots(
            2,
            1,
            figsize=(10, 8),
            sharex=True,
            gridspec_kw={'height_ratios': [2, 1]},
        )
    else:
        ax_counts, ax_excess = axes

    ax_counts.stairs(
        on_counts,
        bin_edges,
        color='magenta',
        linewidth=2,
        label='On-time candidates',
    )
    ax_counts.stairs(
        off_counts,
        bin_edges,
        color='black',
        linewidth=1.5,
        label=f'Off-time background / {n_off_windows}',
    )
    ax_counts.set_yscale('log')
    ax_counts.set_ylim(bottom=0.5 / n_off_windows)
    ax_counts.set_title('E_2 Energy: On-time and Exposure-Normalized Off-time')
    ax_counts.set_ylabel('Pair counts per bin (log scale)')
    ax_counts.legend()
    ax_counts.grid(True, which='both', alpha=0.2)

    ax_excess.axhline(0, color='black', linewidth=1, linestyle=':')
    ax_excess.errorbar(
        bin_centers,
        excess,
        yerr=excess_uncertainty,
        fmt='o-',
        markersize=3,
        linewidth=1,
        color='royalblue',
        label='On-time − normalized off-time',
    )
    ax_excess.set_xlabel('E_2 Energy')
    ax_excess.set_ylabel('Count excess')
    ax_excess.legend()
    ax_excess.grid(True, alpha=0.2)

    ax_counts.figure.tight_layout()
    plt.show()
    return ax_counts, ax_excess


def plot_pair_feature_excess(
    on_pairs: pd.DataFrame,
    off_pairs: pd.DataFrame,
    *,
    n_off_windows: int,
    x_col: str = 'E_1',
    y_col: str = 'E_2',
    bins: int = 50,
    ax: Axes | None = None,
) -> Axes:
    """Plot the 2D on-time excess over exposure-normalized off-time pairs."""
    required_columns = {x_col, y_col}
    for name, pairs in (('on_pairs', on_pairs), ('off_pairs', off_pairs)):
        missing = required_columns.difference(pairs.columns)
        if missing:
            raise KeyError(f"{name} is missing required columns: {sorted(missing)}")
    if not isinstance(n_off_windows, (int, np.integer)) or n_off_windows < 1:
        raise ValueError('n_off_windows must be a positive integer.')
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer.')

    def get_points(pairs: pd.DataFrame) -> np.ndarray:
        values = pairs[[x_col, y_col]].apply(pd.to_numeric, errors='raise').dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{x_col!r} and {y_col!r} must contain only finite values.")
        return values

    on_points = get_points(on_pairs)
    off_points = get_points(off_pairs)
    if on_points.size + off_points.size == 0:
        raise ValueError('No pair values are available to plot.')

    all_points = np.concatenate((on_points, off_points), axis=0)
    x_edges = np.histogram_bin_edges(all_points[:, 0], bins=bins)
    y_edges = np.histogram_bin_edges(all_points[:, 1], bins=bins)
    on_counts, _, _ = np.histogram2d(
        on_points[:, 0], on_points[:, 1], bins=(x_edges, y_edges)
    )
    off_counts_raw, _, _ = np.histogram2d(
        off_points[:, 0], off_points[:, 1], bins=(x_edges, y_edges)
    )

    excess = on_counts - off_counts_raw / n_off_windows
    limit = float(np.max(np.abs(excess)))
    if limit == 0:
        limit = 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    mesh = ax.pcolormesh(
        x_edges, y_edges, excess.T, cmap='RdBu_r', norm=norm, shading='auto'
    )
    ax.figure.colorbar(
        mesh, ax=ax, label='On-time − normalized off-time counts'
    )
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f'Background-subtracted {x_col} vs {y_col}')
    ax.figure.tight_layout()
    plt.show()
    return ax


def plot_coincidence_time(df, unit_conversion=1000):
    """
    Plots the IBD coincidence time distribution in physical units (us).
    Default unit_conversion=1000 input is in ns.
    """
    prompt = df[df['label'] == 1][['pair_id', 'time']].rename(columns={'time': 't_p'})
    delayed = df[df['label'] == 2][['pair_id', 'time']].rename(columns={'time': 't_d'})
    coincidence_df = pd.merge(prompt, delayed, on='pair_id')
    
    coincidence_df['delta_t_us'] = (coincidence_df['t_d'] - coincidence_df['t_p']) / unit_conversion
    tau_measured = round(coincidence_df['delta_t_us'].mean(), 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    sns.histplot(
        data=coincidence_df, x='delta_t_us', bins=100, 
        stat="density", element="step", color="navy", alpha=0.3, ax=ax1
    )

    t_range = np.linspace(0, coincidence_df['delta_t_us'].max(), 500)
    ax1.plot(t_range, (1/tau_measured) * np.exp(-t_range/tau_measured), 
             color='crimson', lw=2, label=f'Fit: $\\tau$ = {tau_measured:.2f} $\\mu$s')
    
    ax1.set_title('Linear Scale: PDF of Neutron Capture', fontsize=13)
    ax1.set_xlabel(r'$\Delta t$ [$\mu$s]')
    ax1.set_ylabel('Probability Density')
    ax1.legend()

    sns.histplot(
        data=coincidence_df, x='delta_t_us', bins=100, 
        stat="count", element="step", color="navy", alpha=0.3, log_scale=(False, True), ax=ax2
    )
    ax2.set_title('Log Scale: Linearity Check (Stochastic Process)', fontsize=13)
    ax2.set_xlabel(r'$\Delta t$ [$\mu$s]')
    ax2.set_ylabel('Log(Counts)')
    
    ax2.axvline(tau_measured, color='crimson', linestyle='--', alpha=0.7, 
                label=f'Mean Time ($\\tau$)')
    ax2.legend()

    plt.suptitle('IBD Coincidence Time Analysis: Thermal Neutron Capture', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
    
    return tau_measured