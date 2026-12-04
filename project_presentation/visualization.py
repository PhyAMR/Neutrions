"""Plotting functions for the presentation project."""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.axes import Axes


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