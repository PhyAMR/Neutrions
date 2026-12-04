"""Plotting functions for the presentation project."""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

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