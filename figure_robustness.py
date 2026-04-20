#!/usr/bin/env python3
"""
fig_59_robustness.py
Two-panel robustness figure:
  Left  — P(consensus) vs Δω for three initial distributions
           (Uniform, Triangular, Gaussian-clipped)  — new simulations
  Right — P(consensus) vs Δω, varying p and d — re-uses existing CSVs
"""

import importlib.util, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

_HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("bcn", _HERE / "CódigoBCN_opinion.py")
_mod  = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)

build_network     = _mod.build_network
run_simulation    = _mod.run_simulation
make_uniform_init = _mod.make_uniform_init

OUTPUT_DIR = _HERE / "figures_opinion"; OUTPUT_DIR.mkdir(exist_ok=True)
DPI = 150

plt.rcParams.update({'font.family': 'DejaVu Sans',
                     'axes.spines.top': False, 'axes.spines.right': False})


def make_triangular_init(nodes, rng, low, high):
    mid = (low + high) / 2
    w   = {n: float(rng.triangular(low, mid, high)) for n in nodes}
    th  = {n: float(rng.uniform(-np.pi, np.pi))     for n in nodes}
    return w, th


def make_gaussian_init(nodes, rng, low, high):
    mu  = (low + high) / 2
    sig = (high - low) / 6
    w   = {n: float(np.clip(rng.normal(mu, sig), low, high)) for n in nodes}
    th  = {n: float(rng.uniform(-np.pi, np.pi))              for n in nodes}
    return w, th


def figure_robustness(n_seeds=15, max_iter=800):
    rng   = np.random.default_rng(99)
    p, d  = 3, 3
    net   = build_network(p, d)
    nodes = net['nodes']

    # Δω values (skip 0 to avoid degenerate triangular)
    omega_max_vals = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    omega_min      = 0.5
    divs           = [v - omega_min for v in omega_max_vals]

    # ── Panel 1: initial distribution (run new sims) ──────────────────────
    print(f"  Panel 1: distribution robustness ({n_seeds} seeds each) …")
    p_unif, p_tri, p_gauss = [], [], []
    for omax in omega_max_vals:
        bu, bt, bg = [], [], []
        for _ in range(n_seeds):
            w0u, th0u = make_uniform_init(nodes, rng, omega_min, omax)
            w0t, th0t = make_triangular_init(nodes, rng, omega_min, omax)
            w0g, th0g = make_gaussian_init(nodes, rng, omega_min, omax)
            bu.append(int(run_simulation(net, w0u, th0u, root_rule='R2',
                                         max_iter=max_iter, tol=0.05)['consensus']))
            bt.append(int(run_simulation(net, w0t, th0t, root_rule='R2',
                                         max_iter=max_iter, tol=0.05)['consensus']))
            bg.append(int(run_simulation(net, w0g, th0g, root_rule='R2',
                                         max_iter=max_iter, tol=0.05)['consensus']))
        p_unif.append(np.mean(bu))
        p_tri.append(np.mean(bt))
        p_gauss.append(np.mean(bg))

    # ── Panel 2: reuse existing phase-diagram CSVs ────────────────────────
    print("  Panel 2: reading existing phase-diagram CSVs …")
    df_p = pd.read_csv(OUTPUT_DIR / 'data_52_phase_p.csv')
    df_d = pd.read_csv(OUTPUT_DIR / 'data_52_phase_d.csv')
    # omega_min=0.5 in those runs; diversity = omega_max - 0.5
    div_p  = df_p['omega_max'].values - 0.5

    # ── Plot ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1
    ax = axes[0]
    ax.plot(divs, p_unif,  'o-',  color='#4C72B0', lw=2, ms=7, label='Uniform')
    ax.plot(divs, p_tri,   's--', color='#DD8452', lw=2, ms=7, label='Triangular')
    ax.plot(divs, p_gauss, '^:',  color='#55A868', lw=2, ms=7,
            label='Gaussian (clipped)')
    ax.set_xlabel('Initial diversity $\\Delta\\omega$', fontsize=12)
    ax.set_ylabel('$P(\\mathrm{sync})$', fontsize=12)
    ax.set_title('(a) Robustness to initial distribution\n($p=3$, $d=3$, R2)',
                 fontsize=11)
    ax.set_ylim(-0.05, 1.12); ax.legend(fontsize=10); ax.grid(alpha=0.2)

    # Panel 2: two sub-plots sharing the same axes object (lines for p and d)
    ax   = axes[1]
    cols_p = {'p=2': '#1f77b4', 'p=3': '#ff7f0e', 'p=4': '#2ca02c'}
    cols_d = {'d=2': '#9467bd', 'd=3': '#8c564b', 'd=4': '#e377c2'}

    for col in ['p=2', 'p=3', 'p=4']:
        ax.plot(div_p, df_p[col].values, 'o-', color=cols_p[col], lw=1.8,
                ms=6, label=col + ' (vary $p$, $d=3$)')
    div_d = df_d['omega_max'].values - 0.5
    for col in ['d=2', 'd=3', 'd=4']:
        ax.plot(div_d, df_d[col].values, 's--', color=cols_d[col], lw=1.8,
                ms=6, label=col + ' (vary $d$, $p=3$)')

    ax.set_xlabel('Initial diversity $\\Delta\\omega$', fontsize=12)
    ax.set_ylabel('$P(\\mathrm{sync})$', fontsize=12)
    ax.set_title('(b) Robustness over tree parameters $(p,d)$\n(R2, data from §\\ref{sec:phase})',
                 fontsize=11)
    ax.set_ylim(-0.05, 1.12)
    ax.legend(fontsize=8.5, ncol=2, loc='upper right'); ax.grid(alpha=0.2)

    fig.suptitle(
        'Robustness analysis of the BCN adaptive model',
        fontsize=13, y=1.02
    )
    fig.tight_layout()
    for ext in ('.png', '.pdf'):
        fig.savefig(OUTPUT_DIR / f'fig_59_robustness{ext}', dpi=DPI,
                    bbox_inches='tight')
    plt.close(fig)
    print("  Saved fig_59_robustness")


if __name__ == '__main__':
    figure_robustness(n_seeds=15, max_iter=800)
    print("Done.")
