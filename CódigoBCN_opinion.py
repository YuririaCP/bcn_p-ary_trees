# -*- coding: utf-8 -*-
"""
CódigoBCN_opinion.py
====================
Numerical experiments for Article 2:
  "Echo Chambers and Hierarchical Polarization in Adaptive Opinion Dynamics
   on Organizational Networks"
  Target journal: Applied Mathematics and Computation

Experiments
-----------
  §5.1  Baseline bistability  (consensus vs. cluster trajectories)
  §5.2  Phase diagram         P(consensus) vs initial diversity × tree params
  §5.3  Bimodal initial cond. two-camp distributions vs. uniform baseline
  §5.4  Stubborn agents       fixed-opinion nodes at different hierarchy levels
  §5.5  Targeted interventions strategic perturbation of cluster states

Usage
-----
  python CódigoBCN_opinion.py

All figures and CSV data are saved to OUTPUT_DIR (see configuration below).
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')          # headless rendering for batch runs
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

# Output directory (figures + CSV data)
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "figures_opinion"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global simulation defaults
DEFAULT_DT       = 0.01
DEFAULT_MAX_ITER = 3000
DEFAULT_TOL      = 0.10   # consensus threshold: span(w) < tol  ⟹  consensus


# ============================================================
# 1. NETWORK CONSTRUCTION
# ============================================================

def build_p_tree(depth, p):
    """Build a rooted p-ary tree of given depth as a networkx Graph."""
    G = nx.Graph()
    digits = [str(i) for i in range(p)]

    def _add(label, level):
        G.add_node(label)
        if level < depth:
            for d in digits:
                child = label + d
                G.add_edge(label, child)
                _add(child, level + 1)

    _add('0', 0)
    return G


def build_network_structures(G, p):
    """Compute auxiliary structures for tree G."""
    nodes = sorted(
        G.nodes(),
        key=lambda n: (len(n) - 1, int(n[1:], p) if len(n) > 1 else 0)
    )
    lvl         = {n: len(n) - 1 for n in nodes}
    ancestors   = {n: [n[:-k] for k in range(1, len(n))] for n in nodes}
    descendants = {n: [m for m in nodes if m.startswith(n) and m != n]
                   for n in nodes}
    neighbors   = {n: ancestors[n] + descendants[n] for n in nodes}
    leaves      = {n for n in nodes if not descendants[n]}
    return nodes, lvl, neighbors, leaves, ancestors, descendants


def build_network(p, depth):
    """Convenience wrapper: build tree and all structures."""
    G = build_p_tree(depth, p)
    nodes, lvl, neighbors, leaves, anc, desc = build_network_structures(G, p)
    return dict(G=G, nodes=nodes, lvl=lvl, neighbors=neighbors,
                leaves=leaves, ancestors=anc, descendants=desc,
                p=p, depth=depth)


# ============================================================
# 2. COUPLING AND DYNAMICS
# ============================================================

def compute_BCN_map(nodes, neighbors, w):
    """Best-Coupled-Neighbor map (Def. 3.2 in Article 1)."""
    avg_i = {}
    for i in nodes:
        ni = neighbors[i]
        avg_i[i] = np.mean([abs(w[i] - w[k]) for k in ni]) if ni else 0.0

    BCN   = {}
    for j in nodes:
        nj = neighbors[j]
        BCN[j] = j if not nj else min(nj, key=lambda i: (avg_i[i], len(i)))

    w_bcn = {j: w[BCN[j]] for j in nodes}
    return BCN, avg_i, w_bcn


def compute_k_bcn_map(BCN, lvl, p):
    """Coupling strength κ_j = p^{-ℓ(BCN(j))}."""
    return {j: p ** (-lvl[b]) for j, b in BCN.items()}


def compute_A_map(theta, neighbors):
    """Local phase-coherence order parameter A_j (Eq. 2.5 in Article 1)."""
    A_map = {}
    for i, neigh in neighbors.items():
        if not neigh:
            A_map[i] = 0.0
        else:
            z = np.mean(np.exp(1j * np.array([theta[j] for j in neigh])))
            A_map[i] = float(np.abs(z))
    return A_map


def update_opinions(w, A_map, k_bcn, w_bcn, leaves, p, depth,
                    root_rule='R3', stubborn=None):
    """
    One-step opinion update.

    root_rule
    ---------
    'R1' / 'I1'  Authoritarian  : root opinion is fixed
    'R2' / 'I2'  Adaptive       : root uses BCN coupling (same as non-root)
    'R3' / 'I3'  Bottom-up      : root = weighted average of leaf opinions

    stubborn : dict {node: fixed_opinion} — nodes that never update
    """
    if stubborn is None:
        stubborn = {}

    w_new = {}
    for j, wj in w.items():
        # Stubborn agents hold their opinion permanently
        if j in stubborn:
            w_new[j] = stubborn[j]
            continue

        if j == '0':
            if root_rule in ('R1', 'I1'):
                w_new[j] = wj                          # fixed
            elif root_rule in ('R2', 'I2'):
                gamma = (1.0 - A_map[j]) * k_bcn[j]
                w_new[j] = wj + gamma * (w_bcn[j] - wj)
            else:  # R3 / I3  (default — matches CódigoBCN.py)
                leaf_vals = [w[l] for l in leaves]
                avg_leaf  = float(np.mean(leaf_vals)) if leaf_vals else wj
                eta       = p ** (-depth)
                w_new[j]  = (1 - eta) * wj + eta * avg_leaf
        else:
            gamma    = (1.0 - A_map[j]) * k_bcn[j]
            w_new[j] = wj + gamma * (w_bcn[j] - wj)

    return w_new


def integrate_phases(theta, w, dt):
    """Euler step: θ_j^{k+1} = θ_j^k + dt · ω_j^k  (wrapped to [-π, π])."""
    for i in theta:
        theta[i] = ((theta[i] + dt * w[i] + np.pi) % (2 * np.pi)) - np.pi
    return theta


# ============================================================
# 3. CORE SIMULATION RUNNER
# ============================================================

def run_simulation(net, w_init, theta_init,
                   root_rule='R3', stubborn=None,
                   max_iter=DEFAULT_MAX_ITER, dt=DEFAULT_DT,
                   tol=DEFAULT_TOL, early_stop=True,
                   return_history=False):
    """
    Run one simulation on pre-built network `net`.

    Parameters
    ----------
    net           : dict from build_network()
    w_init        : dict {node: initial_opinion}
    theta_init    : dict {node: initial_phase}
    root_rule     : 'R1'/'I1', 'R2'/'I2', or 'R3'/'I3'
    stubborn      : dict {node: fixed_opinion} or None
    max_iter      : maximum iterations
    dt            : phase integration timestep
    tol           : consensus threshold — span(w) < tol ⟹ consensus
    early_stop    : stop as soon as consensus is first detected
    return_history: include per-step opinion array in result dict

    Returns
    -------
    dict with keys:
        'consensus'   : bool
        'conv_iter'   : int or None  (step when consensus first reached)
        'span_final'  : float
        'w_final'     : dict {node: opinion}
        'theta_final' : dict {node: phase}
        'w_history'   : np.ndarray shape (T, N)  [only if return_history]
    """
    nodes     = net['nodes']
    lvl       = net['lvl']
    neighbors = net['neighbors']
    leaves    = net['leaves']
    p         = net['p']
    depth     = net['depth']

    w     = dict(w_init)
    theta = dict(theta_init)

    conv_iter = None
    history   = [] if return_history else None

    for t in range(1, max_iter + 1):
        BCN, _, w_bcn = compute_BCN_map(nodes, neighbors, w)
        k_bcn         = compute_k_bcn_map(BCN, lvl, p)
        A_map         = compute_A_map(theta, neighbors)

        w_old = w.copy()
        w     = update_opinions(w_old, A_map, k_bcn, w_bcn, leaves,
                                 p, depth, root_rule, stubborn)
        theta = integrate_phases(theta, w_old, dt)

        w_arr = np.array([w[n] for n in nodes])
        span  = float(w_arr.max() - w_arr.min())

        if return_history:
            history.append(w_arr.copy())

        if span <= tol and conv_iter is None:
            conv_iter = t
            if early_stop:
                break

    w_arr      = np.array([w[n] for n in nodes])
    span_final = float(w_arr.max() - w_arr.min())

    result = {
        'consensus'  : span_final <= tol,
        'conv_iter'  : conv_iter,
        'span_final' : span_final,
        'w_final'    : w,
        'theta_final': theta,
        'nodes'      : nodes,
    }
    if return_history:
        result['w_history'] = np.array(history)
    return result


def make_uniform_init(nodes, rng, low=0.0, high=1.0):
    """Uniform opinion + phase initialization."""
    w     = {n: float(rng.uniform(low, high)) for n in nodes}
    theta = {n: float(rng.uniform(-np.pi, np.pi)) for n in nodes}
    return w, theta


# ============================================================
# 4. EXPERIMENT §5.1 — BASELINE BISTABILITY
# ============================================================

def experiment_baseline(n_seeds=30, max_iter=3000, tol=DEFAULT_TOL):
    """
    §5.1 Demonstrate bistability: show a consensus trajectory and a
    cluster (echo-chamber) trajectory side by side.
    """
    print("\n=== §5.1: Baseline Bistability ===")
    p, depth = 3, 3
    net   = build_network(p, depth)
    nodes = net['nodes']
    N     = len(nodes)
    om    = 2.0

    traj_cons, traj_clus = None, None
    seed = 0
    while (traj_cons is None or traj_clus is None) and seed < 200:
        rng      = np.random.default_rng(seed)
        w0, th0  = make_uniform_init(nodes, rng, 0.0, om)
        res      = run_simulation(net, w0, th0, root_rule='R3',
                                  max_iter=max_iter, tol=tol,
                                  early_stop=False, return_history=True)
        if res['consensus'] and traj_cons is None:
            traj_cons = res['w_history']
        if not res['consensus'] and traj_clus is None:
            traj_clus = res['w_history']
        seed += 1

    if traj_cons is None or traj_clus is None:
        print("  Warning: could not find both trajectory types; skipping §5.1.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cmap = plt.cm.tab20

    for idx in range(N):
        col = cmap(idx / N)
        axes[0].plot(traj_cons[:, idx], alpha=0.55, lw=1.2, color=col)
    axes[0].set_xlabel('Iteration', fontsize=12)
    axes[0].set_ylabel(r'Opinion $\omega_j$', fontsize=12)
    axes[0].set_title('Global consensus', fontsize=12)
    axes[0].grid(True, alpha=0.3)

    for idx in range(N):
        col = cmap(idx / N)
        axes[1].plot(traj_clus[:, idx], alpha=0.55, lw=1.2, color=col)
    axes[1].set_xlabel('Iteration', fontsize=12)
    axes[1].set_ylabel(r'Opinion $\omega_j$', fontsize=12)
    axes[1].set_title('Cluster / echo-chamber state', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        r'Bistability: Consensus vs.\ Cluster States'
        rf'  ($p={p}$, $d={depth}$, $\omega_{{\max}}={om}$)',
        fontsize=12)
    plt.tight_layout()

    _save_fig(fig, 'fig_51_baseline_bistability')
    print(f"  Saved fig_51_baseline_bistability")


# ============================================================
# 5. EXPERIMENT §5.2 — PHASE DIAGRAM
# ============================================================

def experiment_phase_diagram(n_seeds=30, max_iter=2000, tol=DEFAULT_TOL):
    """
    §5.2 Phase diagram: P(consensus) vs initial opinion diversity ω_max
    for different tree parameters.

    Two sweeps
    ----------
    (A) Vary branching p ∈ {2, 3, 4}, fix depth d = 3
    (B) Vary depth d ∈ {2, 3, 4}, fix branching p = 3

    For each (param, ω_max) pair: run `n_seeds` independent simulations
    with opinions drawn uniformly from [0, ω_max].
    """
    print("\n=== §5.2: Phase Diagram ===")
    omega_vals = np.linspace(0.5, 5.0, 10)

    # ---- Sweep A: vary p (d fixed) ----
    p_vals  = [2, 3, 4]
    d_fixed = 3
    pconsA  = np.zeros((len(omega_vals), len(p_vals)))

    for j, p in enumerate(p_vals):
        net = build_network(p, d_fixed)
        for i, om in enumerate(omega_vals):
            n_cons = 0
            for seed in range(n_seeds):
                rng     = np.random.default_rng(seed * 997 + int(om * 100) * 7 + j * 13)
                w0, th0 = make_uniform_init(net['nodes'], rng, 0.0, om)
                res     = run_simulation(net, w0, th0, root_rule='R3',
                                         max_iter=max_iter, tol=tol,
                                         early_stop=True)
                n_cons += int(res['consensus'])
            pconsA[i, j] = n_cons / n_seeds
        print(f"  p={p} done")

    # ---- Sweep B: vary depth d (p fixed) ----
    d_vals  = [2, 3, 4]
    p_fixed = 3
    pconsB  = np.zeros((len(omega_vals), len(d_vals)))

    for j, d in enumerate(d_vals):
        net = build_network(p_fixed, d)
        for i, om in enumerate(omega_vals):
            n_cons = 0
            for seed in range(n_seeds):
                rng     = np.random.default_rng(seed * 997 + int(om * 100) * 11 + j * 17 + 1000)
                w0, th0 = make_uniform_init(net['nodes'], rng, 0.0, om)
                res     = run_simulation(net, w0, th0, root_rule='R3',
                                         max_iter=max_iter, tol=tol,
                                         early_stop=True)
                n_cons += int(res['consensus'])
            pconsB[i, j] = n_cons / n_seeds
        print(f"  d={d} done")

    # ---- Plot ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    colors_A = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for j, p in enumerate(p_vals):
        axes[0].plot(omega_vals, pconsA[:, j], 'o-',
                     color=colors_A[j], label=f'$p={p}$', lw=2, ms=7)
    axes[0].axhline(0.5, ls='--', color='gray', lw=1, alpha=0.7)
    axes[0].set_xlabel(r'Initial diversity $\omega_{\max}$', fontsize=13)
    axes[0].set_ylabel(r'$P$(consensus)', fontsize=13)
    axes[0].set_title(rf'Vary branching $p$  (depth $d={d_fixed}$)', fontsize=12)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    colors_B = ['#d62728', '#9467bd', '#8c564b']
    for j, d in enumerate(d_vals):
        axes[1].plot(omega_vals, pconsB[:, j], 's-',
                     color=colors_B[j], label=f'$d={d}$', lw=2, ms=7)
    axes[1].axhline(0.5, ls='--', color='gray', lw=1, alpha=0.7)
    axes[1].set_xlabel(r'Initial diversity $\omega_{\max}$', fontsize=13)
    axes[1].set_title(rf'Vary depth $d$  (branching $p={p_fixed}$)', fontsize=12)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(r'Phase Diagram: Probability of Consensus vs.\ Initial Opinion Diversity',
                 fontsize=13)
    plt.tight_layout()
    _save_fig(fig, 'fig_52_phase_diagram')
    print("  Saved fig_52_phase_diagram")

    # Save data
    df_A = pd.DataFrame(pconsA, index=np.round(omega_vals, 3),
                         columns=[f'p={p}' for p in p_vals])
    df_B = pd.DataFrame(pconsB, index=np.round(omega_vals, 3),
                         columns=[f'd={d}' for d in d_vals])
    df_A.index.name = 'omega_max'
    df_B.index.name = 'omega_max'
    df_A.to_csv(os.path.join(OUTPUT_DIR, 'data_52_phase_p.csv'))
    df_B.to_csv(os.path.join(OUTPUT_DIR, 'data_52_phase_d.csv'))

    return pconsA, pconsB


# ============================================================
# 6. EXPERIMENT §5.3 — BIMODAL INITIAL CONDITIONS
# ============================================================

def experiment_bimodal(n_seeds=50, max_iter=3000, tol=DEFAULT_TOL):
    """
    §5.3 Bimodal initial conditions.

    Two-camp initialisation: agents are randomly split into two groups.
    Camp 1 opinions ~ U[0,          gap · ω_max]
    Camp 2 opinions ~ U[(1-gap) · ω_max, ω_max]

    Sweep: relative camp separation `gap` ∈ {0.05, 0.15, 0.30, 0.45}.
    Compare with a uniform baseline U[0, ω_max].

    Metrics: P(consensus), mean convergence time, opinion-span trajectories.
    """
    print("\n=== §5.3: Bimodal Initial Conditions ===")
    p, depth = 3, 3
    net   = build_network(p, depth)
    nodes = net['nodes']
    N     = len(nodes)
    om    = 2.0
    gap_vals = [0.05, 0.15, 0.30, 0.45]

    # ---- Uniform baseline ----
    pcons_uni  = 0
    conv_uni   = []
    trajs_uni  = []  # span trajectories for a sample (5 seeds only)
    for seed in range(n_seeds):
        rng     = np.random.default_rng(seed)
        w0, th0 = make_uniform_init(nodes, rng, 0.0, om)
        do_hist = (seed < 5)
        res     = run_simulation(net, w0, th0, root_rule='R3',
                                  max_iter=max_iter, tol=tol,
                                  early_stop=(not do_hist),
                                  return_history=do_hist)
        pcons_uni += int(res['consensus'])
        if res['consensus'] and res['conv_iter']:
            conv_uni.append(res['conv_iter'])
        if do_hist and 'w_history' in res:
            hist = res['w_history']
            trajs_uni.append(hist.max(axis=1) - hist.min(axis=1))

    pcons_uni /= n_seeds
    mean_conv_uni = float(np.mean(conv_uni)) if conv_uni else max_iter

    # ---- Bimodal sweeps ----
    pcons_bim    = np.zeros(len(gap_vals))
    conv_bim     = [[] for _ in gap_vals]
    trajs_bim_ex = []   # example trajectories for largest gap

    for g_idx, gap in enumerate(gap_vals):
        for seed in range(n_seeds):
            rng     = np.random.default_rng(seed + g_idx * 10000)
            perm    = rng.permutation(N)
            camp1   = [nodes[perm[i]] for i in range(N // 2)]
            camp2   = [nodes[perm[i]] for i in range(N // 2, N)]

            w0 = {}
            for n in camp1:
                w0[n] = float(rng.uniform(0.0, gap * om))
            for n in camp2:
                w0[n] = float(rng.uniform((1.0 - gap) * om, om))
            th0 = {n: float(rng.uniform(-np.pi, np.pi)) for n in nodes}

            do_hist = (g_idx == len(gap_vals) - 1 and seed < 5)
            res = run_simulation(net, w0, th0, root_rule='R3',
                                  max_iter=max_iter, tol=tol,
                                  early_stop=(not do_hist),
                                  return_history=do_hist)
            pcons_bim[g_idx] += int(res['consensus'])
            if res['consensus'] and res['conv_iter']:
                conv_bim[g_idx].append(res['conv_iter'])
            if do_hist and 'w_history' in res:
                hist = res['w_history']
                trajs_bim_ex.append(hist.max(axis=1) - hist.min(axis=1))

        pcons_bim[g_idx] /= n_seeds
        print(f"  gap={gap:.2f}: P(consensus)={pcons_bim[g_idx]:.2f}")

    mean_conv_bim = [float(np.mean(cv)) if cv else max_iter
                     for cv in conv_bim]

    # ---- Plot ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Panel 1: P(consensus)
    axes[0].axhline(pcons_uni, ls='--', color='steelblue', lw=2.5,
                    label=f'Uniform (P={pcons_uni:.2f})')
    axes[0].plot(gap_vals, pcons_bim, 'rs-', lw=2, ms=9, label='Bimodal')
    axes[0].set_xlabel('Relative camp separation', fontsize=12)
    axes[0].set_ylabel(r'$P$(consensus)', fontsize=12)
    axes[0].set_title('Consensus probability', fontsize=12)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Mean convergence time
    axes[1].axhline(mean_conv_uni, ls='--', color='steelblue', lw=2.5,
                    label='Uniform')
    axes[1].plot(gap_vals, mean_conv_bim, 'rs-', lw=2, ms=9, label='Bimodal')
    axes[1].set_xlabel('Relative camp separation', fontsize=12)
    axes[1].set_ylabel('Mean convergence time (steps)', fontsize=12)
    axes[1].set_title('Convergence speed (consensus cases only)', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Sample span trajectories
    T_ax = np.arange(1, max_iter + 1)
    for traj in trajs_uni:
        T = len(traj)
        axes[2].plot(T_ax[:T], traj, color='steelblue', alpha=0.45, lw=1.2)
    for traj in trajs_bim_ex:
        T = len(traj)
        axes[2].plot(T_ax[:T], traj, color='tomato', alpha=0.45, lw=1.2)
    axes[2].plot([], [], color='steelblue', lw=2, label='Uniform IC')
    axes[2].plot([], [], color='tomato',    lw=2,
                 label=f'Bimodal (gap={gap_vals[-1]:.2f})')
    axes[2].axhline(tol, ls=':', color='gray', lw=1.5, label='Consensus thr.')
    axes[2].set_xlabel('Iteration', fontsize=12)
    axes[2].set_ylabel(r'Frequency span $\Delta\omega$', fontsize=12)
    axes[2].set_title('Span evolution (sample trajectories)', fontsize=12)
    axes[2].set_xlim(0, max_iter)
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(rf'Bimodal vs.\ Uniform Initial Conditions  ($p={p}$, $d={depth}$)',
                 fontsize=13)
    plt.tight_layout()
    _save_fig(fig, 'fig_53_bimodal')
    print("  Saved fig_53_bimodal")

    # Save data
    df = pd.DataFrame({
        'gap'              : gap_vals,
        'P_consensus_bim'  : pcons_bim,
        'mean_conv_bim'    : mean_conv_bim,
        'P_consensus_uni'  : pcons_uni,
        'mean_conv_uni'    : mean_conv_uni,
    })
    df.to_csv(os.path.join(OUTPUT_DIR, 'data_53_bimodal.csv'), index=False)

    return pcons_bim


# ============================================================
# 7. EXPERIMENT §5.4 — STUBBORN AGENTS
# ============================================================

def experiment_stubborn_agents(n_seeds=40, max_iter=3000, tol=DEFAULT_TOL):
    """
    §5.4 Stubborn agents.

    A fraction f of agents hold fixed opinions (they never update w_j).
    Four placement strategies:
      'random'      : chosen uniformly at random
      'root_first'  : from the root downward (root, level-1, level-2, …)
      'leaves'      : leaf nodes only
      'boundary'    : half from top (root+level-1) and half from leaves

    Sweep: f ∈ {0.05, 0.10, 0.20, 0.30}, fixed p=3, d=3, ω_max=2.0.
    """
    print("\n=== §5.4: Stubborn Agents ===")
    p, depth   = 3, 3
    net        = build_network(p, depth)
    nodes      = net['nodes']
    lvl        = net['lvl']
    leaves     = net['leaves']
    N          = len(nodes)
    om         = 2.0

    f_vals     = [0.05, 0.10, 0.20, 0.30]
    strategies = ['random', 'root_first', 'leaves', 'boundary']
    s_labels   = {
        'random'    : 'Random',
        'root_first': 'Top-down (root first)',
        'leaves'    : 'Leaves only',
        'boundary'  : 'Boundary (root + leaves)',
    }

    root_nodes   = [n for n in nodes if lvl[n] == 0]
    level1_nodes = [n for n in nodes if lvl[n] == 1]
    leaf_nodes   = sorted(leaves)

    pcons = {s: np.zeros(len(f_vals)) for s in strategies}

    for s_idx, strategy in enumerate(strategies):
        for f_idx, f in enumerate(f_vals):
            k_stub = max(1, int(round(f * N)))
            n_cons = 0
            for seed in range(n_seeds):
                rng     = np.random.default_rng(seed + s_idx * 10000 + f_idx * 1000)
                w0, th0 = make_uniform_init(nodes, rng, 0.0, om)

                # Select stubborn nodes
                if strategy == 'random':
                    stub_list = list(
                        rng.choice(nodes, size=min(k_stub, N), replace=False)
                    )
                elif strategy == 'root_first':
                    ordered   = sorted(nodes, key=lambda n: lvl[n])
                    stub_list = ordered[:k_stub]
                elif strategy == 'leaves':
                    stub_list = list(
                        rng.choice(leaf_nodes,
                                   size=min(k_stub, len(leaf_nodes)),
                                   replace=False)
                    )
                else:  # 'boundary'
                    k_top  = k_stub // 2
                    k_bot  = k_stub - k_top
                    top    = (root_nodes + level1_nodes)[:k_top]
                    bottom = list(
                        rng.choice(leaf_nodes,
                                   size=min(k_bot, len(leaf_nodes)),
                                   replace=False)
                    )
                    stub_list = top + bottom

                stubborn = {n: w0[n] for n in stub_list}

                res = run_simulation(net, w0, th0, root_rule='R3',
                                      stubborn=stubborn,
                                      max_iter=max_iter, tol=tol,
                                      early_stop=True)
                n_cons += int(res['consensus'])

            pcons[strategy][f_idx] = n_cons / n_seeds

        print(f"  {strategy}: {pcons[strategy]}")

    # ---- Plot ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors  = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']

    for idx, s in enumerate(strategies):
        axes[0].plot(f_vals, pcons[s], marker=markers[idx],
                     color=colors[idx], lw=2, ms=8, label=s_labels[s])
    axes[0].set_xlabel('Fraction of stubborn agents $f$', fontsize=13)
    axes[0].set_ylabel(r'$P$(consensus)', fontsize=13)
    axes[0].set_title('Consensus probability vs.\ stubborn fraction', fontsize=12)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Bar chart at f = 0.10
    f_demo_idx  = 1   # f = 0.10
    bar_vals    = [pcons[s][f_demo_idx] for s in strategies]
    bar_labels  = [s_labels[s] for s in strategies]
    bars = axes[1].bar(bar_labels, bar_vals, color=colors[:len(strategies)],
                       edgecolor='black', alpha=0.85)
    axes[1].set_ylabel(r'$P$(consensus)', fontsize=13)
    axes[1].set_title(
        rf'By placement strategy  ($f={f_vals[f_demo_idx]:.2f}$)',
        fontsize=12)
    axes[1].set_ylim(0, 1.15)
    axes[1].grid(True, alpha=0.3, axis='y')
    for bar, v in zip(bars, bar_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     v + 0.03, f'{v:.2f}', ha='center', fontsize=11)
    axes[1].tick_params(axis='x', labelrotation=12)

    fig.suptitle(rf'Effect of Stubborn Agents  ($p={p}$, $d={depth}$)',
                 fontsize=13)
    plt.tight_layout()
    _save_fig(fig, 'fig_54_stubborn')
    print("  Saved fig_54_stubborn")

    # Save data
    rows = [{'strategy': s, 'f': f, 'P_consensus': pcons[s][f_idx]}
            for s in strategies for f_idx, f in enumerate(f_vals)]
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, 'data_54_stubborn.csv'), index=False)

    return pcons


# ============================================================
# 8. HELPERS FOR §5.5
# ============================================================

def _get_cluster_state(net, seed, om=2.0, max_iter=2000, tol=DEFAULT_TOL):
    """
    Run one simulation with the given seed; return (w_final, theta_final)
    only if the trajectory ends in a cluster (non-consensus) state.
    Returns (None, None) if consensus is reached.
    """
    nodes   = net['nodes']
    rng     = np.random.default_rng(seed)
    w0, th0 = make_uniform_init(nodes, rng, 0.0, om)
    res     = run_simulation(net, w0, th0, root_rule='R3',
                              max_iter=max_iter, tol=tol, early_stop=True)
    if not res['consensus']:
        return res['w_final'], res['theta_final']
    return None, None


def _apply_perturbation(w_cl, nodes, lvl, neighbors_dict, strategy, k, rng):
    """
    Perturb k nodes by resetting their opinions to the global mean.

    Strategies
    ----------
    'random'         : k nodes chosen uniformly at random
    'top_down'       : k nodes starting from the root (level 0, 1, 2, …)
    'boundary'       : k nodes whose opinions are closest to the global midpoint
    'high_dispersion': k nodes with highest local opinion standard deviation
    """
    w_arr       = np.array([w_cl[n] for n in nodes])
    global_mean = float(w_arr.mean())

    if strategy == 'random':
        chosen = list(rng.choice(nodes, size=min(k, len(nodes)), replace=False))

    elif strategy == 'top_down':
        ordered = sorted(nodes, key=lambda n: lvl[n])
        chosen  = ordered[:k]

    elif strategy == 'boundary':
        # Nodes closest to the midpoint of the opinion range
        w_min, w_max = w_arr.min(), w_arr.max()
        mid          = 0.5 * (w_min + w_max)
        sorted_nodes = sorted(nodes, key=lambda n: abs(w_cl[n] - mid))
        chosen       = sorted_nodes[:k]

    elif strategy == 'high_dispersion':
        # Nodes with the most heterogeneous neighborhood
        local_std = {}
        for n in nodes:
            neigh_vals = [w_cl[m] for m in neighbors_dict[n]]
            local_std[n] = float(np.std(neigh_vals)) if neigh_vals else 0.0
        sorted_nodes = sorted(nodes, key=lambda n: local_std[n], reverse=True)
        chosen       = sorted_nodes[:k]

    else:
        chosen = []

    # Apply: move chosen nodes to global mean
    w_new = dict(w_cl)
    for n in chosen:
        w_new[n] = global_mean

    return w_new, chosen


# ============================================================
# 9. EXPERIMENT §5.5 — TARGETED INTERVENTIONS
# ============================================================

def experiment_targeted_interventions(n_seeds=40,
                                       max_iter_settle=2000,
                                       max_iter_recover=2000,
                                       tol=DEFAULT_TOL):
    """
    §5.5 Targeted interventions for consensus recovery.

    Protocol
    --------
    1. Run until a cluster (non-consensus) steady state is reached.
    2. Perturb k selected agents (reset opinion to global mean).
    3. Continue simulation; record whether consensus is now achieved.

    Four intervention strategies: random, top_down, boundary, high_dispersion.
    Sweep: k ∈ {1, 2, 3, 5, 8, 12}.
    """
    print("\n=== §5.5: Targeted Interventions ===")
    p, depth   = 3, 3
    net        = build_network(p, depth)
    nodes      = net['nodes']
    lvl        = net['lvl']
    nbrs       = net['neighbors']
    N          = len(nodes)
    om         = 2.0

    k_vals     = sorted({1, 2, 3, 5, 8, min(12, N - 1)})
    strategies = ['random', 'top_down', 'boundary', 'high_dispersion']
    s_labels   = {
        'random'        : 'Random',
        'top_down'      : 'Top-down',
        'boundary'      : 'Boundary nodes',
        'high_dispersion': 'High dispersion',
    }

    pcons = {s: np.zeros(len(k_vals)) for s in strategies}

    for s_idx, strategy in enumerate(strategies):
        for k_idx, k in enumerate(k_vals):
            n_recovered = 0
            n_valid     = 0
            base        = s_idx * 100000 + k_idx * 5000
            attempt     = 0

            while n_valid < n_seeds:
                # Step 1: try to land in a cluster state
                w_cl, th_cl = _get_cluster_state(
                    net, seed=base + attempt, om=om,
                    max_iter=max_iter_settle, tol=tol)
                attempt += 1

                if w_cl is None:
                    if attempt > n_seeds * 8:
                        print(f"  WARNING: only {n_valid}/{n_seeds} valid "
                              f"cluster states for strategy={strategy}, k={k}")
                        break
                    continue

                n_valid += 1

                # Step 2: apply intervention
                rng_p          = np.random.default_rng(base + attempt + 999999)
                w_pert, chosen = _apply_perturbation(
                    w_cl, nodes, lvl, nbrs, strategy, k, rng_p)

                # Step 3: continue from perturbed state
                res = run_simulation(net, w_pert, th_cl, root_rule='R3',
                                      max_iter=max_iter_recover, tol=tol,
                                      early_stop=True)
                n_recovered += int(res['consensus'])

            denom = n_valid if n_valid > 0 else 1
            pcons[strategy][k_idx] = n_recovered / denom

        print(f"  {strategy}: {np.round(pcons[strategy], 2)}")

    # ---- Plot ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors  = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']

    # Panel 1: P(recovery) vs k
    for idx, s in enumerate(strategies):
        axes[0].plot(k_vals, pcons[s], marker=markers[idx],
                     color=colors[idx], lw=2, ms=8, label=s_labels[s])
    axes[0].set_xlabel('Number of perturbed agents $k$', fontsize=13)
    axes[0].set_ylabel(r'$P$(recovery to consensus)', fontsize=13)
    axes[0].set_title('Recovery probability vs.\ intervention size', fontsize=12)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Efficiency P(recovery) / k
    k_arr = np.array(k_vals, dtype=float)
    for idx, s in enumerate(strategies):
        eff = pcons[s] / k_arr
        axes[1].plot(k_vals, eff, marker=markers[idx],
                     color=colors[idx], lw=2, ms=8, label=s_labels[s])
    axes[1].set_xlabel('Number of perturbed agents $k$', fontsize=13)
    axes[1].set_ylabel(r'Efficiency $P$(recovery) / $k$', fontsize=13)
    axes[1].set_title(r'Intervention efficiency', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(rf'Targeted Interventions for Consensus Recovery'
                 rf'  ($p={p}$, $d={depth}$)',
                 fontsize=13)
    plt.tight_layout()
    _save_fig(fig, 'fig_55_interventions')
    print("  Saved fig_55_interventions")

    # Save data
    rows = [{'strategy': s, 'k': k, 'P_recovery': pcons[s][k_idx]}
            for s in strategies for k_idx, k in enumerate(k_vals)]
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, 'data_55_interventions.csv'), index=False)

    return pcons


# ============================================================
# 10. UTILITY
# ============================================================

def _save_fig(fig, name):
    """Save figure as PNG and PDF in OUTPUT_DIR."""
    base = os.path.join(OUTPUT_DIR, name)
    fig.savefig(base + '.png', dpi=150, bbox_inches='tight')
    fig.savefig(base + '.pdf', dpi=200, bbox_inches='tight')
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print("=" * 65)
    print("Opinion Dynamics Experiments — Article 2")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 65)
    t0 = time.time()

    # §5.1 Baseline bistability  (quick visual demonstration)
    experiment_baseline(n_seeds=30, max_iter=3000)

    # §5.2 Phase diagram  (P(consensus) vs diversity × tree params)
    experiment_phase_diagram(n_seeds=30, max_iter=2000)

    # §5.3 Bimodal initial conditions
    experiment_bimodal(n_seeds=50, max_iter=3000)

    # §5.4 Stubborn agents
    experiment_stubborn_agents(n_seeds=40, max_iter=3000)

    # §5.5 Targeted interventions
    experiment_targeted_interventions(n_seeds=40,
                                       max_iter_settle=2000,
                                       max_iter_recover=2000)

    elapsed = time.time() - t0
    print(f"\n{'=' * 65}")
    print(f"All experiments completed in {elapsed:.1f} s  "
          f"({elapsed/60:.1f} min)")
    print(f"Figures saved to: {OUTPUT_DIR}")
    print("=" * 65)
