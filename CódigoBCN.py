# -*- coding: utf-8 -*-
"""
Clustering recursivo por rango (bisección) + sincronía por tol_range
- Si span(w) <= tol_range -> sincronía global
- Si no -> partir recursivamente por el punto medio del intervalo [wmin,wmax]
           hasta que cada grupo tenga span <= tol_range
Incluye: animación con barra fija + exportación CSV
"""

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
import pandas as pd


# ============================================================
# 1. CONSTRUCCIÓN DE LA RED p-ÁDICA
# ============================================================

def build_p_tree(depth, p):
    G = nx.Graph()
    digits = [str(i) for i in range(p)]

    def add_node(label, level):
        G.add_node(label)
        if level < depth:
            for d in digits:
                child = label + d
                G.add_edge(label, child)
                add_node(child, level + 1)

    add_node('0', 0)
    return G


def compute_positions(G, p, depth, x_scale=3.0, y_scale=1.0,
                      first_level_scale=1.0, per_level_scale=1.0):
    pos = {}
    for node in G.nodes():
        L = len(node) - 1
        if L == 0:
            pos[node] = (0.0, 0.0)
        else:
            idx_val = int(node[1:], p)
            total = p**L
            frac = (idx_val + 0.5) / total
            x = (frac * 2 - 1)
            x *= x_scale * (first_level_scale if L == 1 else 1.0) * (per_level_scale ** L)
            y = -y_scale * L
            pos[node] = (x, y)
    return pos


def compute_ancestors(nodes):
    return {node: [node[:-k] for k in range(1, len(node))] for node in nodes}


def compute_descendants(nodes):
    return {node: [m for m in nodes if m.startswith(node) and m != node] for node in nodes}


# ============================================================
# 2. INICIALIZACIÓN
# ============================================================

def wrap_angle(x):
    return ((x + np.pi) % (2*np.pi)) - np.pi


def initialize_frequencies_uniform(nodes, rng, low=0.0, high=5.0):
    return {node: float(rng.uniform(low, high)) for node in nodes}


def initialize_phases(nodes, rng, low=-np.pi, high=np.pi):
    return {node: float(rng.uniform(low, high)) for node in nodes}


# ============================================================
# 3. ESTRUCTURA JERÁRQUICA
# ============================================================

def build_network_structures(G, p):
    nodes = sorted(
        G.nodes(),
        key=lambda n: (len(n) - 1, int(n[1:], p) if len(n) > 1 else 0)
    )
    ancestors_dict = compute_ancestors(nodes)
    descendants_dict = compute_descendants(nodes)
    lvl = {node: len(node) - 1 for node in nodes}
    neighbors = {n: ancestors_dict[n] + descendants_dict[n] for n in nodes}
    leaves = {n for n in nodes if len(descendants_dict[n]) == 0}
    return nodes, lvl, neighbors, leaves, ancestors_dict, descendants_dict


# ============================================================
# 4. ACOPLAMIENTO Y MEDIDAS
# ============================================================

def compute_BCN_map(nodes, neighbors, w):
    avg_i = {}
    for i in nodes:
        neigh_i = neighbors[i]
        avg_i[i] = np.mean([abs(w[i] - w[k]) for k in neigh_i]) if neigh_i else 0.0

    BCN = {}
    for j in nodes:
        neigh_j = neighbors[j]
        BCN[j] = j if not neigh_j else min(neigh_j, key=lambda i: (avg_i[i], len(i)))

    w_bcn = {j: w[BCN[j]] for j in nodes}
    return BCN, avg_i, w_bcn


def compute_k_bcn_map(BCN, lvl, p):
    return {j: p**(-lvl[b]) for j, b in BCN.items()}


def compute_A_map(theta, neighbors):
    A_map = {}
    for i, neigh in neighbors.items():
        if not neigh:
            A_map[i] = 0.0
        else:
            z = np.mean(np.exp(1j * np.array([theta[j] for j in neigh])))
            A_map[i] = np.abs(z)
    return A_map


def freq_dispersion(w, nodes):
    vals = np.array([w[n] for n in nodes], dtype=float)
    return float(np.std(vals))


def freq_range_vec(w_vec):
    return float(w_vec.max() - w_vec.min())


# ============================================================
# 4b. CLUSTERING RECURSIVO POR RANGO (bisección por punto medio)
# ============================================================

def split_clusters_midrange(w_dict, tol, min_size=1, max_depth=50):
    """
    Clustering recursivo:
    - Si span(w) <= tol => cluster
    - Si no => divide por m=(min+max)/2 y recurre
    - Si la división por m falla (un lado vacío), divide por mediana.
    """
    items = list(w_dict.items())
    if not items:
        return []

    def _recurse(items_local, depth):
        if not items_local:
            return []
        if depth >= max_depth:
            return [[n for n, _ in items_local]]

        ws = np.array([wi for _, wi in items_local], dtype=float)
        wmin = float(ws.min())
        wmax = float(ws.max())
        span = wmax - wmin

        if span <= tol or len(items_local) <= min_size:
            return [[n for n, _ in items_local]]

        mid = 0.5 * (wmin + wmax)
        left  = [(n, wi) for n, wi in items_local if wi <= mid]
        right = [(n, wi) for n, wi in items_local if wi >  mid]

        # fallback: cortar por mediana si mid no separa
        if len(left) == 0 or len(right) == 0:
            items_sorted = sorted(items_local, key=lambda kv: kv[1])
            k = len(items_sorted) // 2
            left = items_sorted[:k]
            right = items_sorted[k:]
            if len(left) == 0 or len(right) == 0:
                return [[n for n, _ in items_local]]

        return _recurse(left, depth + 1) + _recurse(right, depth + 1)

    return _recurse(items, 0)


def cluster_stats_from_list(clusters):
    sizes = [len(c) for c in clusters] if clusters else []
    largest = max(sizes) if sizes else 0
    n_clusters = len(clusters)
    return sizes, largest, n_clusters


# ============================================================
# 5. DINÁMICA
# ============================================================

def update_frequencies(w, A_map, k_bcn, w_bcn, leaves, p, depth):
    w_new = {}
    for j, wj in w.items():
        
        #Raíz con BCN
        # gamma = (1.0 - A_map[j]) * k_bcn[j]
        # w_new[j] = wj + gamma * (w_bcn[j] - wj)
        
        #Raíz fija
        # if j == '0':
        #     w_new[j] = wj   
        # else:
        #     gamma = (1.0 - A_map[j]) * k_bcn[j]
        #     w_new[j] = wj + gamma * (w_bcn[j] - wj)
        
        
        #Feedback hojas
        if j == '0':
            leaf_values = [w[l] for l in leaves]
            avg_leaf = float(np.mean(leaf_values)) if len(leaf_values) else wj
            eta = p**(-depth)
            w_new[j] = (1 - eta) * wj + eta * avg_leaf
        else:
            gamma = (1.0 - A_map[j]) * k_bcn[j]
            w_new[j] = wj + gamma * (w_bcn[j] - wj)
        
    return w_new


def integrate_phases(theta, w, dt):
    # Opción A: theta^{k+1} = theta^k + dt * w^k
    for i in theta:
        theta[i] = wrap_angle(theta[i] + dt * w[i])
    return theta


# ============================================================
# 6. DIBUJO (barra fija en cax)
# ============================================================

def draw_state(fig, ax_net, ax_color, cbar_holder,
              current_iter, w, nodes, G, pos,
              largest_cluster_history, dispersion_history, span_history,
              iterations, pause_sec, title_extra=""):

    ax_net.clear()
    ax_color.clear()

    # --- Red: colores discretos por bins (usando barra fija) ---
    w_vec_local = np.array([w[n] for n in nodes], dtype=float)
    bins_real = cbar_holder["bins_real"]
    cmap_disc = cbar_holder["cmap_disc"]
    N_BINS_COLOR = cbar_holder["N_BINS_COLOR"]

    inds = np.digitize(w_vec_local, bins_real, right=False) - 1
    inds = np.clip(inds, 0, N_BINS_COLOR - 1)

    nx.draw_networkx_edges(G, pos, ax=ax_net, edge_color='gray')
    nx.draw_networkx_nodes(
        G, pos, ax=ax_net, nodelist=nodes,
        node_size=120,
        node_color=inds,
        cmap=cmap_disc,
        vmin=0, vmax=N_BINS_COLOR - 1
    )
    nx.draw_networkx_labels(G, pos, ax=ax_net, font_size=8)
    ax_net.set_title("Frequency",fontsize=16)
    ax_net.axis("off")

    # --- Historia ---
    it_axis = range(1, len(largest_cluster_history) + 1)
    ax_color.plot(it_axis, largest_cluster_history, label='Largest cluster', linewidth=1)
    ax_color.plot(it_axis, dispersion_history, label='σ(w)', linewidth=1)
    ax_color.plot(it_axis, span_history, label='span(w)', linewidth=1)

    ax_color.set_xlim(1, iterations)
    ymax = max(
        max(largest_cluster_history) if largest_cluster_history else 1,
        max(dispersion_history) if dispersion_history else 1,
        max(span_history) if span_history else 1
    )
    ax_color.set_ylim(0, ymax * 1.1 + 1e-9)
    ax_color.set_xlabel("Iteration",fontsize=14)
    ax_color.set_ylabel("")
    ax_color.set_title(f"Iter {current_iter} {title_extra}")
    ax_color.legend(fontsize=8)

    fig.canvas.draw_idle()
    plt.pause(pause_sec)


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':

    # --- Parámetros ---
    p = 3
    depth = 3

    iterations = 10000
    dt = 0.01
    pause_sec = 0.1
    draw_every = 2

    N_BINS_COLOR = 30
    SEED = 1
    rng = np.random.default_rng(SEED)

    FREQ_LOW, FREQ_HIGH = 0.5, 5.0

    # --- Red ---
    G = build_p_tree(depth, p)
    nodes, lvl, neighbors, leaves, _, _ = build_network_structures(G, p)
    pos = compute_positions(G, p, depth)
    N = len(nodes)
    non_root_nodes = [n for n in nodes if n != '0']

    # --- Figura única + cax fijo ---
    plt.close('all')
    plt.ion()

    fig, (ax_net, ax_color) = plt.subplots(
        1, 2, figsize=(14, 5),
        gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    fig.subplots_adjust(wspace=0.25, right=0.88)

    cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
    plt.show()

    # --- Colorbar: crear UNA sola vez ---
    bins_real = np.linspace(FREQ_LOW, FREQ_HIGH, N_BINS_COLOR + 1)
    binw = bins_real[1] - bins_real[0]
    tol_range = 0.1*binw   # ajusta si deseas

    cmap_disc = ListedColormap(plt.cm.hot(np.linspace(0, 1, N_BINS_COLOR)))
    norm_cb = BoundaryNorm(bins_real, cmap_disc.N)

    mappable = plt.cm.ScalarMappable(norm=norm_cb, cmap=cmap_disc)
    mappable.set_array([])

    tick_vals = np.linspace(FREQ_LOW, FREQ_HIGH, 7)
    cbar = fig.colorbar(
        mappable, cax=cax,
        boundaries=bins_real,
        ticks=tick_vals,
        spacing="proportional",
        drawedges=True
    )
    cbar.set_label("Frequency",fontsize=18)
    cbar.ax.set_yticklabels([f"{v:.2f}" for v in tick_vals])

    cbar_holder = {
        "cax": cax,
        "cbar": cbar,
        "bins_real": bins_real,
        "cmap_disc": cmap_disc,
        "N_BINS_COLOR": N_BINS_COLOR
    }

    # --- Inicialización ---
    w = initialize_frequencies_uniform(nodes, rng, low=FREQ_LOW, high=FREQ_HIGH)
    theta = initialize_phases(nodes, rng)

    # --- Historias iniciales ---
    w_vec0 = np.array([w[n] for n in nodes], dtype=float)
    span0 = freq_range_vec(w_vec0)
    is_sync0 = (span0 <= tol_range)

    if is_sync0:
        largest0, ncl0 = N, 1
    else:
        clusters0 = split_clusters_midrange(w, tol=tol_range)
        _, largest0, ncl0 = cluster_stats_from_list(clusters0)

    largest_cluster_history = [largest0]
    dispersion_history = [freq_dispersion(w, nodes)]
    span_history = [span0]

    # --- Registros ---
    sync_times = []
    intervals = []
    w_history = []
    theta_history = []
    reset_events = []
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    # dibujo inicial
    draw_state(
        fig, ax_net, ax_color, cbar_holder,
        current_iter=0, w=w, nodes=nodes, G=G, pos=pos,
        largest_cluster_history=largest_cluster_history,
        dispersion_history=dispersion_history,
        span_history=span_history,
        iterations=iterations, pause_sec=pause_sec,
        title_extra=f"(largest={largest0}/{N}, #cl={ncl0}, span={span0:.3f}, tol={tol_range:.3f})"
    )

    # --- Loop ---
    for t in range(1, iterations + 1):

        BCN, _, w_bcn = compute_BCN_map(nodes, neighbors, w)
        k_bcn = compute_k_bcn_map(BCN, lvl, p)
        A_map = compute_A_map(theta, neighbors)

        w_old = w.copy()

        # actualiza w con theta^k y w^k
        w = update_frequencies(w_old, A_map, k_bcn, w_bcn, leaves, p=p, depth=depth)

        # actualiza theta con w^k
        theta = integrate_phases(theta, w_old, dt)

        w_vec = np.array([w[n] for n in nodes], dtype=float)
        span_now = freq_range_vec(w_vec)
        is_sync = (span_now <= tol_range)

        if is_sync:
            largest_cluster = N
            n_clusters = 1
        else:
            clusters = split_clusters_midrange(w, tol=tol_range)
            _, largest_cluster, n_clusters = cluster_stats_from_list(clusters)

        largest_cluster_history.append(largest_cluster)
        dispersion_history.append(freq_dispersion(w, nodes))
        span_history.append(span_now)

        # criterio de sincronía por rango
        if is_sync:
            sync_times.append(t)
            if len(sync_times) > 1:
                intervals.append(sync_times[-1] - sync_times[-2])

            selected = rng.choice(non_root_nodes, size=min(2, len(non_root_nodes)), replace=False)
            for n in selected:
                w[n] = float(rng.uniform(FREQ_LOW, FREQ_HIGH))

            reset_events.append({
                "iteration": t,
                "selected_nodes": list(selected),
                "selected_indices": [node_to_idx[n] for n in selected]
            })

        if (t % draw_every == 0) or (t == iterations):
            draw_state(
                fig, ax_net, ax_color, cbar_holder,
                current_iter=t, w=w, nodes=nodes, G=G, pos=pos,
                largest_cluster_history=largest_cluster_history,
                dispersion_history=dispersion_history,
                span_history=span_history,
                iterations=iterations, pause_sec=pause_sec,
                title_extra=f"(largest={largest_cluster}/{N}, #cl={n_clusters}, σ={dispersion_history[-1]:.3f}, span={span_now:.3f})"
            )

        w_history.append(np.array([w[n] for n in nodes], dtype=float))
        theta_history.append(np.array([theta[n] for n in nodes], dtype=float))

    print("Iteraciones con sincronización total (por rango):", sync_times)
    print("Intervalos entre sincronizaciones:", intervals)

    # --- Guardar figura final ---
    fig.savefig(
        r"A:\Proy_2025\Kuramoto\Datos_actualización_igual\feedback\estado_final.png",
        dpi=300, bbox_inches="tight"
    )

    # --- CSV ---
    node_labels = [f"n_{n}" for n in nodes]
    pd.DataFrame(w_history, columns=node_labels).to_csv("w_history.csv", index_label="iteration")
    pd.DataFrame(theta_history, columns=node_labels).to_csv("theta_history.csv", index_label="iteration")
    pd.DataFrame(reset_events).to_csv("reset_events.csv", index=False)

    print("Guardado: w_history.csv, theta_history.csv, reset_events.csv")
