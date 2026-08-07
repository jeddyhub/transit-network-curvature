"""Figures.

Everything here is matplotlib-only so the repo runs without a GIS stack. The
geographic plots use raw lat/lon with an aspect correction rather than a
projection, which is fine at metro scale and keeps the dependency list short.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def _aspect(ax, lats):
    ax.set_aspect(1 / np.cos(np.radians(np.mean(lats))))


def plot_curvature_map(
    G: nx.Graph,
    edge_curvature: dict,
    ax=None,
    cmap: str = "coolwarm",
    linewidth: float = 1.2,
    title: str = "Link resistance curvature, RTD network",
    symmetric: bool = True,
):
    """Draw the network in geographic space, coloured by edge curvature."""
    ax = ax or plt.subplots(figsize=(11, 12))[1]
    segments, values = [], []
    for u, v in G.edges():
        key = (u, v) if str(u) <= str(v) else (v, u)
        val = edge_curvature.get(key, np.nan)
        if not np.isfinite(val):
            continue
        segments.append(
            [
                (G.nodes[u]["lon"], G.nodes[u]["lat"]),
                (G.nodes[v]["lon"], G.nodes[v]["lat"]),
            ]
        )
        values.append(val)

    values = np.array(values)
    if symmetric:
        lim = np.nanpercentile(np.abs(values), 98)
        vmin, vmax = -lim, lim
    else:
        vmin, vmax = np.nanpercentile(values, [2, 98])

    lc = LineCollection(segments, cmap=cmap, linewidths=linewidth)
    lc.set_array(values)
    lc.set_clim(vmin, vmax)
    ax.add_collection(lc)
    ax.autoscale()
    _aspect(ax, [G.nodes[n]["lat"] for n in G.nodes])
    ax.set_title(title)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    plt.colorbar(lc, ax=ax, shrink=0.6, label="curvature")
    return ax


def plot_node_curvature_map(G: nx.Graph, node_curvature: dict, ax=None,
                            title: str = "Node resistance curvature"):
    ax = ax or plt.subplots(figsize=(11, 12))[1]
    lons = [G.nodes[n]["lon"] for n in G.nodes]
    lats = [G.nodes[n]["lat"] for n in G.nodes]
    vals = np.array([node_curvature.get(n, np.nan) for n in G.nodes])
    lim = np.nanpercentile(np.abs(vals), 98)

    segs = [
        [(G.nodes[u]["lon"], G.nodes[u]["lat"]), (G.nodes[v]["lon"], G.nodes[v]["lat"])]
        for u, v in G.edges()
    ]
    ax.add_collection(LineCollection(segs, colors="0.85", linewidths=0.5, zorder=1))
    sc = ax.scatter(lons, lats, c=vals, cmap="coolwarm", s=6, vmin=-lim, vmax=lim, zorder=2)
    ax.autoscale()
    _aspect(ax, lats)
    ax.set_title(title)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="p_i")
    return ax


def plot_curvature_distribution(curvatures: dict, ax=None, bins: int = 60,
                                title: str = "Curvature distribution"):
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    vals = np.array([v for v in curvatures.values() if np.isfinite(v)])
    ax.hist(vals, bins=bins, color="#3b6ea5", edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="k", linewidth=0.8, linestyle="--")
    ax.set_xlabel("curvature")
    ax.set_ylabel("edges")
    ax.set_title(f"{title}  (n={vals.size}, mean={vals.mean():.3f})")
    return ax


def plot_flow_history(H: nx.Graph, ax=None):
    """Curvature statistics over Ricci flow iterations."""
    import pandas as pd

    ax = ax or plt.subplots(figsize=(7, 4))[1]
    hist = pd.DataFrame(H.graph.get("flow_history", []))
    if hist.empty:
        return ax
    ax.plot(hist["iteration"], hist["mean_curvature"], marker="o", label="mean")
    ax.plot(hist["iteration"], hist["min_curvature"], marker="s", label="min")
    ax.fill_between(
        hist["iteration"],
        hist["mean_curvature"] - hist["std_curvature"],
        hist["mean_curvature"] + hist["std_curvature"],
        alpha=0.2,
    )
    ax.axhline(0, color="k", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Ricci flow iteration")
    ax.set_ylabel("Ollivier-Ricci curvature")
    ax.legend()
    ax.set_title("Curvature under Ricci flow")
    return ax


def plot_predictor_vs_truth(merged, pred_col: str, truth_col: str = "fragility_score",
                            ax=None, label_top: int = 8):
    """Scatter of a cheap predictor against expensive ground truth."""
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    ax.scatter(merged[pred_col], merged[truth_col], s=22, alpha=0.7, color="#3b6ea5")
    for _, row in merged.nlargest(label_top, truth_col).iterrows():
        ax.annotate(
            str(row.get("label", row["target"]))[:18],
            (row[pred_col], row[truth_col]),
            fontsize=7,
            alpha=0.8,
        )
    ax.set_xlabel(pred_col)
    ax.set_ylabel(f"{truth_col} (ablation)")
    ax.set_title("Cheap predictor vs. expensive ground truth")
    return ax


def plot_evaluation_bars(scores, metric: str = "spearman_rho", ax=None):
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    d = scores.dropna(subset=[metric]).sort_values(metric)
    colors = ["#3b6ea5" if "resistance" in p else "#b0b0b0" for p in d["predictor"]]
    ax.barh(d["predictor"], d[metric], color=colors)
    ax.axvline(0, color="k", linewidth=0.8)
    ax.set_xlabel(metric)
    ax.set_title(f"Predictor performance ({metric})")
    return ax
