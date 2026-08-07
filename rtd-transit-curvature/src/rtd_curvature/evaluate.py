"""Does curvature predict ablation damage?

This is where the project earns or loses its claim. Ablation gives a ranking of
routes by how much removing them hurts; curvature gives a ranking computed from
one factorization of the intact network. The question is how well the second
approximates the first, measured against baselines a transportation planner
would already reach for.

Baselines matter more than the headline number. Edge betweenness centrality is
the standard tool for exactly this task, and if resistance curvature merely
reproduces betweenness at higher cost, that is worth knowing and saying. The
comparison is set up so that outcome is reportable rather than embarrassing.

Metrics
-------
Spearman rho
    Rank agreement over all targets. Robust to the heavy tails that dominate
    these distributions.
Precision@k
    Of the k routes curvature flags as most fragile, how many are in the true
    top k. This is the metric that matches how the tool would actually be used:
    a screening step that decides where to spend the expensive analysis.
AUC
    Ability to separate "removal disconnects a nontrivial share of the network"
    from "removal does not", treating fragility as a detection problem.
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def route_predictors(
    G: nx.Graph,
    edge_curvature: dict | None = None,
    ollivier: dict | None = None,
    weight: str = "weight",
    betweenness_k: int | None = 500,
) -> pd.DataFrame:
    """Aggregate edge-level scores into one row per route.

    Aggregation is a modelling choice in its own right. A route is fragile if
    it contains *any* structurally critical link, not if it is critical on
    average, so the minimum curvature over a route's edges is the theoretically
    motivated statistic; mean and sum are carried along to test that.
    """
    from rtd_curvature.curvature import (
        link_resistance_curvature,
        weighted_degree_baseline,
    )
    from rtd_curvature.resistance import spanning_tree_centrality

    kappa = edge_curvature or link_resistance_curvature(G, weight=weight)
    degree = weighted_degree_baseline(G, weight=weight)
    tau = spanning_tree_centrality(G, weight=weight)

    # k is a pivot sample for approximate betweenness; exact when k >= n.
    k = min(betweenness_k, G.number_of_nodes()) if betweenness_k else None
    if k is not None and k >= G.number_of_nodes():
        k = None
    log.info("Computing edge betweenness (k=%s, exact=%s)", k, k is None)
    eb = (
        nx.edge_betweenness_centrality(G, k=k, weight="length", seed=0)
        if k
        else nx.edge_betweenness_centrality(G, weight="length")
    )
    eb = {_key(u, v): val for (u, v), val in eb.items()}

    bridges = {_key(u, v) for u, v in nx.bridges(G)}

    rows: dict[str, dict] = {}
    for u, v, d in G.edges(data=True):
        key = _key(u, v)
        for r in d.get("routes", ()):
            rec = rows.setdefault(
                r,
                {
                    "target": str(r),
                    "n_edges": 0,
                    "exclusive_edges": 0,
                    "bridge_edges": 0,
                    "total_trips": 0.0,
                    "_tau": [],
                    "_kappa": [],
                    "_degree": [],
                    "_ollivier": [],
                    "_betw": [],
                },
            )
            rec["n_edges"] += 1
            rec["exclusive_edges"] += int(len(d.get("routes", ())) == 1)
            rec["bridge_edges"] += int(key in bridges)
            rec["total_trips"] += float(d.get("trips", 0))
            rec["_tau"].append(tau.get(key, np.nan))
            rec["_kappa"].append(kappa.get(key, np.nan))
            rec["_degree"].append(degree.get(key, np.nan))
            rec["_betw"].append(eb.get(key, np.nan))
            if ollivier:
                rec["_ollivier"].append(ollivier.get(key, np.nan))

    out = []
    for rec in rows.values():
        row = {k: v for k, v in rec.items() if not k.startswith("_")}
        for name, vals in (
            ("spanning_tree", rec["_tau"]),
            ("resistance_curvature", rec["_kappa"]),
            ("degree", rec["_degree"]),
            ("ollivier", rec["_ollivier"]),
            ("betweenness", rec["_betw"]),
        ):
            arr = np.array([x for x in vals if np.isfinite(x)], dtype=float)
            if arr.size == 0:
                row[f"{name}_min"] = row[f"{name}_max"] = np.nan
                row[f"{name}_mean"] = row[f"{name}_sum"] = np.nan
                continue
            row[f"{name}_min"] = float(arr.min())
            row[f"{name}_max"] = float(arr.max())
            row[f"{name}_mean"] = float(arr.mean())
            row[f"{name}_sum"] = float(arr.sum())
        out.append(row)

    df = pd.DataFrame(out)
    # Sign convention: every pred_* column is oriented so that HIGHER means
    # PREDICTED MORE FRAGILE. Curvatures are negated (low curvature = fragile);
    # spanning-tree centrality already points the right way (tau -> 1 = bridge).
    for col in ("resistance_curvature", "ollivier"):
        for stat in ("min", "mean", "sum"):
            c = f"{col}_{stat}"
            if c in df.columns:
                df[f"pred_{c}"] = -df[c]
    df["pred_spanning_tree_max"] = df["spanning_tree_max"]
    df["pred_spanning_tree_mean"] = df["spanning_tree_mean"]
    df["pred_spanning_tree_sum"] = df["spanning_tree_sum"]
    df["pred_betweenness_sum"] = df.get("betweenness_sum")
    df["pred_betweenness_max"] = df.get("betweenness_mean")
    df["pred_degree_max"] = df["degree_max"]
    df["pred_exclusive_edges"] = df["exclusive_edges"]
    df["pred_bridge_edges"] = df["bridge_edges"]
    return df


def evaluate_predictors(
    ground_truth: pd.DataFrame,
    predictors: pd.DataFrame,
    truth_col: str = "fragility_score",
    k: int = 10,
    disconnect_threshold: float = 0.001,
) -> pd.DataFrame:
    """Score every ``pred_*`` column against the ablation ranking."""
    from scipy.stats import spearmanr, kendalltau

    df = ground_truth.merge(predictors, on="target", how="inner", suffixes=("", "_p"))
    if df.empty:
        raise ValueError("No overlap between ground truth and predictor targets.")
    log.info("Evaluating on %d targets", len(df))

    truth = df[truth_col].to_numpy(dtype=float)
    top_true = set(df.nlargest(k, truth_col)["target"])
    is_severe = (df["disconnected_fraction"] > disconnect_threshold).to_numpy()

    rows = []
    for col in [c for c in df.columns if c.startswith("pred_")]:
        pred = df[col].to_numpy(dtype=float)
        ok = np.isfinite(pred) & np.isfinite(truth)
        if ok.sum() < 3:
            continue
        rho, p_rho = spearmanr(pred[ok], truth[ok])
        tau, _ = kendalltau(pred[ok], truth[ok])
        top_pred = set(df.loc[ok].nlargest(k, col)["target"])
        rows.append(
            {
                "predictor": col.removeprefix("pred_"),
                "spearman_rho": rho,
                "spearman_p": p_rho,
                "kendall_tau": tau,
                f"precision_at_{k}": len(top_pred & top_true) / k,
                "auc_severe": _auc(pred[ok], is_severe[ok]),
                "n": int(ok.sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("spearman_rho", ascending=False).reset_index(drop=True)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC; NaN when one class is absent."""
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def cost_comparison(G: nx.Graph, n_targets: int) -> pd.DataFrame:
    """Wall-clock argument for the surrogate, measured rather than asserted."""
    import time

    from rtd_curvature.curvature import link_resistance_curvature
    from rtd_curvature.fragility import ablate_route, connectivity_metrics
    from rtd_curvature.resistance import sample_node_pairs

    t0 = time.perf_counter()
    link_resistance_curvature(G)
    curv_time = time.perf_counter() - t0

    routes = sorted({r for _, _, d in G.edges(data=True) for r in d.get("routes", ())})
    probe = routes[: min(3, len(routes))]
    pairs = sample_node_pairs(G, 2000)
    t0 = time.perf_counter()
    for r in probe:
        connectivity_metrics(ablate_route(G, r), set(G.nodes), pairs)
    per_ablation = (time.perf_counter() - t0) / max(len(probe), 1)

    return pd.DataFrame(
        [
            {"method": "resistance curvature (all edges)", "seconds": curv_time},
            {"method": "full ablation sweep (extrapolated)", "seconds": per_ablation * n_targets},
            {"method": "per-ablation cost", "seconds": per_ablation},
        ]
    )


def _key(u, v):
    return (u, v) if str(u) <= str(v) else (v, u)
