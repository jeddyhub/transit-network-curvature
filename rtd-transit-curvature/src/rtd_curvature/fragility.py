"""Ablation experiments: the ground truth this project is validated against.

The research question — where does losing one route or stop fragment
connectivity the most — has an exact answer that requires no curvature at all:
remove each route, recompute connectivity, rank by damage. The catch is cost.
Each ablation needs a fresh Laplacian factorization, so the exact answer is
O(|R|) linear solves, and it has to be redone whenever service changes.

Curvature is the cheap surrogate: one factorization gives every edge a score.
The scientific content of this project is therefore not "curvature is a
fragility measure" — that is an assertion — but the measured relationship
between the two, which ``evaluate.py`` reports. A weak correlation is a real
finding and is written up as such rather than hidden.

Damage is measured on three axes, because they genuinely disagree:

``efficiency_drop`` (headline)
    Relative fall in resistance efficiency, the mean of 1/R over a fixed pair
    sample with severed pairs counted as zero. Monotone under edge removal by
    Rayleigh's law, so disconnection and degradation sit on one scale.
``disconnected_fraction``
    Share of places no longer in the giant component. Catches catastrophic
    failure and is zero for most routes.
``lambda2_drop``
    Relative fall in algebraic connectivity: the classical spectral fragility
    measure, included so the curvature results have a familiar benchmark.

A note on a metric that is *not* used, because getting this wrong is easy and
silent. Mean effective resistance over surviving pairs looks like the natural
damage measure and is actively misleading: cutting a fragile branch deletes
the badly-connected pairs from the average, so the mean across survivors
improves. On a network with planted single-route branches, ranking by it puts
every redundant trunk route above every branch that strands passengers. It is
reported below as ``mean_resistance_survivors`` for diagnosis only, and the
composite deliberately ignores it.
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd

from rtd_curvature.resistance import (
    ResistanceSolver,
    resistance_efficiency,
    sample_node_pairs,
)

log = logging.getLogger(__name__)


def ablate_route(G: nx.Graph, route_id: str) -> nx.Graph:
    """Remove a route's exclusive links.

    An edge survives if any *other* route still serves it. This is the honest
    version: cutting the 15 does not delete Colfax Avenue, it deletes the
    segments only the 15 covers.
    """
    H = G.copy()
    doomed = [
        (u, v)
        for u, v, d in H.edges(data=True)
        if route_id in d.get("routes", ()) and len(d.get("routes", ())) == 1
    ]
    H.remove_edges_from(doomed)
    for u, v, d in H.edges(data=True):
        rts = d.get("routes")
        if rts and route_id in rts:
            d["routes"] = frozenset(rts - {route_id})
            d["weight"] = max(d["weight"] * (1 - 1 / max(len(rts), 1)), 1e-6)
            d["length"] = 1.0 / d["weight"]
    H.remove_nodes_from(list(nx.isolates(H)))
    return H


def ablate_stop(G: nx.Graph, node) -> nx.Graph:
    """Remove a place entirely (station closure)."""
    H = G.copy()
    H.remove_node(node)
    H.remove_nodes_from(list(nx.isolates(H)))
    return H


def ablate_edge(G: nx.Graph, u, v) -> nx.Graph:
    H = G.copy()
    H.remove_edge(u, v)
    H.remove_nodes_from(list(nx.isolates(H)))
    return H


def connectivity_metrics(
    G: nx.Graph,
    baseline_nodes: set | None = None,
    pairs: list | None = None,
    weight: str = "weight",
    compute_lambda2: bool = True,
) -> dict:
    """Connectivity summary of a (possibly ablated) graph."""
    baseline_nodes = baseline_nodes or set(G.nodes)
    n0 = len(baseline_nodes)

    if G.number_of_nodes() < 2:
        return {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "n_components": G.number_of_nodes(),
            "giant_fraction": 0.0,
            "disconnected_fraction": 1.0,
            "efficiency": 0.0,
            "mean_resistance_survivors": float("inf"),
            "lambda2": 0.0,
        }

    components = sorted(nx.connected_components(G), key=len, reverse=True)
    giant = G.subgraph(components[0]).copy()
    reachable = set(giant.nodes)
    disconnected = (n0 - len(reachable & baseline_nodes)) / max(n0, 1)

    efficiency = resistance_efficiency(G, pairs, weight=weight) if pairs else float("nan")

    # Diagnostic only -- see the module docstring for why this must not drive
    # the ranking.
    mean_r = float("nan")
    if pairs:
        surviving = [p for p in pairs if p[0] in reachable and p[1] in reachable]
        if surviving:
            solver = ResistanceSolver(giant, weight=weight)
            mean_r = float(np.mean(solver.resistance_pairs(surviving)))

    lam2 = float("nan")
    if compute_lambda2:
        try:
            lam2 = float(nx.algebraic_connectivity(giant, weight=weight, method="tracemin_lu"))
        except Exception:  # pragma: no cover - solver fallbacks vary
            lam2 = float("nan")

    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_components": len(components),
        "giant_fraction": len(components[0]) / max(G.number_of_nodes(), 1),
        "disconnected_fraction": disconnected,
        "efficiency": efficiency,
        "mean_resistance_survivors": mean_r,
        "lambda2": lam2,
    }


def fragility_table(
    G: nx.Graph,
    targets: list | None = None,
    mode: str = "route",
    n_pairs: int = 2000,
    weight: str = "weight",
    compute_lambda2: bool = True,
    objective: str = "fragmentation",
    pairs: list | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Ablate each target and record the damage. This is the ground truth.

    ``mode`` is ``"route"``, ``"stop"``, or ``"edge"``. The node-pair sample is
    drawn once and reused for every ablation so the resistance comparison is
    paired rather than independent — the difference between detecting a 2%
    degradation and drowning it in Monte Carlo noise.
    """
    pairs = pairs if pairs is not None else sample_node_pairs(G, n_samples=n_pairs, seed=seed)
    baseline_nodes = set(G.nodes)
    base = connectivity_metrics(
        G, baseline_nodes, pairs, weight=weight, compute_lambda2=compute_lambda2
    )
    log.info("Baseline: %s", {k: round(v, 4) if isinstance(v, float) else v for k, v in base.items()})

    if targets is None:
        if mode == "route":
            targets = sorted({r for _, _, d in G.edges(data=True) for r in d.get("routes", ())})
        elif mode == "stop":
            targets = list(G.nodes)
        else:
            targets = list(G.edges())

    rows = []
    for i, target in enumerate(targets, 1):
        if mode == "route":
            H = ablate_route(G, target)
            label = str(target)
        elif mode == "stop":
            H = ablate_stop(G, target)
            label = str(G.nodes[target].get("name", target))
        else:
            H = ablate_edge(G, *target)
            label = f"{target[0]}--{target[1]}"

        m = connectivity_metrics(
            H, baseline_nodes, pairs, weight=weight, compute_lambda2=compute_lambda2
        )
        rows.append(
            {
                "target": str(target),
                "label": label,
                "mode": mode,
                "edges_removed": G.number_of_edges() - m["n_edges"],
                "n_components": m["n_components"],
                "disconnected_fraction": m["disconnected_fraction"],
                "efficiency": m["efficiency"],
                "efficiency_drop": -_rel(m["efficiency"], base["efficiency"]),
                "mean_resistance_survivors": m["mean_resistance_survivors"],
                "lambda2": m["lambda2"],
                "lambda2_drop": -_rel(m["lambda2"], base["lambda2"]),
            }
        )
        if i % 10 == 0:
            log.info("Ablated %d/%d %ss", i, len(targets), mode)

    df = pd.DataFrame(rows)
    df["n_nodes_baseline"] = len(baseline_nodes)
    df["fragility_score"] = _composite_score(df, objective=objective)
    df["rank_by_efficiency"] = df["efficiency_drop"].rank(ascending=False)
    df["rank_by_fragmentation"] = _composite_score(df, "fragmentation").rank(ascending=False)
    df.attrs["baseline"] = base
    df.attrs["objective"] = objective
    return df.sort_values("fragility_score", ascending=False).reset_index(drop=True)


def _rel(value: float, base: float) -> float:
    if not np.isfinite(value) or not np.isfinite(base) or base == 0:
        return float("nan") if np.isfinite(base) else float("inf")
    return (value - base) / base


def _composite_score(df: pd.DataFrame, objective: str = "fragmentation") -> pd.Series:
    """Rank ablations by damage. Which damage is a choice, so it is a parameter.

    Two defensible objectives disagree on real networks, and the disagreement
    is substantive rather than technical:

    ``"fragmentation"`` (default)
        Lexicographic: strand anyone at all, and you outrank every ablation
        that stranded nobody; ties break on efficiency drop. This matches the
        question "where does losing one route fragment connectivity", and it
        matches how a transit agency thinks about service loss -- a stop with
        no service is a categorically different outcome from a slower trip.

    ``"efficiency"``
        Pure relative drop in resistance efficiency: average accessibility
        across the whole network, disconnection included as zero-conductance
        pairs.

    ``"combined"``
        Mean of the two after scaling to [0, 1].

    These genuinely differ. Peripheral branches contribute little to average
    efficiency precisely because they are peripheral, so amputating one is
    cheap by the efficiency measure and catastrophic by the fragmentation
    measure. On the synthetic feed with planted single-route branches, the two
    objectives produce almost disjoint top-tens. Neither is the right answer in
    the abstract; reporting only one without saying which is the error.
    """
    eff = df["efficiency_drop"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    disc = df["disconnected_fraction"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if objective == "efficiency":
        return eff
    if objective == "combined":
        return (_unit(eff) + _unit(disc)) / 2
    if objective != "fragmentation":
        raise ValueError(f"Unknown objective {objective!r}")

    # Lexicographic: disconnection first, efficiency as the tiebreak. Scaling
    # the tiebreak below the smallest possible disconnection step (1/n) keeps
    # the ordering exactly lexicographic rather than approximately so.
    return disc + _unit(eff) * (1.0 / (2.0 * max(df["n_nodes_baseline"].iat[0], 2)))


def _unit(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else pd.Series(0.0, index=s.index)
