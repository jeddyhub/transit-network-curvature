"""Ollivier-Ricci curvature and discrete Ricci flow.

Ollivier's curvature compares transport cost to distance:

    kappa(x, y) = 1 - W_1(m_x, m_y) / d(x, y),

where m_x is a lazy random-walk measure with idleness alpha and W_1 is the
Wasserstein-1 distance under the graph metric. Positive curvature means the
neighbourhoods of x and y overlap so much that mass barely has to move;
negative means the edge is a bottleneck between two poorly-connected regions.

Ricci flow then evolves the edge lengths,

    d_ij <- d_ij (1 - eps * kappa_ij),

renormalized to fix total length. Negatively curved edges lengthen and
positively curved ones contract, so after enough iterations the bottlenecks are
long and the well-connected clusters have collapsed. Cutting the longest edges
("surgery") recovers community structure; Ni, Lin, Luo, and Gao,
*Community detection on networks with Ricci flow* (Scientific Reports 9, 2019),
established this pipeline.

For a transit network the surgery output has a direct reading: the cut edges
are the links whose loss separates the system into pieces that cannot easily
reach one another. That is a fragility prediction the ablation study in
``fragility.py`` can check.

Note on which metric to use. Ollivier curvature needs a *distance*, and the
graph carries two: ``length`` (= 1/conductance, so frequent links are short)
and ``seconds`` (scheduled travel time). They answer different questions and
both are supported via ``distance``. Resistance distance is available too, and
is arguably the most internally consistent choice given the rest of the
pipeline, at the cost of being much more expensive.
"""

from __future__ import annotations

import logging
from typing import Callable

import networkx as nx
import numpy as np

log = logging.getLogger(__name__)


def _neighborhood_measure(G: nx.Graph, x, alpha: float, weight: str):
    """Lazy random-walk measure at ``x``: alpha at x, rest spread by weight."""
    nbrs = list(G.neighbors(x))
    if not nbrs:
        return [x], np.array([1.0])
    w = np.array([float(G[x][y].get(weight, 1.0)) for y in nbrs])
    total = w.sum()
    if total <= 0:
        w = np.ones(len(nbrs))
        total = w.sum()
    return [x] + nbrs, np.concatenate([[alpha], (1 - alpha) * w / total])


def ollivier_ricci_curvature(
    G: nx.Graph,
    alpha: float = 0.5,
    distance: str = "length",
    weight: str = "weight",
    method: str = "exact",
    edges=None,
) -> dict:
    """Ollivier-Ricci curvature for each edge.

    Parameters
    ----------
    alpha : float
        Idleness of the random walk. 0.5 is the usual default; alpha -> 1
        recovers something closer to a purely local measure.
    distance : str
        Edge attribute used as the metric. ``"length"`` (1/conductance),
        ``"seconds"``, or ``"resistance_distance"`` if precomputed.
    method : {"exact", "sinkhorn"}
        Exact solves the transport LP (POT's ``emd2``); ``sinkhorn`` uses
        entropic regularization, much faster on dense neighbourhoods and
        adequate when only the sign and rank of curvature are needed.
    """
    try:
        import ot
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Ollivier-Ricci curvature needs POT: pip install pot"
        ) from exc

    edges = list(G.edges()) if edges is None else list(edges)
    out = {}
    dist_cache: dict = {}

    for u, v in edges:
        src_nodes, src_mass = _neighborhood_measure(G, u, alpha, weight)
        dst_nodes, dst_mass = _neighborhood_measure(G, v, alpha, weight)
        C = _cost_matrix(G, src_nodes, dst_nodes, distance, dist_cache)

        if method == "sinkhorn":
            reg = max(C.max() * 0.05, 1e-6)
            w1 = float(ot.sinkhorn2(src_mass, dst_mass, C, reg, numItermax=500))
        else:
            w1 = float(ot.emd2(src_mass, dst_mass, C))

        d_uv = float(G[u][v].get(distance, 1.0))
        out[_key(u, v)] = 1.0 - w1 / d_uv if d_uv > 0 else np.nan

    return out


def _cost_matrix(G, src_nodes, dst_nodes, distance, cache) -> np.ndarray:
    """Pairwise shortest-path distances between two neighbourhoods.

    Distances are computed with a per-source Dijkstra restricted by a cutoff,
    then cached. All-pairs on the full graph would be the obvious approach and
    the wrong one: at RTD scale it is a 5000x5000 dense matrix recomputed on
    every flow iteration.
    """
    C = np.zeros((len(src_nodes), len(dst_nodes)))
    for i, s in enumerate(src_nodes):
        if s not in cache:
            cache[s] = nx.single_source_dijkstra_path_length(G, s, weight=distance)
        d_s = cache[s]
        for j, t in enumerate(dst_nodes):
            C[i, j] = d_s.get(t, np.inf)
    finite = C[np.isfinite(C)]
    if finite.size and not np.isfinite(C).all():
        C[~np.isfinite(C)] = finite.max() * 10
    return C


def ricci_flow(
    G: nx.Graph,
    iterations: int = 20,
    step: float = 0.5,
    alpha: float = 0.5,
    distance: str = "length",
    weight: str = "weight",
    method: str = "sinkhorn",
    normalize: bool = True,
    callback: Callable | None = None,
) -> nx.Graph:
    """Run discrete Ricci flow on edge lengths.

    Returns a copy of ``G`` whose ``distance`` attribute has been evolved, with
    the curvature at each iteration stored in ``H.graph["flow_history"]``.
    """
    H = G.copy()
    total0 = sum(float(d.get(distance, 1.0)) for _, _, d in H.edges(data=True))
    history = []

    for it in range(iterations):
        kappa = ollivier_ricci_curvature(
            H, alpha=alpha, distance=distance, weight=weight, method=method
        )
        vals = np.array([v for v in kappa.values() if np.isfinite(v)])
        history.append(
            {
                "iteration": it,
                "mean_curvature": float(vals.mean()) if vals.size else np.nan,
                "min_curvature": float(vals.min()) if vals.size else np.nan,
                "std_curvature": float(vals.std()) if vals.size else np.nan,
            }
        )

        for u, v, d in H.edges(data=True):
            k = kappa.get(_key(u, v), 0.0)
            if not np.isfinite(k):
                continue
            d[distance] = max(float(d.get(distance, 1.0)) * (1.0 - step * k), 1e-9)

        if normalize:
            total = sum(float(d.get(distance, 1.0)) for _, _, d in H.edges(data=True))
            if total > 0:
                scale = total0 / total
                for _, _, d in H.edges(data=True):
                    d[distance] *= scale

        log.info(
            "Ricci flow iter %d/%d: mean kappa %.4f",
            it + 1,
            iterations,
            history[-1]["mean_curvature"],
        )
        if callback is not None:
            callback(it, H, kappa)

    H.graph["flow_history"] = history
    return H


def ricci_surgery(
    H: nx.Graph, distance: str = "length", quantile: float = 0.95
) -> tuple[nx.Graph, list]:
    """Cut the longest post-flow edges; return the graph and the cut edges.

    After flow, length is a proxy for negative curvature accumulated over the
    whole evolution rather than at a single scale, which is why surgery tends
    to find coarser structure than thresholding raw curvature does.
    """
    lengths = np.array([float(d.get(distance, 1.0)) for _, _, d in H.edges(data=True)])
    if lengths.size == 0:
        return H.copy(), []
    threshold = float(np.quantile(lengths, quantile))
    cut = [
        (u, v)
        for u, v, d in H.edges(data=True)
        if float(d.get(distance, 1.0)) >= threshold
    ]
    K = H.copy()
    K.remove_edges_from(cut)
    log.info(
        "Surgery at q=%.2f (length >= %.4g): cut %d edges, %d components remain",
        quantile,
        threshold,
        len(cut),
        nx.number_connected_components(K),
    )
    return K, cut


def _key(u, v):
    return (u, v) if str(u) <= str(v) else (v, u)
