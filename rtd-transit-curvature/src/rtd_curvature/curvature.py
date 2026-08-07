"""Resistance-based structural measures on the transit graph.

Resistance curvature follows Devriendt and Lambiotte, *Discrete curvature on
graphs from the effective resistance* (J. Phys. Complexity 3, 2022). Node
curvature is

    p_i = 1 - (1/2) * sum_{j ~ i} w_ij R_ij,

and link curvature is

    kappa_ij = 2 (p_i + p_j) / R_ij.

Two properties make this the right tool for a fragility question. First, by
Foster's theorem the node curvatures always sum to 1, so p is a signed measure
on the network and curvature values are directly comparable across graphs of
different size — which matters when the fragility loop keeps changing n.
Second, R_ij is small exactly when many alternative paths connect i and j, so
negative link curvature localizes the places where the network is a tree
pretending to be a network. That is the structural definition of fragile, and
it is computed from the network's own spectrum rather than from a traffic
assumption.

On what is deliberately absent: Forman-Ricci curvature. Forman's construction
is defined for weighted CW complexes, where the curvature of a cell draws on
the cells above and below it in dimension. A transit network is a 1-complex
with no canonical 2-cells -- there is no principled way to say which cycles of
the network are faces. Restricted to a 1-complex, augmented Forman curvature
collapses to 4 - deg(u) - deg(v) in the unweighted case: a relabelled degree
statistic wearing geometric vocabulary. Reporting it as a third "curvature"
would overstate how many independent geometric signals this network carries.

The honest version of what Forman was standing in for is a plain weighted-degree
baseline, kept below under its real name. On polytope graphs the situation is
different, because the face lattice supplies the 2-cells and Forman is doing
genuine work; that structure has no analogue here.

Weber's group answers the objection properly, by *supplying* 2-cells from the
graph's own short cycles; ``weber.py`` implements that (AFRC) faithfully, along
with Ollivier-Ricci curvature, which needs no cells above dimension one at all.
"""

from __future__ import annotations

import numpy as np
import networkx as nx

from rtd_curvature.resistance import ResistanceSolver, spanning_tree_centrality


def node_resistance_curvature(
    G: nx.Graph, weight: str = "weight", resistances: dict | None = None
) -> dict:
    """Node resistance curvature p_i. Sums to 1 on any connected graph."""
    R = resistances or _edge_resistances(G, weight)
    p = {n: 1.0 for n in G.nodes}
    for u, v, data in G.edges(data=True):
        w = float(data.get(weight, 1.0))
        r = R[_key(u, v)]
        p[u] -= 0.5 * w * r
        p[v] -= 0.5 * w * r
    return p


def link_resistance_curvature(
    G: nx.Graph,
    weight: str = "weight",
    node_curvature: dict | None = None,
    resistances: dict | None = None,
) -> dict:
    """Link resistance curvature kappa_ij = 2 (p_i + p_j) / R_ij.

    Bounded above by 2, attained on the complete graph. Long tree-like links
    push toward zero and below; strongly negative links are the candidates for
    single points of failure.
    """
    R = resistances or _edge_resistances(G, weight)
    p = node_curvature or node_resistance_curvature(G, weight=weight, resistances=R)
    out = {}
    for u, v in G.edges():
        r = R[_key(u, v)]
        out[_key(u, v)] = 2.0 * (p[u] + p[v]) / r if r > 0 else np.nan
    return out


def weighted_degree_baseline(G: nx.Graph, weight: str = "weight") -> dict:
    """Edge score from endpoint degrees alone -- the null model, named honestly.

    Any structural measure should be checked against "could you have seen this
    from the degree sequence?". This returns -(d_u + d_v) so that, like the
    other predictors, higher means predicted-more-fragile.
    """
    return {
        _key(u, v): -(G.degree(u, weight=weight) + G.degree(v, weight=weight))
        for u, v in G.edges()
    }


def curvature_table(G: nx.Graph, weight: str = "weight"):
    """Assemble every edge-level curvature into one tidy DataFrame."""
    import pandas as pd

    R = _edge_resistances(G, weight)
    p = node_resistance_curvature(G, weight=weight, resistances=R)
    kappa = link_resistance_curvature(G, weight=weight, node_curvature=p, resistances=R)
    tau = spanning_tree_centrality(G, weight=weight, resistances=R)

    rows = []
    for u, v, data in G.edges(data=True):
        key = _key(u, v)
        rows.append(
            {
                "u": u,
                "v": v,
                "u_name": G.nodes[u].get("name", u),
                "v_name": G.nodes[v].get("name", v),
                "weight": float(data.get(weight, 1.0)),
                "trips": data.get("trips"),
                "seconds": data.get("seconds"),
                "resistance": R[key],
                "spanning_tree_centrality": tau[key],
                "resistance_curvature": kappa[key],
                "p_u": p[u],
                "p_v": p[v],
                "n_routes": len(data.get("routes", ())),
                "routes": ",".join(sorted(data.get("routes", ()))),
            }
        )
    return pd.DataFrame(rows)


def node_curvature_table(G: nx.Graph, weight: str = "weight"):
    """Node-level curvature with geography attached, ready to map."""
    import pandas as pd

    p = node_resistance_curvature(G, weight=weight)
    rows = [
        {
            "node": n,
            "name": G.nodes[n].get("name", n),
            "lat": G.nodes[n].get("lat"),
            "lon": G.nodes[n].get("lon"),
            "degree": G.degree(n),
            "weighted_degree": G.degree(n, weight=weight),
            "p": p[n],
            "n_routes": len(G.nodes[n].get("routes", ())),
        }
        for n in G.nodes
    ]
    return pd.DataFrame(rows)


def _edge_resistances(G: nx.Graph, weight: str) -> dict:
    solver = ResistanceSolver(G, weight=weight)
    edges = list(G.edges())
    values = solver.resistance_pairs(edges)
    return {_key(u, v): float(r) for (u, v), r in zip(edges, values)}


def _key(u, v):
    return (u, v) if str(u) <= str(v) else (v, u)
