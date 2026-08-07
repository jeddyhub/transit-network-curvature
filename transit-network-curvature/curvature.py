"""Resistance curvature and Forman-Ricci curvature.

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

Forman-Ricci curvature is included as a fast baseline. It is purely local
(degrees and weights of the endpoints), so it costs nothing, and comparing it
against resistance curvature separates "fragility you could have seen from the
degree sequence" from "fragility that required the spectrum".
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


def forman_curvature(G: nx.Graph, weight: str = "weight",
                     node_weight: float = 1.0) -> dict:
    """Augmented Forman-Ricci curvature of each edge (Sreejith et al., 2016).

    F(e) = w_e * [ (w_u + w_v)/w_e
                   - sum_{e' ~ u, e' != e} w_u / sqrt(w_e w_e')
                   - sum_{e' ~ v, e' != e} w_v / sqrt(w_e w_e') ].

    With unit weights this reduces to 4 - deg(u) - deg(v). Cheap, local, and a
    useful null model for how much the spectral information is buying.
    """
    out = {}
    for u, v, data in G.edges(data=True):
        w_e = float(data.get(weight, 1.0))
        s = (node_weight + node_weight) / w_e
        for x in (u, v):
            for _, y, d2 in G.edges(x, data=True):
                if {x, y} == {u, v}:
                    continue
                w_e2 = float(d2.get(weight, 1.0))
                s -= node_weight / np.sqrt(w_e * w_e2)
        out[_key(u, v)] = w_e * s
    return out


def curvature_table(G: nx.Graph, weight: str = "weight"):
    """Assemble every edge-level curvature into one tidy DataFrame."""
    import pandas as pd

    R = _edge_resistances(G, weight)
    p = node_resistance_curvature(G, weight=weight, resistances=R)
    kappa = link_resistance_curvature(G, weight=weight, node_curvature=p, resistances=R)
    forman = forman_curvature(G, weight=weight)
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
                "forman_curvature": forman[key],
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
