"""Curvature tests, anchored to cases you can do by hand.

The normalization sum_i p_i = 1 is the load-bearing identity: it follows from
Foster's theorem and it is what makes curvature comparable across the changing
graph sizes an ablation sweep produces.
"""

import networkx as nx
import numpy as np
import pytest

from rtd_curvature.curvature import (
    node_resistance_curvature,
    link_resistance_curvature,
    forman_curvature,
    curvature_table,
)
from rtd_curvature.ollivier import ollivier_ricci_curvature, ricci_flow, ricci_surgery


def test_node_curvature_sums_to_one():
    """Direct consequence of Foster's theorem; must hold on every graph."""
    rng = np.random.default_rng(4)
    for G in (
        nx.path_graph(9),
        nx.cycle_graph(11),
        nx.complete_graph(7),
        nx.petersen_graph(),
        nx.barabasi_albert_graph(80, 3, seed=1),
    ):
        for u, v in G.edges():
            G[u][v]["weight"] = float(rng.uniform(0.5, 4.0))
        p = node_resistance_curvature(G)
        assert sum(p.values()) == pytest.approx(1.0, abs=1e-8)


def test_tree_node_curvature_closed_form():
    """On an unweighted tree every edge has R = 1, so p_i = 1 - deg(i)/2."""
    T = nx.balanced_tree(2, 3)
    p = node_resistance_curvature(T)
    for n in T.nodes:
        assert p[n] == pytest.approx(1 - T.degree(n) / 2)


def test_complete_graph_node_curvature_uniform():
    """K_n: p_i = 1/n by symmetry."""
    for n in (4, 6, 10):
        p = node_resistance_curvature(nx.complete_graph(n))
        assert all(v == pytest.approx(1 / n) for v in p.values())


def test_complete_graph_link_curvature_is_two():
    """kappa = 2 on K_n, the upper bound for link resistance curvature."""
    for n in (4, 7):
        k = link_resistance_curvature(nx.complete_graph(n))
        assert all(v == pytest.approx(2.0) for v in k.values())


def test_path_interior_edges_are_flat():
    """Interior path edges join two degree-2 nodes with p = 0, so kappa = 0."""
    k = link_resistance_curvature(nx.path_graph(9))
    assert k[(3, 4)] == pytest.approx(0.0, abs=1e-9)
    assert k[(0, 1)] == pytest.approx(1.0)


def test_dense_regions_are_more_curved_than_bridges():
    """Two cliques joined by a bridge: the bridge must be the least curved."""
    G = nx.disjoint_union(nx.complete_graph(6), nx.complete_graph(6))
    G.add_edge(0, 6)
    k = link_resistance_curvature(G)
    bridge = k[(0, 6)] if (0, 6) in k else k[(6, 0)]
    others = [v for key, v in k.items() if set(key) != {0, 6}]
    assert bridge < min(others)


def test_forman_unweighted_closed_form():
    """Augmented Forman with unit weights reduces to 4 - deg(u) - deg(v)."""
    G = nx.barabasi_albert_graph(30, 2, seed=6)
    f = forman_curvature(G)
    for u, v in G.edges():
        key = (u, v) if str(u) <= str(v) else (v, u)
        assert f[key] == pytest.approx(4 - G.degree(u) - G.degree(v))


def test_curvature_table_shape():
    G = nx.petersen_graph()
    nx.set_node_attributes(G, {n: f"stop{n}" for n in G.nodes}, "name")
    df = curvature_table(G)
    assert len(df) == G.number_of_edges()
    assert {"resistance", "resistance_curvature", "forman_curvature"} <= set(df.columns)


pytest.importorskip("ot", reason="Ollivier-Ricci needs POT")


def test_ollivier_bounds():
    """Ollivier curvature lies in [-2, 1] for a lazy walk."""
    G = nx.barabasi_albert_graph(40, 2, seed=8)
    nx.set_edge_attributes(G, 1.0, "length")
    nx.set_edge_attributes(G, 1.0, "weight")
    k = ollivier_ricci_curvature(G, method="exact")
    vals = np.array(list(k.values()))
    assert np.all(vals <= 1.0 + 1e-9)
    assert np.all(vals >= -2.0 - 1e-9)


def test_ollivier_complete_graph_positive():
    """Complete graphs are positively curved: neighbourhoods coincide."""
    G = nx.complete_graph(8)
    nx.set_edge_attributes(G, 1.0, "length")
    nx.set_edge_attributes(G, 1.0, "weight")
    k = ollivier_ricci_curvature(G, method="exact")
    assert min(k.values()) > 0


def test_ricci_flow_separates_communities():
    """Flow plus surgery should split two weakly joined cliques."""
    G = nx.disjoint_union(nx.complete_graph(8), nx.complete_graph(8))
    G.add_edge(0, 8)
    nx.set_edge_attributes(G, 1.0, "length")
    nx.set_edge_attributes(G, 1.0, "weight")
    H = ricci_flow(G, iterations=8, step=0.4, method="exact")
    assert H[0][8]["length"] > np.median([d["length"] for _, _, d in H.edges(data=True)])
    K, cut = ricci_surgery(H, quantile=0.9)
    assert nx.number_connected_components(K) >= 2
