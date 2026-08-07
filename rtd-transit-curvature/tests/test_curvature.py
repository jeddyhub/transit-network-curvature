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
    weighted_degree_baseline,
    curvature_table,
)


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


def test_degree_baseline_is_only_degrees():
    """The null model must depend on nothing but endpoint degrees.

    This test exists to document why Forman-Ricci was dropped: on a graph with
    no 2-cells, augmented Forman equals 4 - deg(u) - deg(v), so it is this
    baseline up to an affine transform and carries no extra geometric content.
    """
    G = nx.barabasi_albert_graph(30, 2, seed=6)
    d = weighted_degree_baseline(G)
    for u, v in G.edges():
        key = (u, v) if str(u) <= str(v) else (v, u)
        assert d[key] == pytest.approx(-(G.degree(u) + G.degree(v)))
        forman_equivalent = 4 - G.degree(u) - G.degree(v)
        assert forman_equivalent == pytest.approx(d[key] + 4)


def test_curvature_table_shape():
    G = nx.petersen_graph()
    nx.set_node_attributes(G, {n: f"stop{n}" for n in G.nodes}, "name")
    df = curvature_table(G)
    assert len(df) == G.number_of_edges()
    assert {"resistance", "resistance_curvature", "spanning_tree_centrality"} <= set(df.columns)
    assert not any("forman" in c for c in df.columns)



