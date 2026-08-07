"""Tests for the Weber-group replication.

The important one is `test_af3_equals_forman_plus_three_triangles`: the general
AFRC formula with cycle bound 3 must reproduce the closed form the paper states,
which validates the alignment bookkeeping in the Gamma matrix.
"""

import networkx as nx
import numpy as np
import pytest

from rtd_curvature.weber import (
    forman_ricci,
    augmented_forman,
    triangles_per_edge,
    curvature_gap,
    cycle_census,
    null_models,
    _key,
)


def test_forman_is_exactly_the_degree_formula():
    G = nx.barabasi_albert_graph(40, 3, seed=1)
    f = forman_ricci(G)
    for u, v in G.edges():
        assert f[_key(u, v)] == 4 - G.degree(u) - G.degree(v)


def test_paper_worked_example():
    """Figure 1(b) / Appendix B of Fesser et al.: AF(e_12) = 0.

    Graph: edge (1,2) with deg(1)=4, deg(2)=5, contained in cycles 1234 and 125.
    """
    G = nx.Graph()
    G.add_edges_from([(1, 2), (2, 3), (3, 4), (1, 4), (1, 5), (2, 5),
                      (1, 6), (2, 7), (2, 8), (7, 8)])
    assert G.degree(1) == 4 and G.degree(2) == 5
    assert forman_ricci(G)[_key(1, 2)] == -5
    af = augmented_forman(G, max_cycle=4)
    assert af[_key(1, 2)] == 0


def test_af3_equals_forman_plus_three_triangles():
    """AF3(e) = F(e) + 3 * #{3-cycles containing e} (their equation (4))."""
    for G in (nx.barabasi_albert_graph(50, 3, seed=2),
              nx.watts_strogatz_graph(60, 4, 0.3, seed=3),
              nx.karate_club_graph()):
        f = forman_ricci(G)
        af3 = augmented_forman(G, max_cycle=3)
        tri = triangles_per_edge(G)
        for e in f:
            assert af3[e] == f[e] + 3 * tri[e]


def test_af3_equals_frc_on_triangle_free_graphs():
    """With no 3-cycles the augmentation adds nothing — the empirical crux."""
    G = nx.complete_bipartite_graph(6, 7)
    assert sum(nx.triangles(G).values()) == 0
    f, af3 = forman_ricci(G), augmented_forman(G, max_cycle=3)
    assert f == af3


def test_af4_differs_from_af3_when_squares_exist():
    G = nx.grid_2d_graph(5, 5)  # squares, no triangles
    af3 = augmented_forman(G, max_cycle=3)
    af4 = augmented_forman(G, max_cycle=4)
    assert af3 == forman_ricci(G)
    assert af4 != af3


def test_curvature_gap_separates_planted_communities():
    """Two dense blocks joined sparsely: AF3 should show a positive gap."""
    G = nx.stochastic_block_model([40, 40], [[0.7, 0.03], [0.03, 0.7]], seed=4)
    part = {n: (0 if n < 40 else 1) for n in G.nodes}
    gap = curvature_gap(augmented_forman(G, max_cycle=3), part)
    assert gap > 1.0


def test_curvature_gap_is_zero_ish_without_structure():
    G = nx.gnp_random_graph(80, 0.15, seed=5)
    part = {n: n % 2 for n in G.nodes}  # meaningless partition
    assert curvature_gap(augmented_forman(G, max_cycle=3), part) < 0.5


def test_cycle_census_counts_correctly():
    G = nx.cycle_graph(4)
    c = cycle_census(G, max_len=5)
    assert c["cycles_3"] == 0 and c["cycles_4"] == 1
    assert c["frac_edges_in_no_triangle"] == 1.0
    K = nx.complete_graph(4)
    assert cycle_census(K, max_len=3)["cycles_3"] == 4


def test_null_models_match_size():
    G = nx.barabasi_albert_graph(60, 2, seed=6)
    nulls = null_models(G)
    assert nulls["erdos_renyi"].number_of_nodes() == G.number_of_nodes()
    assert nulls["erdos_renyi"].number_of_edges() == G.number_of_edges()
