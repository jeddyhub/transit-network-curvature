"""Effective resistance is checked against closed forms, not against itself.

Every graph family here has a known answer from electrical network theory, so
these tests fail loudly if the grounding, the sign convention, or the weighting
is wrong — the three places this computation usually breaks.
"""

import networkx as nx
import numpy as np
import pytest

from rtd_curvature.resistance import (
    ResistanceSolver,
    effective_resistance,
    kirchhoff_index,
    jl_resistance_embedding,
)


def test_series_resistors():
    """Path graph: resistances add in series, so R(0, n) = n."""
    G = nx.path_graph(6)
    solver = ResistanceSolver(G)
    assert solver.resistance_pairs([(0, 5)])[0] == pytest.approx(5.0)
    assert solver.resistance_pairs([(0, 1)])[0] == pytest.approx(1.0)


def test_parallel_resistors():
    """Two unit edges in parallel give R = 1/2."""
    G = nx.MultiGraph()
    G = nx.Graph()
    G.add_edge(0, 1, weight=2.0)  # conductance 2 == two unit resistors parallel
    assert effective_resistance(G)[(0, 1)] == pytest.approx(0.5)


def test_cycle_resistance():
    """On C_n, R(i, j) = d(n - d)/n for path distance d."""
    n = 8
    G = nx.cycle_graph(n)
    solver = ResistanceSolver(G)
    for d in range(1, n // 2 + 1):
        expected = d * (n - d) / n
        assert solver.resistance_pairs([(0, d)])[0] == pytest.approx(expected)


def test_complete_graph_resistance():
    """On K_n every pair has R = 2/n."""
    for n in (3, 5, 9):
        G = nx.complete_graph(n)
        r = effective_resistance(G)
        assert all(v == pytest.approx(2 / n) for v in r.values())


def test_foster_theorem():
    """Foster: sum over edges of w_ij R_ij equals n - 1, on any connected graph.

    This is the single strongest correctness check available and holds for
    weighted graphs too, which is why it is run on a random weighted instance.
    """
    rng = np.random.default_rng(11)
    for G in (
        nx.petersen_graph(),
        nx.grid_2d_graph(5, 6),
        nx.barabasi_albert_graph(60, 3, seed=3),
    ):
        for u, v in G.edges():
            G[u][v]["weight"] = float(rng.uniform(0.2, 5.0))
        R = effective_resistance(G)
        total = sum(
            G[u][v]["weight"] * R[(u, v) if str(u) <= str(v) else (v, u)]
            for u, v in G.edges()
        )
        assert total == pytest.approx(G.number_of_nodes() - 1, rel=1e-8)


def test_kirchhoff_matches_spectrum():
    """R_tot = n * sum_{k>=2} 1/lambda_k."""
    G = nx.barabasi_albert_graph(40, 2, seed=7)
    n = G.number_of_nodes()
    eig = np.sort(np.linalg.eigvalsh(nx.laplacian_matrix(G).todense().astype(float)))
    spectral = n * np.sum(1.0 / eig[1:])
    assert kirchhoff_index(G) == pytest.approx(spectral, rel=1e-6)


def test_ground_choice_is_irrelevant():
    """Resistances must not depend on which node is grounded."""
    G = nx.barabasi_albert_graph(30, 2, seed=5)
    pairs = list(G.edges())[:20]
    r0 = ResistanceSolver(G, ground=0).resistance_pairs(pairs)
    r7 = ResistanceSolver(G, ground=7).resistance_pairs(pairs)
    np.testing.assert_allclose(r0, r7, rtol=1e-8)


def test_disconnected_graph_rejected():
    G = nx.Graph([(0, 1), (2, 3)])
    with pytest.raises(ValueError, match="disconnected"):
        ResistanceSolver(G)
    assert kirchhoff_index(G) == float("inf")


def test_jl_embedding_approximates_resistance():
    """The sketch should land within its stated relative error."""
    G = nx.barabasi_albert_graph(120, 3, seed=2)
    eps = 0.25
    Z, index = jl_resistance_embedding(G, epsilon=eps, seed=1)
    exact = effective_resistance(G)
    errs = []
    for (u, v), r in list(exact.items())[:150]:
        approx = float(np.sum((Z[:, index[u]] - Z[:, index[v]]) ** 2))
        errs.append(abs(approx - r) / r)
    assert np.median(errs) < eps


def test_spanning_tree_centrality_characterizes_bridges():
    """tau_e = w_e R_e equals 1 exactly on bridges and is < 1 elsewhere.

    This is the Matrix-Tree consequence the fragility analysis is built on, so
    it is checked on graphs that mix bridges with redundant structure.
    """
    from rtd_curvature.resistance import spanning_tree_centrality

    # Two cliques joined by a bridge, plus a pendant path.
    G = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))
    G.add_edge(0, 5)
    G.add_edges_from([(9, 10), (10, 11)])
    rng = np.random.default_rng(3)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.uniform(0.3, 4.0))

    tau = spanning_tree_centrality(G)
    bridges = {(u, v) if str(u) <= str(v) else (v, u) for u, v in nx.bridges(G)}
    assert bridges, "fixture should contain bridges"

    for key, t in tau.items():
        if key in bridges:
            assert t == pytest.approx(1.0, abs=1e-9)
        else:
            assert t < 1 - 1e-6
        assert 0 < t <= 1 + 1e-12


def test_spanning_tree_centrality_sums_to_tree_size():
    """Foster restated: expected tree size is n - 1."""
    from rtd_curvature.resistance import spanning_tree_centrality

    G = nx.barabasi_albert_graph(70, 3, seed=9)
    rng = np.random.default_rng(1)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.uniform(0.5, 3.0))
    assert sum(spanning_tree_centrality(G).values()) == pytest.approx(
        G.number_of_nodes() - 1, rel=1e-8
    )


def test_spanning_tree_centrality_matches_enumeration():
    """Check tau against brute-force spanning tree enumeration on a small graph."""
    from itertools import combinations
    from rtd_curvature.resistance import spanning_tree_centrality

    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)])
    rng = np.random.default_rng(0)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.uniform(0.5, 2.5))

    edges = list(G.edges())
    n = G.number_of_nodes()
    total, in_tree = 0.0, {e: 0.0 for e in edges}
    for subset in combinations(edges, n - 1):
        T = nx.Graph(list(subset))
        if T.number_of_nodes() == n and nx.is_connected(T):
            w = np.prod([G[u][v]["weight"] for u, v in subset])
            total += w
            for e in subset:
                in_tree[e] += w

    tau = spanning_tree_centrality(G)
    for (u, v), w_sum in in_tree.items():
        key = (u, v) if str(u) <= str(v) else (v, u)
        assert tau[key] == pytest.approx(w_sum / total, rel=1e-8)
