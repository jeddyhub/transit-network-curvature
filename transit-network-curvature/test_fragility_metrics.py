"""Tests for the damage metrics themselves.

These pin the two properties the fragility ranking depends on: that resistance
efficiency is monotone under edge removal (Rayleigh), and that the naive
surviving-pairs mean is *not*, which is why it does not drive the ranking.
"""

import networkx as nx
import numpy as np
import pytest

from rtd_curvature.resistance import resistance_efficiency, sample_node_pairs
from rtd_curvature.fragility import connectivity_metrics, _composite_score

import pandas as pd


def _lollipop():
    """Clique with a pendant path: a compact core plus a fragile limb."""
    G = nx.complete_graph(8)
    G.add_edges_from([(0, 8), (8, 9), (9, 10)])
    nx.set_edge_attributes(G, 1.0, "weight")
    return G


def test_efficiency_is_monotone_under_edge_removal():
    """Rayleigh: removing an edge cannot raise conductance anywhere."""
    rng = np.random.default_rng(0)
    G = nx.barabasi_albert_graph(50, 3, seed=4)
    nx.set_edge_attributes(G, 1.0, "weight")
    pairs = sample_node_pairs(G, 400, seed=1)
    base = resistance_efficiency(G, pairs)

    for u, v in list(G.edges())[:25]:
        H = G.copy()
        H.remove_edge(u, v)
        assert resistance_efficiency(H, pairs) <= base + 1e-9


def test_efficiency_counts_severed_pairs_as_zero():
    G = _lollipop()
    pairs = [(0, 10), (1, 2)]
    H = G.copy()
    H.remove_edge(9, 10)
    # Pair (0, 10) is severed and must contribute 0, not be dropped.
    assert resistance_efficiency(H, pairs) == pytest.approx(
        resistance_efficiency(H, [(1, 2)]) / 2
    )


def test_surviving_mean_resistance_is_not_monotone():
    """The trap this project documents: amputation 'improves' the survivor mean.

    Cutting the limb off the lollipop removes the badly-connected pairs from
    the average, so mean resistance over survivors falls. Any ranking built on
    it prefers the ablations that strand the most people.
    """
    G = _lollipop()
    pairs = sample_node_pairs(G, 600, seed=2)
    base = connectivity_metrics(G, set(G.nodes), pairs, compute_lambda2=False)

    H = G.copy()
    H.remove_edge(0, 8)  # amputate the limb entirely
    cut = connectivity_metrics(H, set(G.nodes), pairs, compute_lambda2=False)

    assert cut["mean_resistance_survivors"] < base["mean_resistance_survivors"]
    # while the metric we actually use moves the right way
    assert cut["efficiency"] < base["efficiency"]
    assert cut["disconnected_fraction"] > 0


def test_objectives_disagree_and_both_are_available():
    df = pd.DataFrame(
        {
            "efficiency_drop": [0.30, 0.02],
            "disconnected_fraction": [0.0, 0.10],
            "n_nodes_baseline": [100, 100],
        }
    )
    frag = _composite_score(df, "fragmentation")
    eff = _composite_score(df, "efficiency")
    assert frag.idxmax() == 1  # the one that strands people
    assert eff.idxmax() == 0   # the one that degrades the core
    with pytest.raises(ValueError):
        _composite_score(df, "nonsense")
