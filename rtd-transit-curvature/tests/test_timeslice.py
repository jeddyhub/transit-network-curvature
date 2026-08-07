"""Tests for the temporal and pair-weighting layer."""

import networkx as nx
import numpy as np
import pytest

from rtd_curvature.gtfs import load_feed
from rtd_curvature.graph import build_stop_graph
from rtd_curvature.timeslice import (
    build_time_slices,
    temporal_dependence_table,
    weighted_pair_sample,
    places_lost_after,
    DEFAULT_WINDOWS,
)


@pytest.fixture(scope="module")
def feed():
    return load_feed("data/synthetic")


def test_time_window_is_a_strict_subset(feed):
    """A windowed graph can never contain service the full-day graph lacks."""
    full = build_stop_graph(feed, largest_component=False)
    am = build_stop_graph(feed, time_window=(6 * 3600, 9 * 3600), largest_component=False)
    assert set(am.nodes) <= set(full.nodes)
    assert am.number_of_edges() <= full.number_of_edges()
    for u, v, d in am.edges(data=True):
        assert d["trips"] <= full[u][v]["trips"]


def test_windows_partition_trips(feed):
    """Disjoint windows must not double-count trips on a link."""
    a = build_stop_graph(feed, time_window=(6 * 3600, 9 * 3600), largest_component=False)
    b = build_stop_graph(feed, time_window=(9 * 3600, 12 * 3600), largest_component=False)
    full = build_stop_graph(feed, time_window=(6 * 3600, 12 * 3600), largest_component=False)
    for u, v, d in full.edges(data=True):
        share = (a[u][v]["trips"] if a.has_edge(u, v) else 0) + (
            b[u][v]["trips"] if b.has_edge(u, v) else 0
        )
        assert share == d["trips"]


def test_tau_rises_when_links_are_withdrawn():
    """Removing a link weakly raises tau on every surviving link.

    By Rayleigh monotonicity every R_ij weakly increases when an edge is
    deleted, and weights are untouched, so tau = w R weakly increases. This is
    the mechanism behind the temporal finding, stated as the theorem it is.
    """
    from rtd_curvature.resistance import spanning_tree_centrality

    G = nx.barabasi_albert_graph(40, 3, seed=5)
    nx.set_edge_attributes(G, 1.0, "weight")
    base = spanning_tree_centrality(G)

    for u, v in list(G.edges())[:15]:
        H = G.copy()
        H.remove_edge(u, v)
        if not nx.is_connected(H):
            continue
        after = spanning_tree_centrality(H)
        for key, t in after.items():
            assert t >= base[key] - 1e-9


def test_tau_is_invariant_to_uniform_frequency_change():
    """Scaling every frequency by the same factor leaves tau unchanged.

    R scales by 1/c when all conductances scale by c, so tau = w R is scale
    free. The consequence is worth stating plainly: tau does not measure how
    much service exists, only how much the network's connectivity depends on
    each link. A system-wide 20% service cut does not move tau at all; dropping
    a route does. Absolute service level needs a separate metric.
    """
    from rtd_curvature.resistance import spanning_tree_centrality

    G = nx.barabasi_albert_graph(30, 2, seed=7)
    nx.set_edge_attributes(G, 2.0, "weight")
    base = spanning_tree_centrality(G)
    H = G.copy()
    for u, v in H.edges():
        H[u][v]["weight"] *= 7.5
    scaled = spanning_tree_centrality(H)
    for key in base:
        assert scaled[key] == pytest.approx(base[key], rel=1e-9)


def test_temporal_table_covers_every_window(feed):
    slices = build_time_slices(feed)
    df = temporal_dependence_table(slices)
    assert set(df["window"]) == set(DEFAULT_WINDOWS)


def test_places_lost_is_a_set_difference(feed):
    slices = build_time_slices(feed)
    lost = places_lost_after(slices, window="night")
    night_nodes = {s for sl in slices if sl.name == "night" for s in sl.graph.nodes}
    assert set(lost["node"]).isdisjoint(night_nodes)


def test_pair_weighting_shifts_the_sample():
    """Weighting by a node attribute must actually change who gets sampled."""
    G = nx.path_graph(20)
    nx.set_edge_attributes(G, 1.0, "weight")
    for n in G.nodes:
        G.nodes[n]["pop"] = 100.0 if n < 5 else 1.0

    uniform = weighted_pair_sample(G, 2000, node_weight=None, seed=0)
    weighted = weighted_pair_sample(G, 2000, node_weight="pop", seed=0)

    frac_u = np.mean([n < 5 for p in uniform for n in p])
    frac_w = np.mean([n < 5 for p in weighted for n in p])
    assert frac_w > frac_u + 0.3


def test_zero_weights_fall_back_to_uniform():
    G = nx.path_graph(10)
    for n in G.nodes:
        G.nodes[n]["zero"] = 0.0
    pairs = weighted_pair_sample(G, 200, node_weight="zero", seed=1)
    assert len(pairs) > 150
