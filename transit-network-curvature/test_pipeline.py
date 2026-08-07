"""Graph construction and ablation, tested on a synthetic GTFS feed.

The fixture builds a miniature network with a deliberate structure: a dense
downtown loop, a spur hanging off it served by exactly one route, and a second
route that overlaps the loop. The spur is the fragile part by construction, so
the ablation machinery has a known right answer to reproduce.
"""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from rtd_curvature.gtfs import GTFSFeed, _gtfs_time_to_seconds
from rtd_curvature.graph import build_stop_graph, consolidate_stops
from rtd_curvature.fragility import ablate_route, connectivity_metrics, fragility_table


@pytest.fixture
def toy_feed() -> GTFSFeed:
    # Downtown loop A-B-C-D-A, spur D-E-F served only by route 2.
    coords = {
        "A": (39.750, -104.999),
        "B": (39.755, -104.999),
        "C": (39.755, -104.990),
        "D": (39.750, -104.990),
        "E": (39.745, -104.985),
        "F": (39.740, -104.980),
    }
    stops = pd.DataFrame(
        [
            {"stop_id": s, "stop_name": f"Stop {s}", "stop_lat": la, "stop_lon": lo,
             "parent_station": None}
            for s, (la, lo) in coords.items()
        ]
    )
    routes = pd.DataFrame(
        [
            {"route_id": "1", "route_short_name": "1", "route_type": 3},
            {"route_id": "2", "route_short_name": "2", "route_type": 3},
            {"route_id": "3", "route_short_name": "3", "route_type": 3},
        ]
    )
    trips, stop_times = [], []
    # Routes 1 and 3 both cover the downtown loop, so neither is load-bearing.
    # Route 2 exclusively owns the D-E-F spur, so it is the fragile one.
    patterns = {
        "1": ["A", "B", "C", "D", "A"],
        "2": ["A", "D", "E", "F"],
        "3": ["A", "B", "C", "D", "A"],
    }
    for route_id, seq in patterns.items():
        for t in range(6):
            trip_id = f"{route_id}_{t}"
            trips.append({"trip_id": trip_id, "route_id": route_id, "service_id": "WK"})
            for i, s in enumerate(seq):
                clock = f"{8 + t}:{i * 5:02d}:00"
                stop_times.append(
                    {"trip_id": trip_id, "stop_id": s, "stop_sequence": i,
                     "arrival_time": clock, "departure_time": clock}
                )
    st = pd.DataFrame(stop_times)
    st["arrival_seconds"] = st["arrival_time"].map(_gtfs_time_to_seconds)
    st["departure_seconds"] = st["departure_time"].map(_gtfs_time_to_seconds)

    calendar = pd.DataFrame(
        [{"service_id": "WK", "monday": 1, "tuesday": 1, "wednesday": 1, "thursday": 1,
          "friday": 1, "saturday": 0, "sunday": 0,
          "start_date": 20260601, "end_date": 20261231}]
    )
    return GTFSFeed(
        stops=stops, routes=routes, trips=pd.DataFrame(trips), stop_times=st,
        calendar=calendar, source="toy",
    )


def test_gtfs_time_past_midnight():
    assert _gtfs_time_to_seconds("25:30:00") == 25 * 3600 + 30 * 60
    assert np.isnan(_gtfs_time_to_seconds(None))


def test_active_services_respect_weekday(toy_feed):
    import datetime

    assert "WK" in toy_feed.active_service_ids(datetime.date(2026, 6, 10))  # Wednesday
    saturday = toy_feed.active_service_ids(datetime.date(2026, 6, 13), allow_fallback=False)
    assert saturday == set()
    # With the fallback on, an empty day still yields a usable (if mixed) set.
    assert toy_feed.active_service_ids(datetime.date(2026, 6, 13)) == {"WK"}


def test_consolidation_merges_colocated_stops():
    stops = pd.DataFrame(
        [
            {"stop_id": "n", "stop_name": "Main & 1st", "stop_lat": 39.75,
             "stop_lon": -105.0, "parent_station": None},
            {"stop_id": "s", "stop_name": "Main & 1st", "stop_lat": 39.75002,
             "stop_lon": -105.0, "parent_station": None},
            {"stop_id": "far", "stop_name": "Elsewhere", "stop_lat": 39.80,
             "stop_lon": -105.0, "parent_station": None},
        ]
    )
    out = consolidate_stops(stops, cluster_radius_m=60)
    assert out.loc[out.stop_id == "n", "node_id"].iat[0] == out.loc[out.stop_id == "s", "node_id"].iat[0]
    assert out["node_id"].nunique() == 2


def test_graph_structure(toy_feed):
    import datetime

    G = build_stop_graph(toy_feed, service_day=datetime.date(2026, 6, 10))
    assert G.number_of_nodes() == 6
    names = {G.nodes[n]["name"] for n in G.nodes}
    assert names == {f"Stop {s}" for s in "ABCDEF"}
    # A-D is on the loop and the spur route, so all three routes serve it.
    ad = [d for u, v, d in G.edges(data=True)
          if {G.nodes[u]["name"], G.nodes[v]["name"]} == {"Stop A", "Stop D"}][0]
    assert ad["routes"] == frozenset({"1", "2", "3"})
    # E-F is spur-only.
    ef = [d for u, v, d in G.edges(data=True)
          if {G.nodes[u]["name"], G.nodes[v]["name"]} == {"Stop E", "Stop F"}][0]
    assert ef["routes"] == frozenset({"2"})
    # Conductance tracks frequency: the thrice-served link outweighs the spur.
    assert ad["weight"] > ef["weight"]
    assert all(d["weight"] > 0 for _, _, d in G.edges(data=True))


def test_ablation_removes_only_exclusive_edges(toy_feed):
    import datetime

    G = build_stop_graph(toy_feed, service_day=datetime.date(2026, 6, 10))
    H = ablate_route(G, "2")
    surviving = {frozenset((G.nodes[u]["name"], G.nodes[v]["name"])) for u, v in H.edges()}
    assert frozenset({"Stop A", "Stop D"}) in surviving   # shared, survives
    assert frozenset({"Stop E", "Stop F"}) not in surviving  # exclusive, cut


def test_fragile_route_ranks_first(toy_feed):
    """Route 2 owns the spur; removing it strands stops. Routes 1 and 3 are
    mutually redundant on the loop, so neither disconnects anything."""
    import datetime

    G = build_stop_graph(toy_feed, service_day=datetime.date(2026, 6, 10))
    df = fragility_table(G, mode="route", n_pairs=200, compute_lambda2=False).set_index("target")
    assert df["disconnected_fraction"].idxmax() == "2"
    assert df.loc["2", "disconnected_fraction"] == pytest.approx(2 / 6)
    assert df.loc["1", "disconnected_fraction"] == 0.0
    assert df.loc["3", "disconnected_fraction"] == 0.0


def test_connectivity_metrics_on_disconnection():
    G = nx.path_graph(6)
    nx.set_edge_attributes(G, 1.0, "weight")
    H = G.copy()
    H.remove_edge(2, 3)
    m = connectivity_metrics(H, set(G.nodes), pairs=[(0, 1), (4, 5)], compute_lambda2=False)
    assert m["n_components"] == 2
    assert m["disconnected_fraction"] == pytest.approx(0.5)
