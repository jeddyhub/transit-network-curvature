"""Turn a GTFS feed into a weighted graph.

The modelling choices here matter more than any of the curvature code
downstream, so they are stated explicitly rather than buried.

**Nodes.** Raw GTFS stops are not places. A single intersection typically
appears as two or four ``stop_id`` values (one per direction), and a rail
station appears once per platform. Left alone, this produces thousands of
degree-2 near-duplicates that dominate any curvature statistic. We consolidate
in two passes: first by ``parent_station``, then by spatially clustering the
remainder (DBSCAN on the haversine metric, default 60 m). The resulting nodes
are *places you can board at*, which is the unit a planner reasons about.

**Edges.** An edge joins two consolidated stops served consecutively by at
least one trip on the modelled service day. We deliberately do not add walking
transfer edges by default; they are available via ``transfer_radius`` because
whether a network's redundancy "counts" walkable transfers is exactly the kind
of assumption a fragility study should be able to toggle.

**Weights.** Each edge carries a conductance ``w`` proportional to daily trip
count, so effective resistance between two places reads as *how hard is it to
get from here to there, given both redundancy and frequency*. A link served
once an hour is a high-resistance link even if it is topologically a bridge to
nowhere else. Travel time is retained separately as ``seconds`` for shortest-
path work, since the two play different roles: conductance drives the spectral
quantities, travel time drives the metric ones.
"""

from __future__ import annotations

import logging
from datetime import date

import networkx as nx
import numpy as np
import pandas as pd

from rtd_curvature.gtfs import GTFSFeed, ROUTE_TYPE_NAMES

log = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_371_000.0


def consolidate_stops(
    stops: pd.DataFrame,
    cluster_radius_m: float = 60.0,
    use_parent_station: bool = True,
) -> pd.DataFrame:
    """Map each ``stop_id`` to a consolidated ``node_id`` representing a place.

    Returns the stops table with ``node_id``, ``node_lat``, ``node_lon``, and
    ``node_name`` columns added.
    """
    from sklearn.cluster import DBSCAN

    stops = stops.copy()
    stops = stops[stops["stop_lat"].notna() & stops["stop_lon"].notna()]

    # Pass 1: parent_station groups platforms of the same station.
    if use_parent_station and "parent_station" in stops.columns:
        parent = stops["parent_station"].fillna("")
        seed = np.where(parent != "", "P:" + parent.astype(str), stops["stop_id"].astype(str))
    else:
        seed = stops["stop_id"].astype(str).to_numpy()
    stops["_seed"] = seed

    # Pass 2: spatially cluster the seeds. DBSCAN with haversine wants radians.
    seed_pts = (
        stops.groupby("_seed")[["stop_lat", "stop_lon"]].mean().reset_index()
    )
    coords = np.radians(seed_pts[["stop_lat", "stop_lon"]].to_numpy())
    eps = cluster_radius_m / EARTH_RADIUS_M
    labels = DBSCAN(eps=eps, min_samples=1, metric="haversine").fit_predict(coords)
    seed_pts["_cluster"] = labels

    stops = stops.merge(seed_pts[["_seed", "_cluster"]], on="_seed", how="left")

    centroids = stops.groupby("_cluster").agg(
        node_lat=("stop_lat", "mean"),
        node_lon=("stop_lon", "mean"),
        node_name=("stop_name", lambda s: s.mode().iat[0] if len(s.mode()) else s.iat[0]),
    )
    centroids["node_id"] = ["N" + str(c) for c in centroids.index]
    stops = stops.merge(centroids, left_on="_cluster", right_index=True, how="left")

    log.info(
        "Consolidated %d GTFS stops into %d places (radius %.0f m)",
        len(stops),
        stops["node_id"].nunique(),
        cluster_radius_m,
    )
    return stops.drop(columns=["_seed", "_cluster"])


def build_stop_graph(
    feed: GTFSFeed,
    service_day: date | None = None,
    cluster_radius_m: float = 60.0,
    route_types: tuple[int, ...] | None = None,
    min_trips: int = 1,
    largest_component: bool = True,
    transfer_radius_m: float = 0.0,
    time_window: tuple[int, int] | None = None,
) -> nx.Graph:
    """Build the consolidated, frequency-weighted stop graph.

    Edge attributes
    ---------------
    weight : float
        Conductance. Equal to ``trips`` (daily vehicle count on the link).
    trips : int
        Number of trips traversing this link on the service day.
    seconds : float
        Median scheduled travel time across those trips.
    length : float
        ``1 / weight``. The metric dual of conductance, used for Ollivier-Ricci.
    routes : frozenset[str]
        Route IDs serving the link. Ablation removes an edge only when *every*
        serving route is removed, which is what makes the ground truth honest.

    Node attributes: ``lat``, ``lon``, ``name``, ``n_stops`` (raw stops merged),
    ``routes``, and ``modes``.
    """
    stops = consolidate_stops(feed.stops, cluster_radius_m=cluster_radius_m)
    stop_to_node = dict(zip(stops["stop_id"].astype(str), stops["node_id"]))

    trips = feed.weekday_trips(service_day)
    routes = feed.routes.set_index("route_id")
    if route_types is not None:
        keep = routes.index[routes["route_type"].isin(route_types)]
        trips = trips[trips["route_id"].isin(keep)]
    log.info("Service day has %d trips across %d routes", len(trips), trips["route_id"].nunique())

    st = feed.stop_times[feed.stop_times["trip_id"].isin(set(trips["trip_id"]))].copy()
    st = st.sort_values(["trip_id", "stop_sequence"])
    st["node_id"] = st["stop_id"].astype(str).map(stop_to_node)
    st = st[st["node_id"].notna()]

    # Consecutive pairs within each trip.
    st["next_node"] = st.groupby("trip_id")["node_id"].shift(-1)
    st["next_time"] = st.groupby("trip_id")["arrival_seconds"].shift(-1)
    seg = st[st["next_node"].notna() & (st["next_node"] != st["node_id"])].copy()
    seg["travel_s"] = seg["next_time"] - seg["departure_seconds"]
    seg = seg.merge(
        trips[["trip_id", "route_id"]], on="trip_id", how="left", validate="many_to_one"
    )

    # Window filtering happens on *segments*, not stop_times. Filtering rows
    # first would drop the segment straddling a boundary from both windows --
    # a trip departing 08:58 and arriving 09:01 would vanish entirely. Keyed on
    # the segment's own departure time, disjoint windows partition segments
    # exactly, which the test suite asserts.
    if time_window is not None:
        lo, hi = time_window
        before = len(seg)
        seg = seg[(seg["departure_seconds"] >= lo) & (seg["departure_seconds"] < hi)]
        log.info("Window %02d:00-%02d:00 keeps %d of %d segments",
                 lo // 3600, hi // 3600, len(seg), before)

    # Undirected: canonicalize each pair.
    a = seg["node_id"].to_numpy()
    b = seg["next_node"].to_numpy()
    seg["u"] = np.where(a < b, a, b)
    seg["v"] = np.where(a < b, b, a)

    agg = seg.groupby(["u", "v"]).agg(
        trips=("trip_id", "nunique"),
        seconds=("travel_s", "median"),
        routes=("route_id", lambda s: frozenset(s.dropna().astype(str))),
    ).reset_index()
    agg = agg[agg["trips"] >= min_trips]

    G = nx.Graph()
    node_attrs = (
        stops.drop_duplicates("node_id")
        .set_index("node_id")[["node_lat", "node_lon", "node_name"]]
        .to_dict("index")
    )
    counts = stops.groupby("node_id").size().to_dict()
    for node_id, attrs in node_attrs.items():
        G.add_node(
            node_id,
            lat=float(attrs["node_lat"]),
            lon=float(attrs["node_lon"]),
            name=str(attrs["node_name"]),
            n_stops=int(counts.get(node_id, 1)),
        )

    for row in agg.itertuples(index=False):
        w = float(row.trips)
        secs = float(row.seconds) if np.isfinite(row.seconds) and row.seconds > 0 else 60.0
        G.add_edge(
            row.u,
            row.v,
            weight=w,
            trips=int(row.trips),
            seconds=secs,
            length=1.0 / w,
            routes=row.routes,
        )

    G.remove_nodes_from(list(nx.isolates(G)))

    if transfer_radius_m > 0:
        _add_walk_transfers(G, transfer_radius_m)

    # Annotate nodes with the routes and modes serving them.
    type_by_route = feed.routes.set_index("route_id")["route_type"].to_dict()
    for n in G.nodes:
        rts: set[str] = set()
        for _, _, data in G.edges(n, data=True):
            rts |= set(data.get("routes", ()))
        G.nodes[n]["routes"] = frozenset(rts)
        G.nodes[n]["modes"] = frozenset(
            ROUTE_TYPE_NAMES.get(type_by_route.get(r), "other") for r in rts
        )

    if largest_component and G.number_of_nodes():
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        if len(comps) > 1:
            log.info(
                "Graph has %d components; keeping the largest (%d of %d nodes)",
                len(comps),
                len(comps[0]),
                G.number_of_nodes(),
            )
            G = G.subgraph(comps[0]).copy()

    G.graph["service_day"] = str(service_day) if service_day else "auto"
    G.graph["cluster_radius_m"] = cluster_radius_m
    G.graph["time_window"] = time_window
    log.info("Stop graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
    return G


def _add_walk_transfers(G: nx.Graph, radius_m: float, walk_speed_mps: float = 1.3) -> None:
    """Join distinct places within ``radius_m`` by a low-conductance walk edge.

    Conductance for a walk edge is set to 1.0 (one "trip" per day) so that
    walking is possible but expensive relative to a real service link. This is
    a modelling knob, not a fact about the world; sensitivity to it should be
    reported.
    """
    from sklearn.neighbors import BallTree

    nodes = list(G.nodes)
    coords = np.radians([[G.nodes[n]["lat"], G.nodes[n]["lon"]] for n in nodes])
    tree = BallTree(coords, metric="haversine")
    pairs = tree.query_radius(coords, r=radius_m / EARTH_RADIUS_M)
    added = 0
    for i, js in enumerate(pairs):
        for j in js:
            if j <= i or G.has_edge(nodes[i], nodes[j]):
                continue
            d = _haversine_m(coords[i], coords[j])
            G.add_edge(
                nodes[i],
                nodes[j],
                weight=1.0,
                trips=0,
                seconds=d / walk_speed_mps,
                length=1.0,
                routes=frozenset({"WALK"}),
                walk=True,
            )
            added += 1
    log.info("Added %d walking transfer edges within %.0f m", added, radius_m)


def _haversine_m(p: np.ndarray, q: np.ndarray) -> float:
    dlat, dlon = q[0] - p[0], q[1] - p[1]
    h = np.sin(dlat / 2) ** 2 + np.cos(p[0]) * np.cos(q[0]) * np.sin(dlon / 2) ** 2
    return float(2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(h)))


def build_route_graph(feed: GTFSFeed, service_day: date | None = None,
                      cluster_radius_m: float = 60.0) -> nx.Graph:
    """The transfer network: nodes are routes, edges are shared places.

    Complementary to the stop graph. Fragility here answers "which routes are
    load-bearing for the *transfer* structure", a different question from
    "which links carry the connectivity", and the two disagree in informative
    ways — a route can be spectrally central while topologically redundant.
    """
    stops = consolidate_stops(feed.stops, cluster_radius_m=cluster_radius_m)
    stop_to_node = dict(zip(stops["stop_id"].astype(str), stops["node_id"]))

    trips = feed.weekday_trips(service_day)
    st = feed.stop_times[feed.stop_times["trip_id"].isin(set(trips["trip_id"]))].copy()
    st["node_id"] = st["stop_id"].astype(str).map(stop_to_node)
    st = st.merge(trips[["trip_id", "route_id"]], on="trip_id", how="left")
    st = st[st["node_id"].notna() & st["route_id"].notna()]

    pairs = st[["route_id", "node_id"]].drop_duplicates()
    by_node = pairs.groupby("node_id")["route_id"].apply(list)

    G = nx.Graph()
    names = feed.routes.set_index("route_id")["route_short_name"].astype(str).to_dict()
    for r in pairs["route_id"].unique():
        G.add_node(str(r), name=names.get(r, str(r)))

    from itertools import combinations
    from collections import Counter

    shared: Counter = Counter()
    for rs in by_node:
        for x, y in combinations(sorted(set(map(str, rs))), 2):
            shared[(x, y)] += 1
    for (x, y), count in shared.items():
        G.add_edge(x, y, weight=float(count), shared_stops=count, length=1.0 / count)

    G.remove_nodes_from(list(nx.isolates(G)))
    log.info("Route graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
    return G
