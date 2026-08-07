"""Whose network, and when? The interpretive layer of the analysis.

Two assumptions are buried in every number the rest of this codebase produces,
and both are social claims disguised as technical defaults.

**The network has no clock.** ``build_stop_graph`` aggregates a whole service
day into one graph. But a corridor with six routes at 8am and one route at
10pm is two different networks wearing one name. Redundancy is not a property
of a place; it is a property of a place *at a time*. A link with spanning-tree
centrality 0.4 at rush hour and 1.0 at 9pm is a bridge for everyone whose shift
ends at 9pm -- and those riders are disproportionately the people with least
choice about when they travel: hospital and hotel staff, cleaners, restaurant
workers, people holding more than one job. The day-aggregated graph makes their
network invisible by averaging it into everyone else's.

**Everyone's trip counts the same.** ``sample_node_pairs`` draws stop pairs
uniformly, which asserts that a trip between any two stops is as important as a
trip between any other. That is a view from nowhere. It over-weights sparse
suburban pairs that few people travel and under-weights dense pairs that many
do, and it is the reason efficiency and fragmentation disagreed so sharply in
the ablation study: peripheral limbs contribute little to an average that was
never weighted by who lives there.

Neither default is wrong. Both are choices, and this module exists so they can
be varied rather than inherited. The finding that matters is usually not the
value of a metric under one set of assumptions but *how much the ranking moves*
when you change whose trips count -- because that movement is where an
engineering question turns into a political one.

Practically, this connects to Title VI service-equity analysis, which US
transit agencies are already required to perform. The pair-weighting hook takes
any per-node weight, so census-derived measures (population, zero-car
households, jobs within reach) drop straight in.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Windows chosen to separate service regimes people actually live in, not to
# tile the clock evenly. The night window is the one that matters most and the
# one day-aggregated analyses erase.
DEFAULT_WINDOWS: dict[str, tuple[int, int]] = {
    "am_peak": (6 * 3600, 9 * 3600),
    "midday": (10 * 3600, 14 * 3600),
    "pm_peak": (16 * 3600, 19 * 3600),
    "evening": (19 * 3600, 22 * 3600),
    "night": (22 * 3600, 26 * 3600),  # GTFS times past 24:00 continue the day
}


@dataclass
class TimeSlice:
    """One service window and the graph it induces."""

    name: str
    start_s: int
    end_s: int
    graph: nx.Graph
    metrics: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.name} ({self.start_s // 3600:02d}:00-{self.end_s // 3600 % 24:02d}:00)"


def build_time_slices(
    feed,
    windows: dict[str, tuple[int, int]] | None = None,
    service_day=None,
    cluster_radius_m: float = 60.0,
    min_trips: int = 1,
) -> list[TimeSlice]:
    """Build one graph per service window from the same feed.

    Each graph keeps only trips departing inside the window, so edge
    conductance becomes *frequency during that window* rather than over the day.
    Nodes with no service in a window simply do not appear, which is itself a
    finding: the count of places that vanish after 22:00 is a plainer statement
    about the network than any curvature.
    """
    from rtd_curvature.graph import build_stop_graph

    windows = windows or DEFAULT_WINDOWS
    slices = []
    for name, (start, end) in windows.items():
        G = build_stop_graph(
            feed,
            service_day=service_day,
            cluster_radius_m=cluster_radius_m,
            min_trips=min_trips,
            time_window=(start, end),
            largest_component=False,
        )
        slices.append(TimeSlice(name=name, start_s=start, end_s=end, graph=G))
        log.info(
            "%s: %d places, %d links", name, G.number_of_nodes(), G.number_of_edges()
        )
    return slices


def temporal_dependence_table(slices: list[TimeSlice]) -> pd.DataFrame:
    """How reliance on single links shifts across the day.

    For each window: how much of the network exists at all, and how much of what
    exists is bridge-dependent. A network that is a mesh at 8am and a tree at
    10pm shows up here as a rising ``bridge_share`` on a falling node count.
    """
    from rtd_curvature.resistance import spanning_tree_centrality

    rows = []
    for sl in slices:
        G = sl.graph
        if G.number_of_nodes() < 2:
            rows.append({"window": sl.name, "label": sl.label, "n_places": G.number_of_nodes()})
            continue
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        giant = G.subgraph(comps[0]).copy()
        tau = spanning_tree_centrality(giant)
        vals = np.array(list(tau.values()))
        rows.append(
            {
                "window": sl.name,
                "label": sl.label,
                "n_places": G.number_of_nodes(),
                "n_links": G.number_of_edges(),
                "n_components": len(comps),
                "giant_places": giant.number_of_nodes(),
                "bridge_share": float((vals > 1 - 1e-9).mean()),
                "near_bridge_share": float((vals > 0.9).mean()),
                "mean_tau": float(vals.mean()),
            }
        )
    df = pd.DataFrame(rows)
    if "n_places" in df and df["n_places"].max() > 0:
        df["places_vs_peak"] = df["n_places"] / df["n_places"].max()
    return df


def places_lost_after(slices: list[TimeSlice], window: str = "night") -> pd.DataFrame:
    """Which specific places have no service in a given window.

    This is the least mathematical output in the repository and often the most
    legible one. "These 400 places have no service after 22:00" is a sentence a
    rider, a planner, and a council member can all act on, and it needs no
    spectral theory to defend.
    """
    by_name = {s.name: s for s in slices}
    if window not in by_name:
        raise ValueError(f"No window named {window!r}")
    target = set(by_name[window].graph.nodes)
    everywhere: dict = {}
    for sl in slices:
        for n, d in sl.graph.nodes(data=True):
            everywhere.setdefault(n, d)
    rows = [
        {"node": n, "name": d.get("name"), "lat": d.get("lat"), "lon": d.get("lon")}
        for n, d in everywhere.items()
        if n not in target
    ]
    return pd.DataFrame(rows)


def weighted_pair_sample(
    G: nx.Graph,
    n_samples: int = 2000,
    node_weight: str | dict | None = None,
    seed: int = 0,
) -> list:
    """Sample node pairs with probability proportional to a per-node weight.

    ``node_weight`` may be a node attribute name or an explicit mapping. Pass
    ``None`` for the uniform default -- and note that uniform is not neutral, it
    is the specific claim that every pair of places generates equal travel.

    Candidate weights, in rough order of how much work they do:

    * ``n_stops`` -- raw GTFS stops merged into the place. A crude proxy for
      how much infrastructure sits there; available with no extra data.
    * population or households from census block groups, spatially joined.
    * zero-vehicle households -- the population for whom the network is not one
      option among several. This is the weighting under which fragmentation and
      efficiency are most likely to converge, because it removes the assumption
      that a stranded rider can drive.
    * boardings, if the agency shares them.

    Re-running the ablation under two weightings and reporting the rank
    correlation between the results is a stronger finding than either ranking on
    its own.
    """
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes)
    if node_weight is None:
        w = np.ones(len(nodes))
    elif isinstance(node_weight, dict):
        w = np.array([float(node_weight.get(n, 0.0)) for n in nodes])
    else:
        w = np.array([float(G.nodes[n].get(node_weight, 0.0)) for n in nodes])

    if w.sum() <= 0:
        log.warning("Node weights sum to zero; falling back to uniform sampling.")
        w = np.ones(len(nodes))
    p = w / w.sum()

    i = rng.choice(len(nodes), size=n_samples, p=p)
    j = rng.choice(len(nodes), size=n_samples, p=p)
    return [(nodes[a], nodes[b]) for a, b in zip(i, j) if a != b]


def compare_weightings(
    G: nx.Graph,
    weightings: dict[str, str | dict | None],
    mode: str = "route",
    n_pairs: int = 1500,
    seed: int = 0,
) -> pd.DataFrame:
    """Re-rank fragility under several notions of whose trips count.

    Returns one row per target with its rank under each weighting, so the
    disagreement is visible per-route rather than only in aggregate. Routes that
    move many places between weightings are where the modelling assumption, not
    the network, is driving the answer -- and those are the ones to hand to a
    planner with the assumption stated out loud.
    """
    from rtd_curvature.fragility import fragility_table

    merged = None
    for name, nw in weightings.items():
        pairs = weighted_pair_sample(G, n_samples=n_pairs, node_weight=nw, seed=seed)
        df = fragility_table(G, mode=mode, n_pairs=n_pairs, pairs=pairs,
                             compute_lambda2=False)
        col = df[["target", "label", "fragility_score"]].copy()
        col[f"rank_{name}"] = col["fragility_score"].rank(ascending=False)
        col = col.drop(columns=["fragility_score"])
        merged = col if merged is None else merged.merge(col.drop(columns=["label"]), on="target")

    rank_cols = [c for c in merged.columns if c.startswith("rank_")]
    if len(rank_cols) > 1:
        merged["rank_spread"] = merged[rank_cols].max(axis=1) - merged[rank_cols].min(axis=1)
        merged = merged.sort_values("rank_spread", ascending=False)
    return merged.reset_index(drop=True)
