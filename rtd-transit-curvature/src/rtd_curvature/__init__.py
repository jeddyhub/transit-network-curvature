"""Discrete curvature analysis of the Denver RTD transit network."""

__version__ = "0.1.0"

from rtd_curvature.gtfs import GTFSFeed, load_feed
from rtd_curvature.graph import build_stop_graph, build_route_graph
from rtd_curvature.resistance import (
    effective_resistance,
    kirchhoff_index,
    mean_pairwise_resistance,
    spanning_tree_centrality,
)
from rtd_curvature.curvature import (
    node_resistance_curvature,
    link_resistance_curvature,
    weighted_degree_baseline,
)
from rtd_curvature.fragility import ablate_route, ablate_stop, fragility_table
from rtd_curvature.evaluate import evaluate_predictors
from rtd_curvature.weber import (
    forman_ricci,
    augmented_forman,
    ollivier_uniform,
    curvature_gap,
    cycle_census,
)
from rtd_curvature.timeslice import (
    build_time_slices,
    temporal_dependence_table,
    places_lost_after,
    weighted_pair_sample,
    compare_weightings,
)

__all__ = [
    "GTFSFeed",
    "load_feed",
    "build_stop_graph",
    "build_route_graph",
    "effective_resistance",
    "kirchhoff_index",
    "mean_pairwise_resistance",
    "spanning_tree_centrality",
    "node_resistance_curvature",
    "link_resistance_curvature",
    "weighted_degree_baseline",
    "ablate_route",
    "ablate_stop",
    "fragility_table",
    "evaluate_predictors",
    "forman_ricci",
    "augmented_forman",
    "ollivier_uniform",
    "curvature_gap",
    "cycle_census",
    "build_time_slices",
    "temporal_dependence_table",
    "places_lost_after",
    "weighted_pair_sample",
    "compare_weightings",
]
