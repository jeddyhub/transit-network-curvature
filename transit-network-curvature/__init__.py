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
    forman_curvature,
)
from rtd_curvature.ollivier import ollivier_ricci_curvature, ricci_flow
from rtd_curvature.fragility import ablate_route, ablate_stop, fragility_table
from rtd_curvature.evaluate import evaluate_predictors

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
    "forman_curvature",
    "ollivier_ricci_curvature",
    "ricci_flow",
    "ablate_route",
    "ablate_stop",
    "fragility_table",
    "evaluate_predictors",
]
