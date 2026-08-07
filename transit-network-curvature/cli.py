"""Command-line pipeline.

    rtd-curvature build      # fetch GTFS, build and cache the graph
    rtd-curvature curvature  # resistance + Forman curvature, maps, tables
    rtd-curvature flow       # Ollivier-Ricci flow and surgery
    rtd-curvature fragility  # ablation ground truth
    rtd-curvature evaluate   # predictors vs. ground truth
    rtd-curvature all        # everything, in order

Every stage writes to ``results/`` and reads what the previous stage wrote, so
stages can be rerun independently — which matters because the fragility sweep
is the slow one and you will want to iterate on the analysis without redoing it.
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

log = logging.getLogger("rtd_curvature")

GRAPH_PATH = Path("results/stop_graph.pkl")
RESULTS = Path("results")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_graph() -> nx.Graph:
    if not GRAPH_PATH.exists():
        sys.exit(f"No graph at {GRAPH_PATH}. Run `rtd-curvature build` first.")
    with GRAPH_PATH.open("rb") as fh:
        return pickle.load(fh)


def cmd_build(args) -> None:
    from rtd_curvature.gtfs import load_feed, RTD_GTFS_URL
    from rtd_curvature.graph import build_stop_graph, build_route_graph

    feed = load_feed(args.feed or RTD_GTFS_URL, force_download=args.force_download)
    log.info("Loaded %s", feed)
    log.info("Route types:\n%s", feed.route_type_summary().to_string())

    G = build_stop_graph(
        feed,
        cluster_radius_m=args.cluster_radius,
        route_types=tuple(args.route_types) if args.route_types else None,
        transfer_radius_m=args.transfer_radius,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    with GRAPH_PATH.open("wb") as fh:
        pickle.dump(G, fh)

    R = build_route_graph(feed, cluster_radius_m=args.cluster_radius)
    with (RESULTS / "route_graph.pkl").open("wb") as fh:
        pickle.dump(R, fh)

    print(
        f"Stop graph:  {G.number_of_nodes():>6} places, {G.number_of_edges():>6} links\n"
        f"Route graph: {R.number_of_nodes():>6} routes, {R.number_of_edges():>6} transfers\n"
        f"Saved to {GRAPH_PATH}"
    )


def cmd_curvature(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rtd_curvature.curvature import (
        curvature_table,
        node_curvature_table,
        link_resistance_curvature,
        node_resistance_curvature,
    )
    from rtd_curvature import plotting

    G = _load_graph()
    RESULTS.mkdir(parents=True, exist_ok=True)

    edges = curvature_table(G)
    nodes = node_curvature_table(G)
    edges.to_csv(RESULTS / "edge_curvature.csv", index=False)
    nodes.to_csv(RESULTS / "node_curvature.csv", index=False)

    kappa = link_resistance_curvature(G)
    p = node_resistance_curvature(G)
    print(f"Foster check: sum of node curvatures = {sum(p.values()):.6f} (should be 1)")

    plotting.plot_curvature_map(G, kappa)
    plt.tight_layout()
    plt.savefig(RESULTS / "map_link_curvature.png", dpi=190)
    plt.close()

    plotting.plot_node_curvature_map(G, p)
    plt.tight_layout()
    plt.savefig(RESULTS / "map_node_curvature.png", dpi=190)
    plt.close()

    plotting.plot_curvature_distribution(kappa, title="Link resistance curvature")
    plt.tight_layout()
    plt.savefig(RESULTS / "dist_resistance_curvature.png", dpi=170)
    plt.close()

    print("\nMost negatively curved links (fragility candidates):")
    cols = ["u_name", "v_name", "resistance_curvature", "resistance", "trips", "n_routes"]
    print(edges.nsmallest(15, "resistance_curvature")[cols].to_string(index=False))


def cmd_flow(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rtd_curvature.ollivier import ollivier_ricci_curvature, ricci_flow, ricci_surgery
    from rtd_curvature import plotting

    G = _load_graph()
    RESULTS.mkdir(parents=True, exist_ok=True)

    kappa0 = ollivier_ricci_curvature(G, alpha=args.alpha, method=args.ot_method)
    pd.DataFrame(
        [{"u": u, "v": v, "ollivier": k} for (u, v), k in kappa0.items()]
    ).to_csv(RESULTS / "ollivier_curvature.csv", index=False)

    H = ricci_flow(
        G,
        iterations=args.iterations,
        step=args.step,
        alpha=args.alpha,
        method=args.ot_method,
    )
    K, cut = ricci_surgery(H, quantile=args.surgery_quantile)

    pd.DataFrame(
        [
            {
                "u": u,
                "v": v,
                "u_name": G.nodes[u].get("name"),
                "v_name": G.nodes[v].get("name"),
                "post_flow_length": H[u][v]["length"],
                "routes": ",".join(sorted(G[u][v].get("routes", ()))),
            }
            for u, v in cut
        ]
    ).to_csv(RESULTS / "surgery_cut_edges.csv", index=False)

    with (RESULTS / "flow_graph.pkl").open("wb") as fh:
        pickle.dump(H, fh)

    plotting.plot_flow_history(H)
    plt.tight_layout()
    plt.savefig(RESULTS / "flow_history.png", dpi=170)
    plt.close()

    plotting.plot_curvature_map(G, kappa0, title="Ollivier-Ricci curvature, RTD network")
    plt.tight_layout()
    plt.savefig(RESULTS / "map_ollivier_curvature.png", dpi=190)
    plt.close()

    print(
        f"Flow complete. Surgery cut {len(cut)} edges, leaving "
        f"{nx.number_connected_components(K)} components."
    )


def cmd_fragility(args) -> None:
    from rtd_curvature.fragility import fragility_table

    G = _load_graph()
    RESULTS.mkdir(parents=True, exist_ok=True)

    df = fragility_table(
        G, mode=args.mode, n_pairs=args.n_pairs,
        compute_lambda2=not args.skip_lambda2, objective=args.objective,
    )
    out = RESULTS / f"fragility_{args.mode}.csv"
    df.to_csv(out, index=False)

    print(f"\nBaseline: {df.attrs.get('baseline')}")
    print(f"\nMost fragile {args.mode}s by ablation:")
    cols = [
        "label",
        "edges_removed",
        "disconnected_fraction",
        "efficiency_drop",
        "lambda2_drop",
        "fragility_score",
    ]
    print(df.head(20)[cols].to_string(index=False))
    print(f"\nSaved to {out}")


def cmd_evaluate(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rtd_curvature.evaluate import route_predictors, evaluate_predictors, cost_comparison
    from rtd_curvature import plotting

    G = _load_graph()
    truth_path = RESULTS / "fragility_route.csv"
    if not truth_path.exists():
        sys.exit("Run `rtd-curvature fragility --mode route` first.")
    truth = pd.read_csv(truth_path, dtype={"target": str})

    ollivier = None
    olli_path = RESULTS / "ollivier_curvature.csv"
    if olli_path.exists():
        o = pd.read_csv(olli_path)
        ollivier = {
            ((r.u, r.v) if str(r.u) <= str(r.v) else (r.v, r.u)): r.ollivier
            for r in o.itertuples()
        }

    preds = route_predictors(G, ollivier=ollivier)
    preds.to_csv(RESULTS / "route_predictors.csv", index=False)

    scores = evaluate_predictors(truth, preds, k=args.top_k)
    scores.to_csv(RESULTS / "evaluation.csv", index=False)
    print("\nPredictor performance against ablation ground truth:")
    print(scores.to_string(index=False))

    costs = cost_comparison(G, n_targets=len(truth))
    costs.to_csv(RESULTS / "cost_comparison.csv", index=False)
    print("\nCost:")
    print(costs.to_string(index=False))

    merged = truth.merge(preds, on="target")
    plotting.plot_predictor_vs_truth(merged, "pred_resistance_curvature_min")
    plt.tight_layout()
    plt.savefig(RESULTS / "scatter_curvature_vs_ablation.png", dpi=170)
    plt.close()

    plotting.plot_evaluation_bars(scores)
    plt.tight_layout()
    plt.savefig(RESULTS / "evaluation_bars.png", dpi=170)
    plt.close()


def cmd_all(args) -> None:
    cmd_build(args)
    cmd_curvature(args)
    cmd_flow(args)
    cmd_fragility(args)
    cmd_evaluate(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rtd-curvature", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="fetch GTFS and build the graph")
    b.add_argument("--feed", default=None, help="URL, .zip path, or unzipped GTFS directory")
    b.add_argument("--force-download", action="store_true")
    b.add_argument("--cluster-radius", type=float, default=60.0,
                   help="stop consolidation radius in metres")
    b.add_argument("--route-types", type=int, nargs="*", default=None,
                   help="GTFS route_type codes to keep (e.g. 0 1 2 for rail only)")
    b.add_argument("--transfer-radius", type=float, default=0.0,
                   help="add walking transfer edges within this radius (metres)")
    b.set_defaults(func=cmd_build)

    c = sub.add_parser("curvature", help="resistance and Forman curvature")
    c.set_defaults(func=cmd_curvature)

    f = sub.add_parser("flow", help="Ollivier-Ricci curvature, flow, and surgery")
    f.add_argument("--iterations", type=int, default=15)
    f.add_argument("--step", type=float, default=0.5)
    f.add_argument("--alpha", type=float, default=0.5, help="random-walk idleness")
    f.add_argument("--ot-method", choices=["exact", "sinkhorn"], default="sinkhorn")
    f.add_argument("--surgery-quantile", type=float, default=0.97)
    f.set_defaults(func=cmd_flow)

    a = sub.add_parser("fragility", help="ablation ground truth")
    a.add_argument("--mode", choices=["route", "stop", "edge"], default="route")
    a.add_argument("--n-pairs", type=int, default=2000)
    a.add_argument("--skip-lambda2", action="store_true",
                   help="skip algebraic connectivity (the slow part)")
    a.add_argument("--objective", choices=["fragmentation", "efficiency", "combined"],
                   default="fragmentation",
                   help="what 'most fragile' means; see fragility.py")
    a.set_defaults(func=cmd_fragility)

    e = sub.add_parser("evaluate", help="predictors vs. ground truth")
    e.add_argument("--top-k", type=int, default=10)
    e.set_defaults(func=cmd_evaluate)

    al = sub.add_parser("all", help="run the whole pipeline")
    al.add_argument("--feed", default=None)
    al.add_argument("--force-download", action="store_true")
    al.add_argument("--cluster-radius", type=float, default=60.0)
    al.add_argument("--route-types", type=int, nargs="*", default=None)
    al.add_argument("--transfer-radius", type=float, default=0.0)
    al.add_argument("--iterations", type=int, default=15)
    al.add_argument("--step", type=float, default=0.5)
    al.add_argument("--alpha", type=float, default=0.5)
    al.add_argument("--ot-method", choices=["exact", "sinkhorn"], default="sinkhorn")
    al.add_argument("--surgery-quantile", type=float, default=0.97)
    al.add_argument("--mode", choices=["route", "stop", "edge"], default="route")
    al.add_argument("--n-pairs", type=int, default=2000)
    al.add_argument("--skip-lambda2", action="store_true")
    al.add_argument("--objective", choices=["fragmentation", "efficiency", "combined"],
                    default="fragmentation")
    al.add_argument("--top-k", type=int, default=10)
    al.set_defaults(func=cmd_all)

    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    args.func(args)


if __name__ == "__main__":
    main()
