"""Weber-group curvature measures, implemented to their conventions.

This module replicates the experimental apparatus of Fesser, Serrano de Haro
Ivanez, Devriendt, Weber and Lambiotte, *Augmentations of Forman's Ricci
curvature and their applications in community detection* (J. Phys. Complexity
5, 035010, 2024), together with the earlier Weber, Saucan and Jost line of work
on characterising networks by curvature distributions.

**Why this module reinstates Forman.** An earlier version of this repository
dropped Forman-Ricci curvature on the grounds that a transit network is a
1-complex with no canonical 2-cells, so Forman's construction has nothing to
act on and collapses to a degree statistic. That objection is correct about
*plain* FRC, and this module keeps that result visible: ``forman_ricci`` is
exactly 4 - deg(u) - deg(v).

Weber's group answers the objection rather than dodging it. The augmented
Forman curvature *supplies* the missing 2-cells from the graph's own cycle
structure — fill in the faces bounded by cycles of length <= n and the result
is a genuine CW complex, so Forman's definition applies as intended. The choice
is not arbitrary: the cycles are determined by the graph, and restricting to
short cycles is justified by curvature being a local property (ORC and
Bakry-Emery likewise depend only on cycles of length <= 5).

So the objection becomes an empirical question rather than a principled veto:
*does this particular network have enough short cycles for the augmentation to
carry information?* On a network with no triangles, AF3 = FRC identically and
nothing has been gained. ``cycle_census`` answers that question directly for
any graph, and the transit result is reported in docs/WEBER_REPLICATION.md.

Conventions follow the paper, not the rest of this repository: graphs are
treated as **unweighted and undirected**, ORC uses the *uniform* measure over
neighbours (not the lazy random walk in ``ollivier.py``), and the metric is the
unweighted shortest-path distance. This matters for comparability and is why
these functions are kept separate rather than folded into the weighted pipeline.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Cycle census
# --------------------------------------------------------------------------

def cycle_census(G: nx.Graph, max_len: int = 5) -> dict:
    """Count cycles of each length up to ``max_len``, and per-edge triangles.

    Reported because it decides whether augmenting Forman's curvature can do
    anything at all: with no 3-cycles, AF3 is identically FRC.
    """
    counts = {n: 0 for n in range(3, max_len + 1)}
    for cyc in _short_cycles(G, max_len):
        counts[len(cyc)] += 1
    tri_per_edge = triangles_per_edge(G)
    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "mean_degree": 2 * G.number_of_edges() / max(G.number_of_nodes(), 1),
        **{f"cycles_{n}": counts[n] for n in counts},
        "edges_in_no_triangle": sum(1 for v in tri_per_edge.values() if v == 0),
        "frac_edges_in_no_triangle": float(
            np.mean([v == 0 for v in tri_per_edge.values()])
        ) if tri_per_edge else float("nan"),
        "global_clustering": nx.transitivity(G),
    }


def _short_cycles(G: nx.Graph, max_len: int) -> list:
    """All simple cycles of length 3..max_len, each as a canonical node tuple.

    Uses ``nx.simple_cycles`` with a length bound, which is efficient on the
    sparse graphs this module targets.
    """
    out = []
    for cyc in nx.simple_cycles(G, length_bound=max_len):
        if len(cyc) >= 3:
            out.append(tuple(cyc))
    return out


def triangles_per_edge(G: nx.Graph) -> dict:
    """Number of triangles containing each edge."""
    out = {}
    adj = {n: set(G.neighbors(n)) for n in G.nodes}
    for u, v in G.edges():
        out[_key(u, v)] = len(adj[u] & adj[v])
    return out


# --------------------------------------------------------------------------
# Forman-Ricci curvature and its augmentations
# --------------------------------------------------------------------------

def forman_ricci(G: nx.Graph) -> dict:
    """Un-augmented FRC on an unweighted graph: F(e) = 4 - deg(u) - deg(v).

    Equation (1) of Fesser et al. This is the quantity that carries no
    information beyond the degree sequence — kept so the comparison against the
    augmentations is explicit rather than asserted.
    """
    return {_key(u, v): 4 - G.degree(u) - G.degree(v) for u, v in G.edges()}


def augmented_forman(G: nx.Graph, max_cycle: int = 3) -> dict:
    """Augmented Forman-Ricci curvature AF_n, equation (2) of Fesser et al.

        AF(e) = 2 + G_ee - sum_{e'~e} |G_ee' + G_e'e - 1|
                         - sum_{e'!~e} |G_ee' - G_e'e|

    where the count matrix G (Gamma in the paper) records, for each pair of
    edges, how many cycles contain both and whether they are *aligned* in each
    — i.e. whether the cycle traverses both from the smaller to the larger
    endpoint under a fixed vertex order, or both from larger to smaller. The
    alignment bookkeeping is needed because Forman's definition works with
    oriented 2-cells; the resulting AF value does not depend on the order
    chosen.

    ``max_cycle=3`` reproduces AF3, which the paper shows equals
    F(e) + 3 * #{triangles containing e}; the test suite checks that identity
    against this general implementation. ``max_cycle=4`` gives AF4, whose sign
    convention with respect to community structure is *inverted* relative to
    AF3 and ORC — within-community edges take lower AF4 values, not higher.
    """
    order = {n: i for i, n in enumerate(G.nodes)}
    cycles = _short_cycles(G, max_cycle)

    # Gamma[(e, e')] with the paper's asymmetric convention.
    gamma: dict = defaultdict(int)
    gamma_self: dict = defaultdict(int)

    for cyc in cycles:
        L = len(cyc)
        edges_dir = []
        for i in range(L):
            a, b = cyc[i], cyc[(i + 1) % L]
            e = _key(a, b)
            # True if the cycle traverses this edge from smaller to larger.
            ascending = order[a] < order[b]
            edges_dir.append((e, ascending))
        for e, _ in edges_dir:
            gamma_self[e] += 1
        for (e1, d1), (e2, d2) in combinations(edges_dir, 2):
            aligned = d1 == d2
            lo, hi = (e1, e2) if _elt(e1, order) < _elt(e2, order) else (e2, e1)
            if aligned:
                gamma[(lo, hi)] += 1
            else:
                gamma[(hi, lo)] += 1

    # Edges sharing at least one cycle with e, for the non-adjacent sum.
    shares_cycle: dict = defaultdict(set)
    for (a, b) in gamma:
        shares_cycle[a].add(b)
        shares_cycle[b].add(a)

    adj_edges = _adjacent_edges(G)
    out = {}
    for u, v in G.edges():
        e = _key(u, v)
        total = 2 + gamma_self[e]
        for e2 in adj_edges[e]:
            total -= abs(gamma[(e, e2)] + gamma[(e2, e)] - 1)
        for e2 in shares_cycle[e]:
            if e2 in adj_edges[e] or e2 == e:
                continue
            total -= abs(gamma[(e, e2)] - gamma[(e2, e)])
        out[e] = total
    return out


def _adjacent_edges(G: nx.Graph) -> dict:
    out = {}
    for u, v in G.edges():
        e = _key(u, v)
        s = set()
        for x in (u, v):
            for y in G.neighbors(x):
                e2 = _key(x, y)
                if e2 != e:
                    s.add(e2)
        out[e] = s
    return out


def _elt(e, order):
    return (order[e[0]], order[e[1]])


# --------------------------------------------------------------------------
# Ollivier-Ricci curvature, paper convention
# --------------------------------------------------------------------------

def ollivier_uniform(G: nx.Graph, edges=None, method: str = "exact") -> dict:
    """ORC with the uniform neighbour measure and unweighted shortest-path metric.

    Section 2.1 of Fesser et al.: mu_v is uniform over neigh(v), with no
    idleness term, and d(v1, v2) = 1 for an edge. This differs from
    ``ollivier.ollivier_ricci_curvature``, which uses a lazy walk and the
    weighted metric; both are legitimate, and mixing them would make the
    correlation tables meaningless.
    """
    import ot

    edges = list(G.edges()) if edges is None else list(edges)
    out = {}
    cache: dict = {}
    for u, v in edges:
        nu, nv = list(G.neighbors(u)), list(G.neighbors(v))
        if not nu or not nv:
            out[_key(u, v)] = np.nan
            continue
        mu = np.ones(len(nu)) / len(nu)
        mv = np.ones(len(nv)) / len(nv)
        C = np.zeros((len(nu), len(nv)))
        for i, a in enumerate(nu):
            if a not in cache:
                cache[a] = nx.single_source_shortest_path_length(G, a, cutoff=4)
            da = cache[a]
            for j, b in enumerate(nv):
                C[i, j] = da.get(b, 5)
        w1 = float(ot.emd2(mu, mv, C))
        out[_key(u, v)] = 1.0 - w1  # d(u,v) = 1
    return out


# --------------------------------------------------------------------------
# Curvature gap (Gosztolai & Arnaudon, as used by Fesser et al. Section 4)
# --------------------------------------------------------------------------

def curvature_gap(curvature: dict, partition: dict) -> float:
    """Separation between within- and between-community curvature, in sigmas.

        gap = |kappa_within - kappa_between| / sqrt((sd_w^2 + sd_b^2) / 2)

    Fesser et al. use this as a proxy for how well a curvature detects
    community structure: it is the number of standard deviations between the
    two mean curvatures.
    """
    within, between = [], []
    for (u, v), k in curvature.items():
        if not np.isfinite(k):
            continue
        (within if partition.get(u) == partition.get(v) else between).append(k)
    if len(within) < 2 or len(between) < 2:
        return float("nan")
    w, b = np.array(within, float), np.array(between, float)
    sigma = np.sqrt((w.var(ddof=1) + b.var(ddof=1)) / 2)
    return float(abs(w.mean() - b.mean()) / sigma) if sigma > 0 else float("nan")


def curvature_correlation_table(curvatures: dict[str, dict]) -> pd.DataFrame:
    """Pearson correlations between curvature measures — their Tables 1 and 2."""
    names = list(curvatures)
    keys = sorted(set.intersection(*[set(c) for c in curvatures.values()]))
    arr = {n: np.array([curvatures[n][k] for k in keys], float) for n in names}
    rows = []
    for a, b in combinations(names, 2):
        x, y = arr[a], arr[b]
        ok = np.isfinite(x) & np.isfinite(y)
        r = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 else np.nan
        rows.append({"pair": f"{a}, {b}", "pearson_r": round(float(r), 3),
                     "n_edges": int(ok.sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# AFRC community detection by sequential edge deletion (their Figure 5)
# --------------------------------------------------------------------------

def afrc_threshold(values: np.ndarray) -> float:
    """Two-component Gaussian mixture decision boundary, their Section 5.

        Delta = sd2/(sd1+sd2) * mu1 + sd1/(sd1+sd2) * mu2
    """
    from sklearn.mixture import GaussianMixture

    v = values[np.isfinite(values)].reshape(-1, 1)
    gm = GaussianMixture(n_components=2, random_state=0).fit(v)
    mu = gm.means_.ravel()
    sd = np.sqrt(gm.covariances_.ravel())
    i, j = np.argsort(mu)
    return float(sd[j] / (sd[i] + sd[j]) * mu[i] + sd[i] / (sd[i] + sd[j]) * mu[j])


def afrc_communities(
    G: nx.Graph, max_cycle: int = 3, threshold: float | None = None,
    max_deletions: int | None = None,
) -> tuple[dict, list]:
    """Sequential edge deletion by most-negative AF3 until all edges exceed Delta.

    Follows the pseudo-code in Figure 5 of Fesser et al. Curvature is
    recomputed after each deletion only for the affected edges; here the
    recomputation is done over the local neighbourhood of the removed edge,
    which is what makes the method cheap relative to ORC-based deletion.

    Returns ``(labels, removed_edges)``.
    """
    H = G.copy()
    curv = augmented_forman(H, max_cycle=max_cycle)
    if threshold is None:
        threshold = afrc_threshold(np.array(list(curv.values()), float))
        log.info("AFRC threshold from Gaussian mixture: %.3f", threshold)

    removed = []
    budget = max_deletions if max_deletions is not None else H.number_of_edges()
    while budget > 0:
        below = [(k, e) for e, k in curv.items() if k < threshold and H.has_edge(*e)]
        if not below:
            break
        below.sort()
        _, e = below[0]
        H.remove_edge(*e)
        removed.append(e)
        budget -= 1
        # Recompute locally: the removal can only change edges within two hops.
        local = set()
        for x in e:
            for y in H.neighbors(x):
                local.add(_key(x, y))
                for z in H.neighbors(y):
                    local.add(_key(y, z))
        if local:
            sub_nodes = {n for ed in local for n in ed}
            sub = H.subgraph(sub_nodes)
            fresh = augmented_forman(sub, max_cycle=max_cycle)
            for ed in local:
                if ed in fresh:
                    curv[ed] = fresh[ed]
        curv.pop(e, None)

    labels = {}
    for cid, comp in enumerate(nx.connected_components(H)):
        for n in comp:
            labels[n] = cid
    log.info("AFRC deletion removed %d edges -> %d components",
             len(removed), len(set(labels.values())))
    return labels, removed


# --------------------------------------------------------------------------
# Null models (their Section 3 / Appendix A)
# --------------------------------------------------------------------------

def null_models(G: nx.Graph, seed: int = 0) -> dict[str, nx.Graph]:
    """Erdos-Renyi and configuration-model nulls matched to ``G``.

    ER matches node and edge count only; the configuration model additionally
    preserves the degree sequence, which isolates how much of the observed
    curvature distribution is explained by degrees alone — the relevant control
    given that un-augmented FRC *is* a degree statistic.
    """
    n, m = G.number_of_nodes(), G.number_of_edges()
    er = nx.gnm_random_graph(n, m, seed=seed)
    deg = [d for _, d in G.degree()]
    cfg = nx.Graph(nx.configuration_model(deg, seed=seed))
    cfg.remove_edges_from(nx.selfloop_edges(cfg))
    return {"erdos_renyi": er, "configuration": cfg}


def _key(u, v):
    return (u, v) if str(u) <= str(v) else (v, u)
