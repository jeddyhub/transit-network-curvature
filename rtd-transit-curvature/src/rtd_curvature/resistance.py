"""Effective resistance on weighted graphs.

Effective resistance is the bridge between the combinatorics of the network and
its spectrum: for a connected graph on n nodes,

    R_ij = (e_i - e_j)^T L^+ (e_i - e_j),
    R_tot = sum_{i<j} R_ij = n * sum_{k>=2} 1/lambda_k,

so the Kirchhoff index is a spectral functional, and edge resistances are the
local quantity whose global sum it is. Foster's theorem pins them together:
sum over edges of w_ij R_ij equals n - 1 on any connected graph, regardless of
structure. That identity is a free correctness check on any implementation and
is asserted in the test suite.

Computationally, the naive route is a dense pseudoinverse, which is O(n^3) time
and O(n^2) memory — fine for a few thousand nodes, painful once ablation puts
it inside a loop over 125 routes. Two better options are implemented:

* an exact solver that factorizes the grounded Laplacian once (sparse LU) and
  reuses the factorization across all requested pairs, and
* a Spielman-Srivastava style Johnson-Lindenstrauss sketch giving all pairwise
  resistances to relative error eps from O(log n / eps^2) solves.

The exact solver is the default; the sketch exists because the fragility loop
is where this analysis stops being a toy.
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

log = logging.getLogger(__name__)


def laplacian(G: nx.Graph, weight: str = "weight") -> tuple[sp.csc_matrix, list]:
    """Return the weighted Laplacian and the node ordering it uses."""
    nodes = list(G.nodes())
    L = nx.laplacian_matrix(G, nodelist=nodes, weight=weight).astype(float).tocsc()
    return L, nodes


class ResistanceSolver:
    """Reusable factorization of the grounded Laplacian.

    Grounding (deleting one row and column) makes the singular Laplacian
    invertible without changing any resistance: the deleted node is fixed at
    zero potential, and resistances are potential *differences*.
    """

    def __init__(self, G: nx.Graph, weight: str = "weight", ground: int = 0):
        if G.number_of_nodes() < 2:
            raise ValueError("Effective resistance needs at least two nodes.")
        if not nx.is_connected(G):
            raise ValueError(
                "Graph is disconnected; effective resistance is infinite across "
                "components. Restrict to a component first."
            )
        self.L, self.nodes = laplacian(G, weight=weight)
        self.index = {n: i for i, n in enumerate(self.nodes)}
        self.n = len(self.nodes)
        self.ground = ground
        keep = [i for i in range(self.n) if i != ground]
        self._keep = np.asarray(keep)
        self._lu = splu(self.L[keep, :][:, keep].tocsc())

    def _reduce(self, i: int) -> int:
        return i if i < self.ground else i - 1

    def resistance_pairs(self, pairs, chunk: int = 256) -> np.ndarray:
        """Effective resistance for an iterable of ``(u, v)`` node-label pairs."""
        pairs = list(pairs)
        out = np.empty(len(pairs), dtype=float)
        m = self.n - 1
        for start in range(0, len(pairs), chunk):
            block = pairs[start : start + chunk]
            B = np.zeros((m, len(block)))
            for c, (u, v) in enumerate(block):
                iu, iv = self.index[u], self.index[v]
                if iu != self.ground:
                    B[self._reduce(iu), c] += 1.0
                if iv != self.ground:
                    B[self._reduce(iv), c] -= 1.0
            X = self._lu.solve(B)
            out[start : start + len(block)] = np.einsum("ij,ij->j", B, X)
        return out

    def grounded_inverse_diagonal(self) -> np.ndarray:
        """Diagonal of L_g^{-1}, padded with 0 at the ground index.

        Exact but O(n) solves; used only for the exact Kirchhoff index.
        """
        m = self.n - 1
        diag = np.zeros(self.n)
        eye = np.eye(m)
        for start in range(0, m, 256):
            block = eye[:, start : start + 256]
            X = self._lu.solve(block)
            idx = np.arange(start, min(start + 256, m))
            vals = X[idx, np.arange(len(idx))]
            for k, j in enumerate(idx):
                orig = j if j < self.ground else j + 1
                diag[orig] = vals[k]
        return diag


def effective_resistance(G: nx.Graph, pairs=None, weight: str = "weight") -> dict:
    """Effective resistance for the given pairs (default: all edges).

    Returns a dict keyed by the (unordered) pair.
    """
    solver = ResistanceSolver(G, weight=weight)
    pairs = list(G.edges()) if pairs is None else list(pairs)
    values = solver.resistance_pairs(pairs)
    return {tuple(sorted(p, key=str)): float(v) for p, v in zip(pairs, values)}


def resistance_efficiency(
    G: nx.Graph, pairs: list, weight: str = "weight"
) -> float:
    """Mean of 1 / R_ij over a fixed pair set, counting disconnected pairs as 0.

    This is the damage metric the ablation study reports, and the reason it
    exists is worth spelling out, because the obvious alternative is wrong.

    The obvious choice is mean effective resistance over surviving pairs. It
    fails badly: amputating a fragile branch *removes* the poorly-connected
    pairs from the average, so the mean resistance across survivors goes
    **down**. Ranking by it rewards exactly the ablations that do the most
    damage. Conditioning on survival is the trap.

    Taking reciprocals fixes this, because 1/R extends continuously to
    disconnected pairs: infinite resistance means zero conductance, so a
    severed pair contributes 0 rather than dropping out of the sample. And by
    Rayleigh's monotonicity law, deleting an edge cannot decrease any effective
    resistance, so this quantity is monotone non-increasing under any ablation.
    Damage always registers as a drop, disconnection registers as the largest
    drop available, and the two are on one scale instead of three that
    disagree in sign.

    ``pairs`` should be the *same* sample used for the intact network, so the
    comparison is paired and Monte Carlo noise cancels.
    """
    if G.number_of_nodes() < 2 or not pairs:
        return 0.0
    present = set(G.nodes)
    total = 0.0
    by_component: dict[int, list] = {}
    comp_of = {}
    for cid, comp in enumerate(nx.connected_components(G)):
        for n in comp:
            comp_of[n] = cid

    for u, v in pairs:
        if u not in present or v not in present:
            continue  # contributes 0
        cu, cv = comp_of[u], comp_of[v]
        if cu != cv:
            continue  # disconnected: 1/inf = 0
        by_component.setdefault(cu, []).append((u, v))

    components = list(nx.connected_components(G))
    for cid, cpairs in by_component.items():
        sub = G.subgraph(components[cid])
        if sub.number_of_nodes() < 2:
            continue
        solver = ResistanceSolver(sub, weight=weight)
        r = solver.resistance_pairs(cpairs)
        total += float(np.sum(1.0 / r[r > 0]))

    return total / len(pairs)


def spanning_tree_centrality(G: nx.Graph, weight: str = "weight",
                             resistances: dict | None = None) -> dict:
    """tau_e = w_e * R_e, the probability that e is in a uniform spanning tree.

    This is the quantity the whole project turns on, so it is worth stating
    precisely. By the Matrix-Tree theorem, the probability that edge e appears
    in a spanning tree drawn uniformly at random (weighted by edge weights) is
    exactly w_e R_e. Three consequences follow immediately:

    * ``tau_e`` lies in (0, 1].
    * ``tau_e == 1`` if and only if e is a bridge -- every spanning tree must
      use it, because there is no other way across.
    * Foster's theorem, sum of tau_e = n - 1, is then just the statement that a
      spanning tree has n - 1 edges. It is a conservation law: making one part
      of the network more redundant necessarily pushes reliance elsewhere.

    So tau is a *continuous relaxation of bridge-ness*, and that is exactly
    what a fragility study wants. ``networkx.bridges`` answers a yes/no
    question, and on a real transit network the answer is almost always no --
    while a link with tau = 0.94 is one where 94% of spanning structures depend
    on it, which is a bridge in every practical sense and invisible to the
    binary test. Ranking by tau degrades gracefully where the combinatorial
    predicate falls off a cliff.

    The one limitation is saturation: every true bridge ties at exactly 1, so
    tau cannot rank bridges against each other. Break those ties on what is
    lost downstream (component size), not on tau.
    """
    R = resistances or effective_resistance(G, weight=weight)
    out = {}
    for u, v, d in G.edges(data=True):
        key = (u, v) if str(u) <= str(v) else (v, u)
        out[key] = float(d.get(weight, 1.0)) * R[key]
    return out


def kirchhoff_index(G: nx.Graph, weight: str = "weight", exact: bool = True,
                    n_samples: int = 2000, rng: np.random.Generator | None = None) -> float:
    """Total effective resistance R_tot = sum_{i<j} R_ij.

    With M the grounded inverse padded at the ground index,
    R_tot = n * tr(M) - 1^T M 1, which is exact but needs n linear solves.
    For large graphs, ``exact=False`` estimates the *mean* pairwise resistance
    from a random pair sample and rescales, which is unbiased and enough for
    the ranking comparisons the fragility study makes.
    """
    if not nx.is_connected(G):
        return float("inf")
    n = G.number_of_nodes()
    if exact:
        solver = ResistanceSolver(G, weight=weight)
        m = n - 1
        M = solver._lu.solve(np.eye(m))
        return float(n * np.trace(M) - M.sum())
    mean_r = mean_pairwise_resistance(G, weight=weight, n_samples=n_samples, rng=rng)
    return float(mean_r * n * (n - 1) / 2)


def mean_pairwise_resistance(
    G: nx.Graph,
    weight: str = "weight",
    n_samples: int = 2000,
    pairs=None,
    rng: np.random.Generator | None = None,
) -> float:
    """Monte Carlo estimate of the average effective resistance between nodes.

    Passing a *fixed* ``pairs`` list across ablations turns this from an
    estimator into a paired comparison: the sampling noise cancels between the
    baseline and the ablated network, so small degradations remain detectable.
    ``fragility.py`` relies on this.
    """
    if not nx.is_connected(G):
        return float("inf")
    solver = ResistanceSolver(G, weight=weight)
    nodes = solver.nodes
    if pairs is None:
        rng = rng or np.random.default_rng(0)
        n = len(nodes)
        i = rng.integers(0, n, size=n_samples)
        j = rng.integers(0, n, size=n_samples)
        mask = i != j
        pairs = [(nodes[a], nodes[b]) for a, b in zip(i[mask], j[mask])]
    else:
        pairs = [p for p in pairs if p[0] in solver.index and p[1] in solver.index]
    if not pairs:
        return float("nan")
    return float(np.mean(solver.resistance_pairs(pairs)))


def sample_node_pairs(G: nx.Graph, n_samples: int = 2000, seed: int = 0) -> list:
    """A fixed random pair set, reused across ablations for paired comparison."""
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    n = len(nodes)
    i = rng.integers(0, n, size=n_samples)
    j = rng.integers(0, n, size=n_samples)
    return [(nodes[a], nodes[b]) for a, b in zip(i, j) if a != b]


def jl_resistance_embedding(
    G: nx.Graph, epsilon: float = 0.1, weight: str = "weight",
    seed: int = 0
) -> tuple[np.ndarray, dict]:
    """Spielman-Srivastava sketch: vectors z_i with ||z_i - z_j||^2 ~ R_ij.

    Builds Z = Q B W^{1/2} ... more precisely we form Y = (1/sqrt(k)) Q W^{1/2} B,
    where Q is k x m Gaussian, B the signed incidence matrix, and then solve
    L Z^T = Y^T. Then ||Z e_i - Z e_j||^2 approximates R_ij to relative error
    epsilon with high probability for k = O(log n / epsilon^2).

    Returns ``(Z, index)`` where ``Z`` is k x n and ``index`` maps node labels
    to columns. Useful when every pairwise resistance is wanted at once.
    """
    L, nodes = laplacian(G, weight=weight)
    index = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    edges = list(G.edges(data=True))
    m = len(edges)
    k = max(4, int(np.ceil(8 * np.log(max(n, 2)) / epsilon**2)))

    rows, cols, vals = [], [], []
    for e, (u, v, d) in enumerate(edges):
        w = np.sqrt(float(d.get(weight, 1.0)))
        rows += [e, e]
        cols += [index[u], index[v]]
        vals += [w, -w]
    WB = sp.csc_matrix((vals, (rows, cols)), shape=(m, n))

    rng = np.random.default_rng(seed)
    Q = rng.normal(0, 1 / np.sqrt(k), size=(k, m))
    Y = Q @ WB  # k x n

    ground = 0
    keep = [i for i in range(n) if i != ground]
    lu = splu(L[keep, :][:, keep].tocsc())
    Z = np.zeros((k, n))
    Z[:, keep] = lu.solve(Y[:, keep].T).T
    log.info("JL embedding: k=%d projections for eps=%.2f on n=%d", k, epsilon, n)
    return Z, index
