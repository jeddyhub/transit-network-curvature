# Methods

## 1. GTFS to graph

**Nodes are places, not stops.** A GTFS `stop_id` is infrastructure, not a
location: an intersection appears two or four times (one per direction), a rail
station once per platform. On the real feed this matters a lot — 7,574 stops
consolidate to 5,435 places. Two passes: group by `parent_station` (496 stops
carry one), then DBSCAN on the haversine metric at 60 m.

**Edges are conductances.** Weight *w* = trips per service day, so effective
resistance reads as *how hard is it to get from here to there, given both
redundancy and frequency*. Travel time is kept separately as `seconds`:
conductance drives the spectral quantities, travel time the metric ones.

**Service day.** RTD uses six service IDs; a Wednesday activates `MT` + `WK`
(8,583 trips), a Friday activates `FR` + `P_Fri` + `WK`. The calendar resolver
handles `calendar.txt` and `calendar_dates.txt` together.

**Time windows filter segments, not rows.** Filtering `stop_times` before
pairing consecutive stops drops any segment straddling a boundary from *both*
windows — a trip departing 08:58 and arriving 09:01 vanishes. Segments are built
first and filtered by their own departure time, so disjoint windows partition
segments exactly (`test_windows_partition_trips`).

## 2. Effective resistance

    R_ij = (e_i - e_j)^T L^+ (e_i - e_j),   R_tot = n * sum_{k>=2} 1/lambda_k

The grounded Laplacian (one row/column deleted; the deleted node is held at zero
potential and resistances are potential *differences*) is factorized once by
sparse LU and reused across all pairs. A Spielman–Srivastava JL sketch is
available for all-pairs work. On the 5,376-node RTD graph, all 6,838 edge
resistances take 2.4 s.

## 3. Spanning-tree centrality τ — the central quantity

    tau_e = w_e R_e

By the Matrix-Tree theorem this is exactly the probability that edge *e* lies in
a spanning tree drawn with probability proportional to its weight product.
Hence τ ∈ (0,1]; **τ = 1 iff *e* is a bridge**; and Foster's theorem Σ τ = *n*−1
is the statement that a spanning tree has *n*−1 edges. Verified on RTD:
Σ τ = 5375.000, *n*−1 = 5375.

Pinned three ways in `test_resistance.py`: exact bridge characterization to
1e-9, Foster's sum on weighted random graphs, and agreement with brute-force
enumeration of every spanning tree on a small graph.

**Three properties that shape interpretation.**

*Monotone* (Rayleigh): removing an edge weakly increases every remaining τ.
Fragility compounds.

*Scale-invariant*: scaling all conductances by *c* scales all resistances by
1/*c*, leaving τ fixed. **τ measures structural dependence, not service level.**
A uniform 20% service cut does not move it; route withdrawal does. Using it as a
service-quality metric gives a wrong answer.

*Saturating*: all true bridges tie at exactly 1, so τ cannot rank bridges
against each other. Break those ties on what is lost downstream.

## 4. Curvature: what is implemented and what is not

**Resistance curvature** (Devriendt–Lambiotte 2022):

    p_i = 1 - (1/2) sum_{j~i} w_ij R_ij,    kappa_ij = 2(p_i + p_j) / R_ij

Node curvatures sum to 1 by Foster. Retained, but the repository does not claim
it measures fragility: on RTD, κ averaged over a route correlates +0.07 with
accessibility damage and −0.44 with the fragmentation objective. It marks dense
hubs, not bottlenecks.

**Ollivier-Ricci curvature** — κ(x,y) = 1 − W₁(m_x, m_y)/d(x,y), with m_x a lazy
random-walk measure and W₁ solved as a transport LP. Defined by optimal transport
on any metric measure space, so a graph with a shortest-path metric qualifies; it
needs no cells above dimension one. Retained for mesoscale structure. Not run at
full RTD scale for the current findings.

**Forman-Ricci curvature — deliberately absent.** Forman's construction is
defined for weighted CW complexes, where a cell's curvature draws on the cells
above and below it in dimension. A transit network is a 1-complex with no
canonical 2-cells — nothing distinguishes which cycles are faces, and any choice
(fill all triangles? all chordless cycles?) is arbitrary. Restricted to a
1-complex, augmented Forman collapses to 4 − deg(u) − deg(v): a relabelled degree
statistic. Reporting it as a third curvature would overstate how many independent
geometric signals this network carries. It survives only as
`weighted_degree_baseline`, named for what it is. On polytope graphs the face
lattice supplies genuine 2-cells and Forman does real work; that structure has no
analogue here.

## 5. Ablation

For each route, remove the links *only* it serves (cutting a route does not
delete a street other routes also run on), then measure damage.

**Resistance efficiency** — mean of 1/R over a fixed pair sample, severed pairs
counted as 0 — is the damage metric. The obvious alternative fails silently:
mean resistance over *surviving* pairs **improves** under amputation, because
cutting a branch removes the badly-connected pairs from the average. Ranking by
it prefers exactly the ablations that strand the most people. Reciprocals fix
this — 1/R extends continuously to disconnected pairs — and Rayleigh's law makes
the result monotone under edge removal. `test_fragility_metrics.py` pins both the
monotonicity and the naive metric's failure.

The pair sample is drawn once and reused, making comparisons paired so Monte
Carlo noise cancels.

**The objective is a parameter.** `fragmentation` (lexicographic: stranding
anyone outranks any pure degradation) versus `efficiency` (average
accessibility). On RTD these rank routes very differently, and — importantly —
the fragmentation objective turned out to be near-tautological with a trivial
count (ρ = 0.983 against exclusive edge count). That is a finding about the
objective, not about the network, and it is reported as such in FINDINGS.md.

## 6. Evaluation

Predictors are scored by Spearman ρ, precision@k, and AUC against **edge
betweenness centrality**, the standard tool for this task in transportation
practice, plus trivial counting baselines. If a spectral method merely reproduces
a baseline at higher cost, that is the finding and it gets reported — as it was
for the fragmentation objective.

## 7. Interpretive layer

Two defaults encode social claims and are exposed as parameters:

- **Uniform pair sampling** asserts every stop pair generates equal travel.
  `weighted_pair_sample` accepts any per-node weight — population, jobs,
  zero-vehicle households. `compare_weightings` reports rank movement across
  assumptions and sorts by spread; large movement means the assumption, not the
  network, is driving the answer.
- **Day aggregation** hides the difference between a corridor with six routes at
  08:00 and one at 23:00. `build_time_slices` rebuilds per window;
  `places_lost_after` lists places with no service in a window at all (1,623 on
  RTD after 22:00).

## Limitations

1. τ is topological: nothing about capacity, crowding, reliability, or fare, and
   invariant to uniform service level.
2. Scheduled service, not realised service. Delays and detours need GTFS-RT.
3. Ablation removes routes cleanly; real disruptions are partial and time-bounded.
4. Uniform pair sampling is the default and is not neutral.
5. 60 m consolidation is a tuned parameter; sensitivity should accompany results.
6. One runboard, one service day. Seasonal variation is unexamined.
