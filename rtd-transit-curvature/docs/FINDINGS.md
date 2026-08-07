# Findings: RTD, June 2026 runboard

**Feed.** `google_transit.zip`, version `Jun26-36929-18-25-20260805-030207`, valid
2026-06-07 to 2026-09-26. 125 routes (116 bus, 5 light rail, 4 commuter rail),
7,574 stops, 21,501 trips. Modelled service day: Wednesday 2026-06-10
(service IDs `MT` + `WK`, 8,583 trips across 123 routes).

**Graph.** 7,574 GTFS stops consolidate to 5,435 places at a 60 m radius; the
largest connected component holds **5,376 places and 6,838 links**.

---

## 1. RTD is very close to a tree

| | |
|---|---|
| Places (nodes) | 5,376 |
| Links (edges) | 6,838 |
| Link/place ratio | **1.27** |
| Mean degree | 2.54 |
| Independent cycles (*E* − *V* + 1) | 1,463 |

A spanning tree of this network needs 5,375 links. RTD has 6,838. Only **21% of
links are redundant capacity** in the graph-theoretic sense; the other 79% are
doing structural work that nothing else does.

This shows up directly in the τ distribution:

| Percentile | τ |
|---|---|
| 10th | 0.640 |
| 25th | 0.725 |
| **50th** | **0.814** |
| 75th | 0.878 |
| 90th | 0.928 |
| 99th | 0.996 |

The **median link carries 81% of the network's connective structure**. Only 4.2%
of links fall below τ = 0.5, the threshold at which there is genuinely more than
one way around. Foster's identity checks out exactly: Σ τ = 5375.000 = *n* − 1.

## 2. The binary bridge test undercounts dependence seventeen-fold

- Links that are true bridges (τ = 1, `nx.bridges` finds these): **68**
- Links with τ > 0.90: **1,168**

The standard tool reports that 1.0% of RTD's network is a single point of
failure. The continuous measure says 17.1% is *practically* a single point of
failure. A link at τ = 0.94 has a technical alternative path that 94% of the
network's connective structure nonetheless declines to use — typically a
detour so long that no rider would treat it as an alternative.

This gap is the clearest argument for τ over the combinatorial predicate, and
it is much larger on RTD than on synthetic data, because real networks are full
of near-bridges that a yes/no test cannot see.

## 3. Frequency does not buy resilience

**Spearman(daily trips, τ) = +0.151.** Essentially unrelated — and *positive*,
meaning high-frequency links are, if anything, marginally more structurally
critical, not less.

The clearest cases sit at the top of the τ ranking:

| Link | Trips/day | τ |
|---|---|---|
| Lone Tree City Center ↔ Sky Ridge Station | 259 | 1.00 |
| Lone Tree City Center ↔ Ridgegate Parkway Station | 259 | 1.00 |
| Federal Center ↔ Red Rocks Community College | 130 | 1.00 |
| W 38th Ave & Dover ↔ 8900 Block W 38th Ave | 69 | 1.00 |

259 trips a day and still a hard bridge. Frequency and redundancy are
independent axes, and an agency that reads "high-frequency corridor" as
"resilient corridor" is reading the wrong variable. Ten of the 73 most critical
links carry over 100 trips per day.

## 4. Exclusivity tells you nothing about criticality

The intuitive proxy — "only one route serves this link, so it must be fragile" —
does not work.

**Spearman(is_exclusive, τ) = +0.015.** Mean τ is 0.786 on exclusive links and
0.788 on shared links: indistinguishable. Only **1.1%** of the 5,680
single-route links are near-certain, while **10 of the 73** most critical links
are served by *multiple* routes — the routes simply run parallel down the same
corridor, which adds frequency but no alternative path.

Redundancy in *service* is not redundancy in *structure*. This is the
link-level result that no trivial count reproduces, and it is where τ earns its
keep.

## 5. Route-level fragmentation is a counting problem, not a spectral one

Here is the negative result, and it is worth stating plainly.

Ablating all 123 routes and ranking by stops stranded gives a ground truth
almost perfectly predicted by a trivial baseline:

**Spearman(exclusive edge count, disconnected fraction) = +0.983.**

Removing a route strands stops in near-exact proportion to how many links only
it serves. That is arithmetic, not geometry. Against this objective τ scores
0.853 and *loses* to counting. An earlier version of this analysis would have
reported 0.85 as a success; it is better read as evidence the objective was
poorly chosen.

Against the non-tautological objective — accessibility degradation across the
whole network — the picture changes:

| Predictor (truth = efficiency drop) | Spearman ρ | Precision@15 |
|---|---|---|
| **spanning-tree centrality (sum)** | **0.727** | **0.733** |
| exclusive edge count | 0.712 | 0.600 |
| resistance curvature κ (sum) | 0.561 | 0.267 |
| **edge betweenness (sum)** | **0.459** | 0.200 |
| bridge count (`nx.bridges`) | −0.145 | 0.133 |

τ leads, betweenness — the standard tool in transportation practice — trails
badly, and the binary bridge count is worse than useless. But τ's margin over
naive counting is 0.727 vs 0.712, which is not a decisive win.

**The honest summary:** at the *route* level, spectral methods barely beat
counting. At the *link* level (finding 4), they measure something counting
cannot see at all. The link-level question is the one to lead with.

Cost, measured: τ over all 6,838 links takes **2.4 s**; the full ablation sweep
takes **218 s**, ~90× more, and must be redone every runboard.

## 6. The network people ride at night is a different network

Rebuilding the graph per service window, same Wednesday:

| Window | Places | Links | Components | τ = 1 share | τ > 0.9 share | Mean τ |
|---|---|---|---|---|---|---|
| AM peak (06–09) | 5,310 | 6,689 | 1 | 1.8% | 18.4% | 0.794 |
| Midday (10–14) | 5,191 | 6,513 | 1 | 0.9% | 18.6% | 0.797 |
| PM peak (16–19) | 5,345 | 6,754 | 1 | 1.3% | 18.0% | 0.791 |
| Evening (19–22) | 4,855 | 6,030 | **3** | 1.7% | 20.8% | 0.804 |
| **Night (22–02)** | **3,753** | 4,583 | **2** | **2.9%** | **27.0%** | **0.818** |

**1,623 places — 30% of the network — have no service at all after 22:00.**
What remains is measurably more fragile: bridge share rises from 1.8% to 2.9%,
near-bridge share from 18% to 27%, and the network stops being connected at all,
splitting into separate components from 19:00 onward.

A day-aggregated analysis reports one number for a corridor served six times an
hour at 08:00 and once at 23:00. Those are not the same corridor, and the people
inside the difference are disproportionately those with least control over when
they travel: shift workers in hospitals, hotels, cleaning, and food service.

This is the finding least dependent on any of the mathematics and probably the
most actionable.

## What these numbers do and do not support

**Supported:** RTD is structurally thin (median τ = 0.81); the standard binary
bridge test misses most of its dependence; frequency does not predict structural
criticality; single-route service does not predict it either; the night network
is smaller and more fragile than the day network.

**Not supported:** that τ is a decisive improvement for *route-level* fragility
ranking — there it barely beats counting exclusive edges.

**Not addressed:** capacity, crowding, reliability, or fare. τ is scale-invariant,
so a uniform service cut does not move it at all. Scheduled service is not
realised service; delays and detours need GTFS-RT. Ollivier-Ricci flow was not
run at full network scale for these results; the stale synthetic output was
deleted rather than reported.

**Deliberately unweighted:** every pair sample here is uniform over places,
which asserts that a trip between any two stops matters as much as any other.
Re-running finding 5 weighted by population or zero-vehicle households is the
single most valuable next step, and would likely move the efficiency and
fragmentation objectives toward each other.
