# Structural fragility in a transit network

**Which links does a transit network quietly depend on — and who finds out when one fails?**

A spectral analysis of the Denver RTD network from its public GTFS feed. For
every link it computes the probability that the network's connectivity runs
through it, validates that number against brute-force ablation, benchmarks it
against the tools transportation practice already uses, and then asks the
question the mathematics cannot answer on its own: *whose* connectivity, and *at
what hour*.

📓 **[`notebooks/rtd_curvature_analysis.ipynb`](notebooks/rtd_curvature_analysis.ipynb)** — the whole analysis end to end, ~6 minutes.

---

## Headline results

| | |
|---|---|
| Median link τ | **0.814** — the typical link carries 81% of the network's connective structure |
| Links that are true bridges | 68 (1.0%) |
| Links with τ > 0.90 | **1,168 (17.1%)** — the binary bridge test undercounts dependence 17-fold |
| Spearman(daily trips, τ) | **+0.15** — frequency does not buy resilience |
| Spearman(single-route link, τ) | **+0.02** — exclusivity does not predict criticality |
| Places with no service after 22:00 | **1,623 (30%)** |
| Curvature gap, geographic partition | **< 1σ** — RTD has no modular community structure |
| Spearman(τ, Ollivier-Ricci) | **−0.09** — dependence and community are separate axes |
| Cost: τ vs. full ablation sweep | 1.1 s vs. 218 s |

## Data

`google_transit.zip`, runboard `Jun26-36929-18-25-20260805-030207`, valid
2026-06-07 to 2026-09-26 — 125 routes (116 bus, 5 light rail, 4 commuter rail),
7,574 stops, 21,501 trips. Modelled on Wednesday 2026-06-10 (service IDs
`MT` + `WK`, 8,583 trips). The resulting graph holds **5,376 places and 6,838
links**.

RTD publishes at
[rtd-denver.com/open-records/open-spatial-information/gtfs](https://www.rtd-denver.com/open-records/open-spatial-information/gtfs);
only `google_transit.zip` is needed. Feeds change in January, May and August, so
numbers will drift with the runboard.

`scripts/make_synthetic_feed.py` writes a small feed with *planted* fragility so
the tests and CI run with no network access, and predictors can be checked
against a known answer rather than only a measured one.

## What "fragility" means here

Plainly: **a link is fragile if the network has no other way around it.**

Imagine every way of wiring the system into a minimal skeleton that still
connects every stop to every other — a spanning tree. Some links appear in
almost every such skeleton; the network keeps needing them. Others appear in
few, because there is always another way round. The quantity

$$\tau_e = w_e R_e$$

— link frequency times effective resistance across it — is *exactly* the
fraction of those skeletons that use link *e*. By the Matrix-Tree theorem:

- τ ∈ (0, 1], and **τ = 1 if and only if *e* is a bridge**;
- **Foster's theorem**, Σ τ = *n* − 1, is the statement that a spanning tree has
  *n* − 1 edges — so redundancy is *conservative*: strengthening one corridor
  pushes dependence elsewhere. You cannot make a network robust everywhere at once;
- **Rayleigh monotonicity**: withdraw a link and every remaining τ weakly rises.
  Fragility compounds;
- **Scale invariance**: scaling all frequencies leaves τ unchanged. A system-wide
  20% service cut does not move it; *dropping a route* does. τ measures
  structural dependence, not service level — conflating the two is the easiest
  mistake to make with this tool.

The useful part is the middle of the range. `networkx.bridges` answers a yes/no
question, and on a real network the answer is nearly always *no*. A link at
**τ = 0.94** is not a bridge by that test, but 94% of the network's connective
structure runs through it — typically because the alternative is a detour no
rider would take. τ is the continuous relaxation, and it degrades gracefully
exactly where the combinatorial predicate falls off a cliff.

## Findings

**1. RTD is very close to a tree.** 6,838 links against the 5,375 a spanning
tree needs — only 21% redundant capacity. Median τ = 0.814; just 4.2% of links
fall below τ = 0.5, where genuine alternatives exist.

**2. The binary bridge test undercounts dependence 17-fold.** 68 true bridges
versus 1,168 links above τ = 0.90.

**3. Neither frequency nor exclusivity predicts criticality.**
Spearman(trips, τ) = +0.15; Spearman(single-route, τ) = +0.02. Lone Tree City
Center ↔ Sky Ridge runs 259 trips/day at τ = 1.00. Ten of the 73 most critical
links are served by *multiple* routes — they run parallel down one corridor,
adding frequency but no alternative path. **Redundancy in service is not
redundancy in structure**, and this is the link-level result no trivial count
reproduces.

**4. The obvious damage metric is backwards.** Mean effective resistance over
*surviving* pairs improves under amputation, because cutting a branch deletes
the badly-connected pairs from the average. An early version of this analysis
ranked harmless trunk routes above routes that stranded passengers. The fix is
mean of 1/*R* with severed pairs counted as zero — monotone by Rayleigh's law. A
regression test pins the naive metric's non-monotonicity.

**5. A negative result worth reporting.** Route-level fragmentation turned out
near-tautological: Spearman(exclusive edge count, stops stranded) = **0.983**.
Ranking routes by stranding measures arithmetic, not geometry, and τ *loses* to
counting there. Against the non-tautological accessibility objective τ leads
(0.727) over counting (0.712), resistance curvature (0.561) and edge betweenness
(0.459) — but not decisively. **The link level is where spectral methods earn
their keep**, precisely because that is where counting sees nothing.

**6. "Most fragile" is a values question wearing a metric's clothes.**
*Fragmentation* (who loses service) and *efficiency* (average accessibility) are
both defensible and rank routes very differently. Peripheral branches are cheap
by the efficiency measure *precisely because they are peripheral*. `--objective`
is explicit rather than silent.

**7. The network has a clock.** **1,623 places (30%) have no service after
22:00**, and what remains is measurably more fragile — near-bridge share rises
from 18% to 27%, and the network splits into disconnected components from 19:00
onward. The riders inside that difference are disproportionately those with
least control over when they travel.

**8. RTD is a near-twin of the US Power Grid.** Replicating the Weber-group
curvature experiments puts RTD's correlation profile almost exactly on their
Power Grid row, and three independent lines of evidence agree it has **no
modular community structure**. Full detail in
[`docs/WEBER_REPLICATION.md`](docs/WEBER_REPLICATION.md).

## On which curvatures are implemented

A transit network is a graph, not a combinatorial manifold, and that constrains
which notions of curvature mean anything.

- **Spanning-tree centrality τ** and **resistance curvature κ**
  (Devriendt–Lambiotte) are intrinsically graph-theoretic. Both are implemented.
  κ is retained but *not* claimed as a fragility measure — on RTD it correlates
  +0.07 with accessibility damage and −0.44 with fragmentation. It marks dense
  hubs, not bottlenecks.
- **Ollivier-Ricci curvature** is defined by optimal transport on any metric
  measure space, so a graph with a shortest-path metric qualifies. Implemented in
  `weber.py` under the convention of the paper being replicated.
- **Forman-Ricci curvature** needs a CW complex. On a bare 1-complex it collapses
  to 4 − deg(*u*) − deg(*v*) — a degree statistic in geometric vocabulary. Weber's
  group answers this by *supplying* 2-cells from the graph's own short cycles
  (augmented Forman, AFRC), which is principled, so `weber.py` implements it
  faithfully. The empirical verdict: RTD has **92× more triangles than chance**,
  but **89.6% of its edges lie in no triangle**, so AF₃ is identically
  un-augmented FRC for nine links in ten. Plain FRC is kept only as
  `weighted_degree_baseline`, named for what it is.
- **Ricci flow and surgery** were implemented, produced no finding on RTD, and
  were removed to keep the repository honest about what it uses. Recoverable from
  git history if wanted.

## The interpretive layer

Two defaults encode social claims in technical clothing, and `timeslice.py`
exists so they can be varied rather than inherited:

- **Uniform pair sampling** asserts every stop pair generates equal travel — a
  view from nowhere, and the direct cause of finding 6. `weighted_pair_sample`
  accepts any per-node weight, so census measures drop straight in. The most
  revealing is **zero-vehicle households**, the population for whom the network
  is not one option among several; under that weighting the two objectives should
  converge, because it removes the tacit assumption that a stranded rider can
  drive. `compare_weightings` sorts routes by how far they *move* between
  assumptions — large movement means the assumption, not the network, is driving
  the answer.
- **Day aggregation** hides the difference between a corridor with six routes at
  08:00 and one at 23:00. `build_time_slices` rebuilds per window;
  `places_lost_after` returns a plain list of places with no service in a window
  — the least mathematical output here and usually the most legible.

This connects to Title VI service-equity analysis, which US transit agencies are
already required to perform. The intended output is a screening layer that tells
an equity analysis where to look, not a verdict.

## Install and run

Requires Python ≥ 3.10.

```bash
git clone <this-repo> && cd rtd-transit-curvature
pip install -e ".[dev]"
pytest                              # 48 tests, no network access needed
```

**The notebook** is the recommended entry point:

```bash
pip install -e ".[notebooks]"
jupyter lab notebooks/rtd_curvature_analysis.ipynb
```

It looks for `data/raw/google_transit.zip` and falls back to downloading the
live feed. To run fully offline, generate the synthetic feed first and set
`FEED = "data/synthetic"` in the setup cell.

**Or the CLI**, which writes tables and figures to `results/`:

```bash
make demo     # synthetic feed, ~1 minute — verifies the pipeline
make rtd      # live RTD feed, ~6 minutes — reproduces the findings
```

Stages can be run independently, which matters because the ablation sweep is the
slow one:

```bash
rtd-curvature build --feed data/raw/google_transit.zip
rtd-curvature curvature
rtd-curvature fragility --mode route --objective fragmentation
rtd-curvature evaluate
```

Useful flags: `--cluster-radius` (stop consolidation, metres), `--route-types`
(GTFS codes, e.g. `0 1 2` for rail only), `--transfer-radius` (add walking
transfers), `--objective` (`fragmentation` | `efficiency` | `combined`).

## Layout

```
notebooks/rtd_curvature_analysis.ipynb   the analysis, end to end
docs/FINDINGS.md                         results write-up
docs/METHODS.md                          method and limitations
docs/WEBER_REPLICATION.md                Weber-group replication
src/rtd_curvature/
  gtfs.py         feed download, caching, service-calendar resolution
  graph.py        GTFS -> graph: stop consolidation, weighting, time windows
  resistance.py   effective resistance, spanning-tree centrality, efficiency, JL sketch
  curvature.py    resistance curvature, degree baseline
  weber.py        AFRC, ORC (paper convention), curvature gap, AFRC community detection
  fragility.py    ablation ground truth; the objective choice
  evaluate.py     predictors vs. ground truth, against betweenness
  timeslice.py    temporal slicing and pair weighting
  plotting.py     maps and distributions
  cli.py          pipeline entry point
scripts/
  make_synthetic_feed.py   offline feed with planted fragility
  build_notebook.py        regenerates the notebook from plain text
tests/                     48 tests
```

## Correctness

The mathematical claims are pinned by tests, not asserted:

- **τ = 1 exactly on bridges**, and τ < 1 elsewhere, on graphs mixing bridges
  with redundant structure;
- **τ against brute-force enumeration** of every spanning tree on a small
  weighted graph;
- **Foster's theorem** on weighted random graphs; **Kirchhoff index** against the
  Laplacian spectrum; resistances against closed forms for paths, cycles and
  complete graphs; ground-node invariance;
- **Rayleigh monotonicity** of resistance efficiency, *and* the non-monotonicity
  of the naive survivor-mean metric;
- **AFRC against the worked example** in Fesser et al. Figure 1(b)/Appendix B,
  and against their closed form AF₃ = F + 3·#triangles;
- window filtering partitions trips exactly across disjoint time windows.

## Limitations

1. τ is topological: nothing about capacity, crowding, reliability, or fare, and
   invariant to uniform service level.
2. Scheduled service, not realised service. Delays and detours need GTFS-RT.
3. Ablation removes routes cleanly; real disruptions are partial and time-bounded.
4. Uniform pair sampling is the default and is not neutral.
5. 60 m stop consolidation is a tuned parameter; sensitivity should accompany
   any result.
6. One runboard, one service day. Seasonal variation is unexamined.
7. The curvature-gap and community-detection results rest on a *k*-means
   geographic proxy partition, since RTD publishes no community metadata. A
   partition from operational structure — garages, service districts, fare zones
   — would be a stronger test.

## References

- K. Devriendt, R. Lambiotte. *Discrete curvature on graphs from the effective resistance.* J. Phys. Complexity **3**, 025008 (2022).
- L. Fesser, S. Serrano de Haro Ivañez, K. Devriendt, M. Weber, R. Lambiotte. *Augmentations of Forman's Ricci curvature and their applications in community detection.* J. Phys. Complexity **5**, 035010 (2024).
- M. Weber, E. Saucan, J. Jost. *Characterizing complex networks with Forman-Ricci curvature and associated geometric flows.* J. Complex Networks **5**(4), 527–550 (2017).
- Y. Ollivier. *Ricci curvature of Markov chains on metric spaces.* J. Funct. Anal. **256**(3), 810–864 (2009).
- D. Spielman, N. Srivastava. *Graph sparsification by effective resistances.* SIAM J. Comput. **40**(6), 1913–1926 (2011).
- R. M. Foster. *The average impedance of an electrical network.* Contributions to Applied Mechanics (1949).
- R. Forman. *Bochner's method for cell complexes and combinatorial Ricci curvature.* Discrete Comput. Geom. **29**, 323–374 (2003).

## License

MIT — see [`LICENSE`](LICENSE). RTD's GTFS data is subject to
[RTD's license agreement](https://www.rtd-denver.com/open-records/open-spatial-information/gtfs);
no RTD data is redistributed in this repository.
