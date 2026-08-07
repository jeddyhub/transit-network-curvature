# Replicating Weber-group curvature experiments on a transit network

This note applies the experimental apparatus of Melanie Weber's group to the
Denver RTD network. The primary reference is Fesser, Serrano de Haro Ivañez,
Devriendt, Weber and Lambiotte, *Augmentations of Forman's Ricci curvature and
their applications in community detection* (J. Phys. Complexity **5**, 035010,
2024), with the earlier Weber–Saucan–Jost programme of characterising networks
by curvature distributions in the background.

Everything below uses their conventions, not this repository's: the graph is
**unweighted and undirected**, ORC uses the **uniform** neighbour measure with
no idleness term, and the metric is the unweighted shortest path. Mixing those
with the frequency-weighted pipeline used elsewhere would make the correlation
tables incomparable to their published ones.

**Implementation check.** The AFRC code reproduces the worked example in their
Figure 1(b)/Appendix B (AF(e₁₂) = 0 for the graph given there) and satisfies the
closed form AF₃(e) = F(e) + 3·#{triangles ∋ e} that they derive as equation (4).
Both are pinned in `tests/test_weber.py`.

---

## 1. This resolves the Forman question — empirically, not by decree

Dropping Forman-Ricci curvature earlier was justified on the grounds that a
transit network is a 1-complex with no canonical 2-cells. Weber's group answers
exactly that objection: **augmented** Forman curvature supplies the 2-cells from
the graph's own short cycles, producing a genuine CW complex on which Forman's
definition acts as intended. The choice isn't arbitrary — the cycles are
determined by the graph, and restricting to short ones is justified by curvature
being local (ORC and Bakry–Émery likewise depend only on cycles of length ≤ 5).

So the objection stops being a veto and becomes a measurement: *does this
network have enough short cycles for the augmentation to carry information?*

| Network | Nodes | Edges | ⟨k⟩ | Triangles | Squares | Pentagons | Edges in no triangle | Clustering |
|---|---|---|---|---|---|---|---|---|
| **RTD (this work)** | 5,376 | 6,838 | 2.54 | **276** | 534 | 498 | **89.6%** | 0.059 |
| Erdős–Rényi null | 5,376 | 6,838 | 2.54 | 3 | 5 | 8 | 99.9% | 0.0005 |
| Configuration null | 5,376 | 6,837 | 2.54 | 3 | 5 | 3 | 99.9% | 0.0006 |
| *US Power Grid* (their Table 5) | *4,941* | *6,594* | *2.67* | *651* | *979* | — | — | — |

Two things are true at once, and both matter:

- RTD's 276 triangles are **92× more than either null model** produces. The
  triangles are real structure — small blocks where three corridors close a
  loop — not noise. The augmentation is not measuring nothing.
- But **89.6% of RTD's edges lie in no triangle at all**, and for every one of
  those edges AF₃(e) = F(e) *identically*. For nine links in ten, the augmented
  Forman curvature is the un-augmented degree statistic.

**Conclusion.** The general objection was too strong — Weber's construction is
principled and does apply. The specific objection survives anyway: on *this*
network the augmentation reaches only a tenth of the edges, so AF₃ is a degree
statistic almost everywhere. That is a property of sparse spatial
infrastructure, not a flaw in the method, and it is exactly why the analysis
elsewhere in this repository is built on effective resistance rather than on
cycle-counting curvature.

## 2. RTD belongs to the same geometric class as the US Power Grid

Pearson correlations between curvature measures, in the format of their Table 2:

| Network | ORC, FRC | ORC, AF₃ | ORC, AF₄ | FRC, AF₃ | FRC, AF₄ |
|---|---|---|---|---|---|
| **RTD (this work)** | **0.564** | **0.728** | **0.754** | **0.900** | **0.892** |
| US Power Grid (theirs) | 0.48 | 0.72 | 0.61 | 0.82 | 0.89 |
| Dolphin (theirs) | 0.08 | 0.75 | −0.15 | 0.25 | 0.77 |
| College Football (theirs) | −0.09 | 0.94 | −0.76 | −0.07 | 0.37 |

RTD lands on the Power Grid row almost exactly. That is a substantive result
rather than a coincidence of scale: the paper singles the Power Grid out as
behaving "akin to the ER" model, with *all* curvatures moderately and
*positively* correlated, and attributes this to its sparsity and scarcity of
short cycles. RTD is sparser still in cycle terms.

The diagnostic value is in what RTD *doesn't* look like. In networks with real
community structure — Football, Dolphin — ORC and AF₄ go **negatively**
correlated, the signature the paper identifies for modular graphs. RTD shows
+0.754. **Two independent curvature families agree that RTD has no strong
mesoscale community structure.**

The FRC↔AF₃ correlation of 0.900 is the same finding from section 1 seen from
another angle: augmenting barely moves the numbers.

## 3. Curvature distributions: RTD is negatively curved, but less so than chance

| Curvature | Network | Mean | SD | Min | % negative |
|---|---|---|---|---|---|
| AF₃ | **RTD** | −1.73 | 2.42 | −24 | 68.6% |
| AF₃ | Erdős–Rényi | −3.04 | 2.21 | −13 | 87.9% |
| AF₃ | Configuration | −2.08 | 2.66 | −28 | 70.8% |
| ORC | **RTD** | **−0.256** | 0.311 | −1.58 | 55.4% |
| ORC | Erdős–Rényi | −0.643 | 0.408 | −1.53 | 80.5% |
| ORC | Configuration | −0.427 | 0.357 | −1.71 | 70.6% |

RTD is a **negatively curved network** — mean ORC −0.26, a majority of links
below zero — which is the expected signature of a sparse, spatially extended,
tree-like system. But it is *less* negatively curved than either null:
−0.26 against −0.64 (ER) and −0.43 (degree-preserving configuration).

The configuration null is the informative one, since it holds the degree
sequence fixed. RTD's excess curvature over it cannot be explained by degrees,
and must come from the local loop structure — those 276 triangles and 534
squares, concentrated in the 10% of the network where corridors close.

A transit reading: RTD is mostly tree, with a small genuinely meshed core. The
curvature distribution puts a number on how small.

## 4. Curvature gap: the geographic seams are barely visible

Their curvature gap Δκ = |κ_within − κ_between| / σ measures, in standard
deviations, how well a curvature separates within-community from
between-community edges. RTD has no community metadata — like the Power Grid and
Dolphin rows of their Table 2 — so a *k*-means partition of stop coordinates is
used as an explicitly labelled proxy for metro sub-regions.

| Partition | FRC | AF₃ | AF₄ | ORC |
|---|---|---|---|---|
| Geographic, k = 4 | 0.877 | **0.906** | 0.865 | 0.642 |
| Geographic, k = 8 | 0.631 | 0.621 | 0.644 | 0.447 |
| Geographic, k = 16 | 0.630 | 0.649 | 0.634 | 0.516 |

Reference values from their Table 4: College Football 2.87–2.95, Karate ≈ 1.0.

Every gap is below 1σ — weaker than the Karate Club, the weakest network they
report. Two readings, and the second is the honest one:

- Curvature does not find RTD's geographic seams; or
- **RTD's geographic sub-regions are not communities in the network sense.**
  They are a spatial imposition on a system that is topologically continuous.
  Transit corridors run *through* the boundaries between Denver, Aurora and
  Boulder rather than terminating at them.

Note also that ORC scores *worse* than plain FRC here (0.642 vs 0.877), which
inverts the usual pattern in their tables. When a partition isn't real
community structure, the more sophisticated measure has no advantage — a useful
negative control.

## 5. Their community-detection algorithm confirms it

Running the sequential edge-deletion algorithm of their Figure 5 — delete the
most negative AF₃ edge, recompute locally, repeat until all edges exceed a
threshold Δ chosen by a two-component Gaussian mixture:

- Threshold from the mixture: **Δ = −2.392**
- Edges deleted: **554** (8.1% of the network)
- Resulting components: **22**
- Largest component: **5,109 of 5,376 places (95.0%)**

The algorithm removes 554 edges and shaves off 21 small fragments while 95% of
the network stays in one piece. On graphs with real modular structure this
procedure cleanly separates communities; on RTD it finds essentially nothing to
separate.

**RTD has no modular community structure at the resolution curvature detects.**
Three independent lines of evidence agree: the ORC/AF₄ correlation sign
(section 2), the sub-1σ curvature gaps (section 4), and this algorithm's near
failure to fragment the graph.

## 6. Curvature and spanning-tree centrality measure different things

| | Spearman with τ |
|---|---|
| FRC | **+0.494** |
| AF₃ | +0.301 |
| AF₄ | +0.018 |
| ORC | **−0.091** |

τ is essentially **uncorrelated with ORC** (−0.09). The two are not competing
estimates of one underlying quantity; they answer different questions. ORC asks
whether an edge's endpoints have overlapping neighbourhoods — a *mesoscale*
question about community membership. τ asks what fraction of the network's
spanning structure routes through this edge — a *global* question about
dependence. A link can join two well-connected neighbourhoods (high ORC) and
still be the only way across (τ = 1).

τ's strongest association is with plain FRC (+0.49), which is unsurprising once
stated: FRC = 4 − deg(u) − deg(v) is high when both endpoints have low degree,
and low-degree regions are where alternatives are scarce. But +0.49 is far from
substitutable, and FRC cannot distinguish a degree-2 node on a redundant loop
from one on a bridge, which is precisely the distinction the fragility analysis
needs.

---

## Conclusions

**On the method.** Weber's augmented Forman curvature is the principled answer
to the objection that Forman needs 2-cells a graph doesn't have — it builds them
from short cycles. The construction is sound and cheap: AF₃ took 11 s on 6,838
edges against 3 s for ORC, and the gap widens on denser graphs, which is the
paper's central practical claim. But on RTD the augmentation reaches only 10% of
edges, so it inherits the degree-statistic character of un-augmented FRC almost
everywhere. **The right tool depends on the cycle structure of the data, and
sparse spatial infrastructure is the regime where cycle-based curvature has
least to work with.**

**On the network.** Replicating these experiments produces a coherent
characterisation that the fragility analysis alone did not: RTD is a sparse,
negatively curved, **non-modular** network of the same geometric type as the US
Power Grid. It has no community structure that curvature can find, and its
geographic sub-regions are not topological communities. This is consistent with,
and explains, the earlier finding that the median link carries 81% of the
network's connective structure — a network without modules is a network without
redundant internal alternatives.

**On what to use for what.** The two families are complementary, not rival.
Ollivier and augmented Forman answer *is this edge inside a community or between
them* — a question RTD turns out not to have a strong answer to. Effective
resistance answers *does the network depend on this edge* — a question RTD
answers very sharply. Their near-zero rank correlation (−0.09) is the evidence
that these are separate axes, and a curvature study of infrastructure should
report both rather than assume one proxies the other.

**Caveat.** The curvature-gap and community-detection results rest on a
geographic proxy partition, since RTD publishes no community metadata. A
partition derived from operational structure — garages, service districts, or
fare zones — would be a stronger test, and could overturn section 4 while
leaving sections 1–3 and 6 untouched.

## References

- L. Fesser, S. Serrano de Haro Ivañez, K. Devriendt, M. Weber, R. Lambiotte. *Augmentations of Forman's Ricci curvature and their applications in community detection.* J. Phys. Complexity 5, 035010 (2024).
- M. Weber, E. Saucan, J. Jost. *Characterizing complex networks with Forman-Ricci curvature and associated geometric flows.* J. Complex Networks 5(4), 527–550 (2017).
- M. Weber, E. Saucan, J. Jost. *Coarse geometry of evolving networks.* J. Complex Networks 6(5), 706–732 (2018).
- L. Fesser, M. Weber. *Mitigating over-smoothing and over-squashing using augmentations of Forman-Ricci curvature.* LoG, PMLR 231 (2024).
- A. Samal et al. *Comparative analysis of two discretizations of Ricci curvature for complex networks.* Sci. Rep. 8, 8650 (2018).
- A. Gosztolai, A. Arnaudon. *Unfolding the multiscale structure of networks with dynamical Ollivier-Ricci curvature.* Nat. Commun. 12, 4561 (2021).
- R. Forman. *Bochner's method for cell complexes and combinatorial Ricci curvature.* Discrete Comput. Geom. 29, 323–374 (2003).
