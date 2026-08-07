"""Generate notebooks/rtd_curvature_analysis.ipynb.

The notebook is generated rather than hand-edited so that its content stays in
one reviewable plain-text file and the JSON is always valid.

    python scripts/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

MD, CODE = "markdown", "code"

CELLS: list[tuple[str, str]] = [
(MD, r"""# Structural fragility in the Denver RTD transit network

### Spanning-tree centrality, discrete curvature, and who the analysis is about

This notebook reproduces every result in `docs/FINDINGS.md` and
`docs/WEBER_REPLICATION.md` from the raw GTFS feed.

**The question.** Which links does a transit network quietly depend on — and who
finds out when one fails?

**The instrument.** For every link, the probability that the network's
connectivity runs through it. By the Matrix-Tree theorem this is exactly
$\tau_e = w_e R_e$: link frequency times effective resistance across it.

**Runtime.** About 6 minutes end to end. The route-ablation sweep (§4) is the
slow step at ~4 minutes and is cached to `results/`.

---
## Contents

| § | | |
|---|---|---|
| 0 | Setup and data | |
| 1 | Building the graph | 7,574 stops → 5,376 places |
| 2 | Spanning-tree centrality | *the binary bridge test undercounts dependence 17-fold* |
| 3 | What does **not** predict criticality | *frequency and exclusivity both fail* |
| 4 | Ablation, and a tautology | *a negative result worth reporting* |
| 5 | The network has a clock | *30% of places have no service after 22:00* |
| 6 | Replicating Weber-group curvature experiments | *RTD is a near-twin of the US Power Grid* |
| 7 | Conclusions | |"""),

(MD, r"""## 0. Setup and data

The only input is RTD's public GTFS feed. `load_feed` accepts a URL, a `.zip`,
or an unzipped directory, and caches downloads so a run is reproducible against
a fixed snapshot rather than whatever RTD published this morning.

If you have no network access, `scripts/make_synthetic_feed.py` writes a small
feed with *planted* fragility that every cell below will run against."""),

(CODE, r"""import warnings, logging
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})

RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)

# Point FEED at a local zip, an unzipped dir, or leave as the live URL.
from rtd_curvature.gtfs import RTD_GTFS_URL
FEED = "data/raw/google_transit.zip" if Path("data/raw/google_transit.zip").exists() else RTD_GTFS_URL
print("feed:", FEED)"""),

(CODE, r"""from rtd_curvature.gtfs import load_feed

feed = load_feed(FEED)
print(feed)
print("\nroute types:"); print(feed.route_type_summary().to_string())
if feed.calendar is not None:
    print("\nservice calendar:"); print(feed.calendar.to_string(index=False))"""),

(MD, r"""RTD publishes six service IDs. A Wednesday activates `MT` + `WK`; a Friday
activates `FR` + `P_Fri` + `WK`. Pinning one service day matters, because a
transit graph is only well defined relative to one — a stop pair joined by four
Sunday trips and one joined by ninety weekday trips are not the same edge."""),

(CODE, r"""import datetime
SERVICE_DAY = datetime.date(2026, 6, 10)   # a Wednesday inside the feed window

for d in [SERVICE_DAY, SERVICE_DAY + datetime.timedelta(days=3),
          SERVICE_DAY + datetime.timedelta(days=4)]:
    sids = sorted(feed.active_service_ids(d, allow_fallback=False))
    print(f"{d} ({d:%a}): services={sids:} trips={len(feed.weekday_trips(d)):,}")"""),

(MD, r"""## 1. Building the graph

Three modelling choices matter more than anything downstream:

**Nodes are places, not stops.** A GTFS `stop_id` is infrastructure, not a
location: an intersection appears two or four times (one per direction), a rail
station once per platform. Left alone this produces thousands of degree-2
near-duplicates that dominate every structural statistic. We consolidate by
`parent_station`, then spatially (DBSCAN, haversine, 60 m).

**Edges are conductances.** Weight = trips per service day, so effective
resistance reads as *how hard is it to get from here to there, given both
redundancy and frequency*.

**A route's ablation removes only the links it alone serves.** Cutting the 15
does not delete Colfax Avenue."""),

(CODE, r"""from rtd_curvature.graph import build_stop_graph

G = build_stop_graph(feed, service_day=SERVICE_DAY, cluster_radius_m=60.0)

n, m = G.number_of_nodes(), G.number_of_edges()
print(f"places {n:,}   links {m:,}   link/place ratio {m/n:.3f}   mean degree {2*m/n:.2f}")
print(f"independent cycles (E-V+1) = {m-n+1:,}  ->  {(m-n+1)/m:.1%} of links are redundant capacity")"""),

(MD, r"""A spanning tree of this network needs $n-1$ links. RTD has only ~21% more than
that. **The network is very close to a tree** — which is the whole story in one
number, and everything below is an elaboration of it."""),

(MD, r"""## 2. Spanning-tree centrality $\tau$

Imagine every way of wiring the system into a minimal skeleton that still
connects every stop to every other — a spanning tree. Some links appear in
almost every skeleton; the network keeps needing them. Others appear in few,
because there is always another way round.

By the **Matrix-Tree theorem**, the probability that link $e$ appears in a
spanning tree drawn with probability proportional to its weight product is
exactly

$$\tau_e \;=\; w_e R_e$$

Three consequences follow immediately:

- $\tau \in (0, 1]$, and **$\tau = 1$ if and only if $e$ is a bridge**;
- **Foster's theorem**, $\sum_e \tau_e = n-1$, is just the statement that a
  spanning tree has $n-1$ edges — so redundancy is *conservative*: strengthening
  one corridor pushes dependence elsewhere;
- **Rayleigh monotonicity**: withdraw a link and every remaining $\tau$ weakly
  rises. Fragility compounds.

One more property shapes every interpretation below. $\tau$ is **scale
invariant**: scaling all frequencies by $c$ scales all resistances by $1/c$. A
system-wide 20% service cut does not move $\tau$ at all; *dropping a route*
does. $\tau$ measures structural dependence, not service level."""),

(CODE, r"""from rtd_curvature.resistance import spanning_tree_centrality, effective_resistance

R   = effective_resistance(G)              # one sparse LU factorization, reused
tau = spanning_tree_centrality(G, resistances=R)

print(f"Foster check:  sum(tau) = {sum(tau.values()):.6f}   n-1 = {n-1}")
assert abs(sum(tau.values()) - (n - 1)) < 1e-6"""),

(CODE, r"""t = pd.Series(tau)
bridges = {tuple(sorted(e, key=str)) for e in nx.bridges(G)}

print("TAU DISTRIBUTION")
for q in [.10, .25, .50, .75, .90, .99]:
    print(f"  p{int(q*100):>2} = {t.quantile(q):.3f}")
print(f"\n  true bridges (tau == 1):   {(t > 1-1e-9).sum():5,}  ({(t > 1-1e-9).mean():6.1%})")
print(f"  tau > 0.90:                {(t > .90).sum():5,}  ({(t > .90).mean():6.1%})")
print(f"  tau < 0.50 (redundant):    {(t < .50).sum():5,}  ({(t < .50).mean():6.1%})")
print(f"\n  nx.bridges() agrees with tau==1 exactly: {set(t[t > 1-1e-9].index) == bridges}")"""),

(MD, r"""### The central result

`nx.bridges` reports that ~1% of RTD is a single point of failure. $\tau$ says
**17% is *practically* a single point of failure**.

A link at $\tau = 0.94$ is not a bridge by the binary test — there is a
technical alternative path — but 94% of the network's connective structure
declines to use it, typically because the detour is so long no rider would treat
it as an alternative. $\tau$ is the **continuous relaxation of bridge-ness**, and
it degrades gracefully exactly where the combinatorial predicate falls off a
cliff."""),

(CODE, r"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

axes[0].hist(t, bins=80, color="#3b6ea5", edgecolor="white", linewidth=.3)
axes[0].axvline(t.median(), color="k", ls="--", lw=1, label=f"median {t.median():.3f}")
axes[0].axvline(.90, color="crimson", ls=":", lw=1.4, label=f"tau=0.90 ({(t>.9).mean():.1%} above)")
axes[0].set(xlabel="spanning-tree centrality", ylabel="links",
            title=f"RTD link dependence (n={m:,})"); axes[0].legend()

axes[1].bar(["nx.bridges\n(tau = 1)", "tau > 0.90"], [(t > 1-1e-9).sum(), (t > .90).sum()],
            color=["#b0b0b0", "#c94f4f"])
axes[1].set(ylabel="links", title="The binary test undercounts dependence 17-fold")
for i, v in enumerate([(t > 1-1e-9).sum(), (t > .90).sum()]):
    axes[1].text(i, v, f" {v:,}", ha="center", va="bottom")
plt.tight_layout(); plt.show()"""),

(CODE, r"""from rtd_curvature.curvature import curvature_table
edges = curvature_table(G)
edges.to_csv(RESULTS / "edge_curvature.csv", index=False)

cols = ["u_name", "v_name", "spanning_tree_centrality", "trips", "n_routes"]
print("Links the network most depends on:")
edges.nlargest(12, "spanning_tree_centrality")[cols].to_string(index=False)"""),

(CODE, r"""from rtd_curvature import plotting
ax = plotting.plot_curvature_map(G, tau, symmetric=False, cmap="inferno_r", linewidth=.9,
        title="RTD: spanning-tree centrality. Dark = the network depends on this link")
plt.tight_layout(); plt.show()"""),

(MD, r"""## 3. What does *not* predict criticality

Two intuitions fail, and both failures are useful."""),

(CODE, r"""rho_f, _ = spearmanr(edges.trips, edges.spanning_tree_centrality)
excl = (edges.n_routes == 1).astype(int)
rho_e, _ = spearmanr(excl, edges.spanning_tree_centrality)

print(f"Spearman(daily trips,  tau) = {rho_f:+.3f}   <- frequency does not buy resilience")
print(f"Spearman(single-route, tau) = {rho_e:+.3f}   <- exclusivity does not predict criticality")
print(f"\n  mean tau | exclusive link = {edges.spanning_tree_centrality[excl==1].mean():.3f}")
print(f"  mean tau | shared link    = {edges.spanning_tree_centrality[excl==0].mean():.3f}")

hi = edges[edges.spanning_tree_centrality > 0.99]
print(f"\nOf the {len(hi)} most critical links, {(hi.n_routes>1).sum()} are served by MULTIPLE routes,")
print(f"and {(hi.trips>100).sum()} carry more than 100 trips/day.")"""),

(MD, r"""**Frequency and redundancy are independent axes.** Lone Tree City Center ↔ Sky
Ridge runs 259 trips a day and is still a hard bridge. An agency reading
"high-frequency corridor" as "resilient corridor" is reading the wrong variable.

**Redundancy in *service* is not redundancy in *structure*.** The most critical
links served by multiple routes are corridors where routes run *parallel* —
adding frequency but no alternative path. This is the link-level result that no
trivial count reproduces, and it is where the spectral method earns its keep."""),

(CODE, r"""fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].scatter(edges.trips, edges.spanning_tree_centrality, s=3, alpha=.12, color="#3b6ea5")
axes[0].set(xscale="log", xlabel="daily trips (log)", ylabel="tau",
            title=f"Frequency vs dependence  (rho = {rho_f:+.2f})")
axes[1].boxplot([edges.spanning_tree_centrality[excl==1], edges.spanning_tree_centrality[excl==0]],
                labels=["single-route", "multi-route"])
axes[1].set(ylabel="tau", title=f"Exclusivity vs dependence  (rho = {rho_e:+.2f})")
plt.tight_layout(); plt.show()"""),

(MD, r"""## 4. Ablation, and a tautology

$\tau$ is a *prediction*. The ground truth is brute force: remove each route's
exclusive links, recompute connectivity, rank by damage.

**The damage metric needs care.** Mean effective resistance over *surviving*
pairs is the natural-looking choice and is actively misleading — amputating a
branch deletes the badly-connected pairs from the average, so the survivor mean
*improves*. We use mean of $1/R$ with severed pairs counted as zero, which is
monotone under edge removal by Rayleigh's law. A regression test pins the naive
metric's non-monotonicity.

**"Most fragile" is a values question.** *Fragmentation* (who loses service) and
*efficiency* (average accessibility) are both defensible and rank routes
differently, so the objective is an explicit parameter, never a silent default."""),

(CODE, r"""from rtd_curvature.fragility import fragility_table

CACHE = RESULTS / "fragility_route.csv"
if CACHE.exists():
    truth = pd.read_csv(CACHE, dtype={"target": str})
    print(f"loaded cached ablation ({len(truth)} routes)")
else:
    truth = fragility_table(G, mode="route", n_pairs=3000, compute_lambda2=False)  # ~4 min
    truth.to_csv(CACHE, index=False)

truth.head(10)[["label", "edges_removed", "disconnected_fraction",
                "efficiency_drop", "fragility_score"]]"""),

(CODE, r"""from rtd_curvature.evaluate import route_predictors, evaluate_predictors

preds = route_predictors(G, betweenness_k=500)
preds.to_csv(RESULTS / "route_predictors.csv", index=False)

merged = truth.merge(preds, on="target")
print("Is the fragmentation objective tautological?")
print(f"  Spearman(exclusive edge count, stops stranded) = "
      f"{spearmanr(merged.exclusive_edges, merged.disconnected_fraction)[0]:+.3f}")"""),

(MD, r"""### A negative result worth reporting

Removing a route strands stops in near-exact proportion to how many links only
it serves. **That is arithmetic, not geometry.** Against this objective $\tau$
*loses* to counting. An earlier version of this analysis would have reported its
0.85 as a success; it is better read as evidence the objective was poorly chosen.

Against the non-tautological objective — accessibility degradation across the
whole network — the picture changes."""),

(CODE, r"""scores = evaluate_predictors(truth, preds, truth_col="efficiency_drop", k=15)
scores = scores[~scores.predictor.str.contains("ollivier")]
scores.to_csv(RESULTS / "evaluation_efficiency.csv", index=False)
scores.head(8)[["predictor", "spearman_rho", "precision_at_15", "auc_severe"]]"""),

(CODE, r"""import time
t0 = time.perf_counter(); spanning_tree_centrality(G); tau_s = time.perf_counter() - t0
print(f"tau over all {m:,} links:        {tau_s:6.2f} s")
print(f"full ablation sweep ({len(truth)} routes): ~218 s   ->  ~{218/tau_s:.0f}x more expensive")
print("\nand the sweep must be redone every runboard; tau is one factorization.")"""),

(MD, r"""$\tau$ leads, and **edge betweenness — the standard tool in transportation
practice — trails badly**. But $\tau$'s margin over naive counting is thin. The
honest summary: at the *route* level spectral methods barely beat counting; at
the *link* level (§3) they measure something counting cannot see at all. **Lead
with the link-level question.**"""),

(MD, r"""## 5. The network has a clock

Two assumptions are buried in everything above, and both are social claims
disguised as technical defaults.

**The network has no clock.** Aggregating a service day into one graph makes a
corridor with six routes at 08:00 and one at 23:00 look like a single robust
place. It is not. Redundancy is not a property of a place; it is a property of a
place *at a time*.

**Everyone's trip counts the same.** `sample_node_pairs` draws stop pairs
uniformly — a view from nowhere. It is the direct cause of the efficiency
objective discounting peripheral limbs: few sampled trips touch them, so
stranding them barely moves the average.

Neither default is wrong. Both are choices, and the finding that matters is
usually not a metric's value under one set of assumptions but *how much the
ranking moves* when you change whose trips count."""),

(CODE, r"""from rtd_curvature.timeslice import build_time_slices, temporal_dependence_table, places_lost_after

slices = build_time_slices(feed, service_day=SERVICE_DAY)
temporal = temporal_dependence_table(slices)
temporal.to_csv(RESULTS / "temporal_dependence.csv", index=False)

lost = places_lost_after(slices, "night")
print(f"Places with NO service after 22:00: {len(lost):,} "
      f"({len(lost)/temporal.n_places.max():.0%} of the network)\n")
temporal[["label", "n_places", "n_links", "n_components",
          "bridge_share", "near_bridge_share", "mean_tau"]]"""),

(CODE, r"""fig, ax = plt.subplots(figsize=(7.5, 4)); ax2 = ax.twinx()
ax.bar(temporal.window, temporal.n_places, color="#c9d6e4")
ax.set_ylabel("places with service"); ax.grid(False)
ax2.plot(temporal.window, temporal.near_bridge_share * 100, "o-", color="crimson", lw=2)
ax2.set_ylabel("% links with tau > 0.9", color="crimson"); ax2.grid(False)
ax.set_title("As service thins, what remains gets more fragile")
plt.tight_layout(); plt.show()"""),

(MD, r"""Nearly a third of RTD's places have no service at all after 22:00, and what
remains is measurably more fragile — near-bridge share rises from ~18% to ~27%,
and the network stops being connected at all from 19:00 onward.

The riders inside that difference are disproportionately those with least
control over when they travel: shift workers in hospitals, hotels, cleaning and
food service. A day-aggregated analysis averages their network into everyone
else's and reports one number.

This is the least mathematical output in the project and probably the most
actionable. `weighted_pair_sample` accepts any per-node weight, so census
measures — population, jobs, **zero-vehicle households** — drop straight in;
that last is the weighting under which the efficiency and fragmentation
objectives are most likely to converge, because it removes the tacit assumption
that a stranded rider can drive."""),

(MD, r"""## 6. Replicating Weber-group curvature experiments

Following Fesser, Serrano de Haro Ivañez, Devriendt, **Weber** and Lambiotte,
*Augmentations of Forman's Ricci curvature and their applications in community
detection* (J. Phys. Complexity **5**, 035010, 2024).

Conventions here are **theirs, not this repository's**: unweighted graph, ORC
with the *uniform* neighbour measure and no idleness, unweighted shortest-path
metric. Mixing those with the frequency-weighted pipeline would make the
correlation tables incomparable to their published ones.

### Does Forman-Ricci curvature belong on a transit network at all?

Plain Forman needs a CW complex. A transit network is a 1-complex with no
canonical 2-cells, and restricted there augmented Forman collapses to
$4 - \deg(u) - \deg(v)$ — a degree statistic in geometric vocabulary.

Weber's group answers this properly: **supply** the 2-cells from the graph's own
short cycles. That is principled — the cycles are determined by the graph, and
restricting to short ones is justified by curvature being local. So the
objection stops being a veto and becomes a measurement."""),

(CODE, r"""from rtd_curvature.weber import cycle_census, null_models

U = nx.Graph(); U.add_nodes_from(G.nodes(data=True)); U.add_edges_from(G.edges())

rows = [{"network": "RTD", **cycle_census(U, 5)}]
for name, H in null_models(U, seed=0).items():
    rows.append({"network": name, **cycle_census(H, 5)})
census = pd.DataFrame(rows)[["network", "n_nodes", "n_edges", "cycles_3", "cycles_4",
                             "frac_edges_in_no_triangle", "global_clustering"]]
census.to_csv(RESULTS / "weber_cycle_census.csv", index=False)
census"""),

(MD, r"""**Two things are true at once, and both matter.**

RTD's triangles are **~92× more than either null produces** — real structure,
not noise. But **~90% of RTD's edges lie in no triangle at all**, and for every
one of those AF₃(e) = F(e) *identically*. For nine links in ten, the augmented
Forman curvature *is* the un-augmented degree statistic.

The general objection was too strong; the specific one survives anyway. This is
a property of sparse spatial infrastructure, not a flaw in the method — and it
is exactly why the rest of this project is built on effective resistance rather
than cycle-counting curvature."""),

(CODE, r"""from rtd_curvature.weber import (forman_ricci, augmented_forman,
                                  ollivier_uniform, curvature_correlation_table)

curv = {"FRC": forman_ricci(U), "AF3": augmented_forman(U, 3),
        "AF4": augmented_forman(U, 4), "ORC": ollivier_uniform(U)}   # ~25 s

corr = curvature_correlation_table(curv)
corr.to_csv(RESULTS / "weber_correlations.csv", index=False)
print("Pearson correlations, in the format of their Table 2:\n")
print(corr.to_string(index=False))
print("\nTheir US Power Grid row:  ORC,FRC 0.48 | ORC,AF3 0.72 | ORC,AF4 0.61 | FRC,AF3 0.82")
print("Their College Football:   ORC,FRC -0.09 | ORC,AF3 0.94 | ORC,AF4 -0.76 (modular signature)")"""),

(MD, r"""**RTD lands on the US Power Grid row almost exactly** — their Table 5 lists it
at 4,941 nodes / 6,594 edges against RTD's 5,376 / 6,838. The paper singles the
Power Grid out as behaving "akin to the ER" model, with all curvatures
moderately and *positively* correlated, attributing this to sparsity and
scarcity of short cycles.

The diagnostic value is in what RTD *doesn't* look like. In networks with real
community structure, ORC and AF₄ go **negatively** correlated. RTD shows a
strong positive. **Two independent curvature families agree that RTD has no
mesoscale community structure.**"""),

(CODE, r"""fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
nulls = null_models(U, seed=0)
axes[0].hist(list(curv["AF3"].values()), bins=60, density=True, alpha=.75,
             label="RTD", color="#3b6ea5")
axes[0].hist(list(augmented_forman(nulls["configuration"], 3).values()), bins=60,
             density=True, alpha=.55, label="configuration null", color="#c94f4f")
axes[0].set(title="Augmented Forman-Ricci (AF3)", xlabel="curvature", ylabel="density")
axes[0].axvline(0, color="k", lw=.8, ls="--"); axes[0].legend()

axes[1].scatter(list(curv["AF3"].values()), [curv["ORC"][k] for k in curv["AF3"]],
                s=4, alpha=.15, color="#3b6ea5")
axes[1].set(xlabel="AF3", ylabel="ORC", title="AF3 vs ORC")
plt.tight_layout(); plt.show()

orc = np.array(list(curv["ORC"].values()))
print(f"mean ORC = {orc.mean():+.3f}   ({(orc<0).mean():.1%} of links negatively curved)")"""),

(MD, r"""RTD is a **negatively curved network** — the signature of a sparse, spatially
extended, tree-like system — but *less* negatively curved than either null. The
configuration null holds the degree sequence fixed, so RTD's excess cannot be
explained by degrees; it comes from the local loop structure concentrated in the
~10% of the network where corridors close.

### Curvature gap and community detection

Their gap $\Delta\kappa = |\kappa_{\text{within}} - \kappa_{\text{between}}|/\sigma$
measures how well a curvature separates within- from between-community edges.
RTD publishes no community metadata, so a *k*-means partition of stop
coordinates stands in as an explicitly labelled **proxy** for metro sub-regions."""),

(CODE, r"""from sklearn.cluster import KMeans
from rtd_curvature.weber import curvature_gap, afrc_communities, afrc_threshold

nodes = list(U.nodes)
XY = np.array([[U.nodes[x]["lat"], U.nodes[x]["lon"]] for x in nodes])
rows = []
for k in [4, 8, 16]:
    part = dict(zip(nodes, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(XY)))
    rows.append({"k": k, **{nm: round(curvature_gap(c, part), 3) for nm, c in curv.items()}})
gaps = pd.DataFrame(rows); gaps.to_csv(RESULTS / "weber_curvature_gap.csv", index=False)
print(gaps.to_string(index=False))
print("\nTheir Table 4 reference: College Football 2.87-2.95 | Karate ~1.0")"""),

(CODE, r"""thr = afrc_threshold(np.array(list(curv["AF3"].values()), float))
labels, removed = afrc_communities(U, max_cycle=3, threshold=thr, max_deletions=4000)
sizes = pd.Series(list(labels.values())).value_counts()
print(f"Gaussian-mixture threshold  Delta = {thr:.3f}")
print(f"edges deleted: {len(removed):,}  ->  {sizes.size} components, "
      f"largest holds {sizes.iloc[0]:,} of {U.number_of_nodes():,} places "
      f"({sizes.iloc[0]/U.number_of_nodes():.1%})")"""),

(MD, r"""Every gap is **below 1σ** — weaker than the Karate Club, the weakest network
they report — and their edge-deletion algorithm removes hundreds of edges while
leaving ~95% of the network in one piece.

Two readings; the second is the honest one:

- curvature fails to find RTD's geographic seams, **or**
- **RTD's geographic sub-regions are not communities in the network sense.**
  They are a spatial imposition on a topologically continuous system. Corridors
  run *through* the boundaries between Denver, Aurora and Boulder rather than
  terminating at them.

Note ORC scores *worse* than plain FRC here, inverting the usual pattern — a
useful negative control: when a partition isn't real community structure, the
more sophisticated measure has no advantage."""),

(CODE, r"""keys = [k for k in tau if k in curv["AF3"]]
tv = np.array([tau[k] for k in keys])
print("Weber curvatures vs spanning-tree centrality:")
for nm, c in curv.items():
    print(f"  Spearman(tau, {nm}) = {spearmanr(tv, [c[k] for k in keys])[0]:+.3f}")"""),

(MD, r"""### The result to put in a talk

$\tau$ is **essentially uncorrelated with ORC**. The two are not competing
estimates of one quantity — they answer different questions.

- **ORC** asks whether an edge's endpoints have overlapping neighbourhoods — a
  *mesoscale* question about community membership.
- **$\tau$** asks what fraction of the network's spanning structure routes
  through this edge — a *global* question about dependence.

A link can join two well-connected neighbourhoods (high ORC) and still be the
only way across ($\tau = 1$). $\tau$'s strongest association is with plain FRC,
which makes sense — $F = 4-\deg(u)-\deg(v)$ is high when both endpoints have low
degree — but FRC cannot distinguish a degree-2 node on a redundant loop from one
on a bridge, which is precisely the distinction fragility needs."""),

(MD, r"""## 7. Conclusions

**On the network.** RTD is a sparse, negatively curved, **non-modular** network
of the same geometric type as the US Power Grid. The median link carries ~81% of
the network's connective structure; the standard binary bridge test misses most
of that dependence; neither frequency nor single-route service predicts it. Near
a third of its places have no service after 22:00, and what remains is
measurably more fragile.

**On method.** Three findings generalise beyond Denver:

1. **$\tau = w_e R_e$ is the right resistance-derived fragility measure** — a
   continuous relaxation of bridge-ness, exact by Matrix-Tree, one factorization
   for the whole network. Resistance *curvature* $\kappa$ is not: it marks dense
   hubs, not bottlenecks.
2. **Conditioning on survivors inverts damage metrics.** Any ablation study
   averaging over surviving pairs will rank the most destructive ablations as
   the most benign. Use a monotone metric.
3. **Curvature and dependence are separate axes** (Spearman ≈ 0). An
   infrastructure study should report both rather than assume one proxies the
   other.

**On what this cannot say.** $\tau$ is topological: nothing about capacity,
crowding, reliability, or fare, and invariant to uniform service level.
Scheduled service is not realised service — delays and detours need GTFS-RT.
Every pair sample here is uniform, which is a choice, not a neutral default. The
curvature-gap and community-detection results rest on a geographic proxy
partition; a partition from operational structure (garages, service districts,
fare zones) would be a stronger test and could overturn §6's community
conclusion while leaving the cycle census, correlations and the $\tau \perp$ ORC
result untouched.

---

*Full write-ups: [`docs/FINDINGS.md`](../docs/FINDINGS.md) ·
[`docs/METHODS.md`](../docs/METHODS.md) ·
[`docs/WEBER_REPLICATION.md`](../docs/WEBER_REPLICATION.md)*"""),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.split("\n")
        source = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        if kind == MD:
            cells.append({"cell_type": "markdown", "metadata": {}, "source": source})
        else:
            cells.append({"cell_type": "code", "execution_count": None,
                          "metadata": {}, "outputs": [], "source": source})
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = Path("notebooks/rtd_curvature_analysis.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=1))
    nb = json.loads(out.read_text())
    print(f"Wrote {out}: {len(nb['cells'])} cells "
          f"({sum(c['cell_type']=='code' for c in nb['cells'])} code, "
          f"{sum(c['cell_type']=='markdown' for c in nb['cells'])} markdown)")
