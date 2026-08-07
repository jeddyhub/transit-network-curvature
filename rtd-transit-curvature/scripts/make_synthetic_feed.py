"""Generate a synthetic GTFS feed with known fragility structure.

Two uses. First, CI and offline development: the real RTD feed is a network
dependency and an 18 MB download, neither of which belongs in a test loop.
Second, and more usefully, this feed has *planted* fragility — a radial trunk
with a grid core and a set of single-route branches — so predictor performance
can be checked against a ground truth we constructed rather than one we merely
measured. If resistance curvature cannot find the planted branches here, no
result on RTD is worth reporting.

    python scripts/make_synthetic_feed.py --out data/synthetic
    rtd-curvature build --feed data/synthetic
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def make_feed(out: Path, n_grid: int = 7, n_branches: int = 8,
              branch_len: int = 5, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)

    lat0, lon0 = 39.7392, -104.9903  # downtown Denver, roughly
    dlat = 0.006
    dlon = 0.006 / math.cos(math.radians(lat0))

    stops, patterns = [], {}

    # Grid core: dense, redundant, should read as positively curved.
    grid = {}
    for i in range(n_grid):
        for j in range(n_grid):
            sid = f"G{i}_{j}"
            grid[(i, j)] = sid
            stops.append({
                "stop_id": sid, "stop_name": f"Core {i}-{j}",
                "stop_lat": lat0 + (i - n_grid / 2) * dlat,
                "stop_lon": lon0 + (j - n_grid / 2) * dlon,
                "parent_station": "",
            })
    for i in range(n_grid):
        patterns[f"H{i}"] = [grid[(i, j)] for j in range(n_grid)]
        patterns[f"V{i}"] = [grid[(j, i)] for j in range(n_grid)]

    # Branches: single-route spurs off the grid edge. Planted fragility.
    for b in range(n_branches):
        theta = 2 * math.pi * b / n_branches
        anchor = grid[(
            int(np.clip(n_grid / 2 + math.sin(theta) * n_grid / 2, 0, n_grid - 1)),
            int(np.clip(n_grid / 2 + math.cos(theta) * n_grid / 2, 0, n_grid - 1)),
        )]
        seq = [anchor]
        for k in range(1, branch_len + 1):
            sid = f"B{b}_{k}"
            seq.append(sid)
            stops.append({
                "stop_id": sid, "stop_name": f"Branch {b} stop {k}",
                "stop_lat": lat0 + math.sin(theta) * (n_grid / 2 + k) * dlat,
                "stop_lon": lon0 + math.cos(theta) * (n_grid / 2 + k) * dlon,
                "parent_station": "",
            })
        patterns[f"BR{b}"] = seq

    trips, stop_times = [], []
    for route_id, seq in patterns.items():
        n_trips = int(rng.integers(20, 60)) if route_id.startswith(("H", "V")) else int(
            rng.integers(6, 20)
        )
        for t in range(n_trips):
            trip_id = f"{route_id}_{t}"
            trips.append({"trip_id": trip_id, "route_id": route_id,
                          "service_id": "WEEKDAY", "direction_id": 0})
            start = 5 * 3600 + t * 900
            for k, sid in enumerate(seq):
                secs = start + k * 180
                clock = f"{secs // 3600:02d}:{(secs % 3600) // 60:02d}:{secs % 60:02d}"
                stop_times.append({"trip_id": trip_id, "stop_id": sid, "stop_sequence": k,
                                   "arrival_time": clock, "departure_time": clock})

    routes = pd.DataFrame([
        {"route_id": r, "route_short_name": r, "route_long_name": r,
         "route_type": 3 if not r.startswith("H") else 1}
        for r in patterns
    ])
    calendar = pd.DataFrame([{
        "service_id": "WEEKDAY", "monday": 1, "tuesday": 1, "wednesday": 1,
        "thursday": 1, "friday": 1, "saturday": 0, "sunday": 0,
        "start_date": 20260601, "end_date": 20261231,
    }])
    agency = pd.DataFrame([{
        "agency_id": "SYN", "agency_name": "Synthetic Transit",
        "agency_url": "https://example.org", "agency_timezone": "America/Denver",
    }])

    pd.DataFrame(stops).to_csv(out / "stops.txt", index=False)
    routes.to_csv(out / "routes.txt", index=False)
    pd.DataFrame(trips).to_csv(out / "trips.txt", index=False)
    pd.DataFrame(stop_times).to_csv(out / "stop_times.txt", index=False)
    calendar.to_csv(out / "calendar.txt", index=False)
    agency.to_csv(out / "agency.txt", index=False)

    print(
        f"Wrote synthetic feed to {out}\n"
        f"  {len(stops)} stops, {len(routes)} routes, {len(trips)} trips\n"
        f"  Planted fragility: {n_branches} single-route branches "
        f"(route IDs BR0..BR{n_branches - 1})"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--n-grid", type=int, default=7)
    ap.add_argument("--n-branches", type=int, default=8)
    ap.add_argument("--branch-len", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    make_feed(args.out, args.n_grid, args.n_branches, args.branch_len, args.seed)
