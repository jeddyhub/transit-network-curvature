"""Download, cache, and normalize the RTD GTFS static feed.

GTFS is a zipped collection of CSVs. We only need a handful of tables, and the
one modelling decision that matters here is *which day of service* the network
represents. A transit graph is only well defined relative to a service day:
a stop pair joined by four Sunday trips and one joined by ninety weekday trips
are not the same edge.

Reference: https://gtfs.org/documentation/schedule/reference/
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

# Verified active as of 2026-08. RTD changed feed URLs in late 2025; if this
# 404s, check https://www.rtd-denver.com/open-records/open-spatial-information
RTD_GTFS_URL = "https://www.rtd-denver.com/files/gtfs/google_transit.zip"

REQUIRED_TABLES = ("stops", "routes", "trips", "stop_times")
OPTIONAL_TABLES = ("calendar", "calendar_dates", "transfers", "shapes", "agency")

# GTFS route_type codes (gtfs.org reference)
ROUTE_TYPE_NAMES = {
    0: "tram/light_rail",
    1: "subway",
    2: "rail",
    3: "bus",
    4: "ferry",
    5: "cable_tram",
    6: "aerial_lift",
    7: "funicular",
    11: "trolleybus",
    12: "monorail",
}


@dataclass
class GTFSFeed:
    """A parsed GTFS feed with the tables we care about."""

    stops: pd.DataFrame
    routes: pd.DataFrame
    trips: pd.DataFrame
    stop_times: pd.DataFrame
    calendar: pd.DataFrame | None = None
    calendar_dates: pd.DataFrame | None = None
    transfers: pd.DataFrame | None = None
    source: str = ""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"GTFSFeed(stops={len(self.stops)}, routes={len(self.routes)}, "
            f"trips={len(self.trips)}, stop_times={len(self.stop_times)})"
        )

    def route_type_summary(self) -> pd.Series:
        return (
            self.routes["route_type"]
            .map(ROUTE_TYPE_NAMES)
            .fillna("other")
            .value_counts()
        )

    def active_service_ids(
        self, day: date | None = None, allow_fallback: bool = True
    ) -> set[str]:
        """Service IDs running on ``day`` (default: next Wednesday in the feed).

        Handles both ``calendar.txt`` (weekly patterns with date ranges) and
        ``calendar_dates.txt`` (explicit add/remove exceptions). Feeds in the
        wild use either or both; RTD uses both.

        With ``allow_fallback``, a day with no active services falls back to
        every service ID so an analysis still runs. That fallback silently
        mixes weekday and weekend frequencies into the same edge weights, so it
        warns; pass ``allow_fallback=False`` to get the true (possibly empty)
        answer instead.
        """
        day = day or self._default_service_day()
        weekday_col = [
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        ][day.weekday()]
        stamp = int(day.strftime("%Y%m%d"))

        active: set[str] = set()
        if self.calendar is not None and not self.calendar.empty:
            cal = self.calendar
            mask = (
                (cal[weekday_col].astype(int) == 1)
                & (cal["start_date"].astype(int) <= stamp)
                & (cal["end_date"].astype(int) >= stamp)
            )
            active |= set(cal.loc[mask, "service_id"].astype(str))

        if self.calendar_dates is not None and not self.calendar_dates.empty:
            cd = self.calendar_dates
            today = cd[cd["date"].astype(int) == stamp]
            active |= set(
                today.loc[today["exception_type"].astype(int) == 1, "service_id"].astype(str)
            )
            active -= set(
                today.loc[today["exception_type"].astype(int) == 2, "service_id"].astype(str)
            )

        if not active and allow_fallback:
            log.warning(
                "No services active on %s; falling back to all service_ids. "
                "Edge frequencies will mix service days.",
                day,
            )
            active = set(self.trips["service_id"].astype(str))
        return active

    def _default_service_day(self) -> date:
        """Pick a mid-week day inside the feed's validity window."""
        candidates = []
        if self.calendar is not None and not self.calendar.empty:
            candidates = [
                datetime.strptime(str(int(d)), "%Y%m%d").date()
                for d in self.calendar["start_date"]
            ]
        start = max(candidates) if candidates else date.today()
        # Advance to the following Wednesday: representative full-service day.
        return start + pd.Timedelta(days=(2 - start.weekday()) % 7)

    def weekday_trips(self, day: date | None = None) -> pd.DataFrame:
        services = self.active_service_ids(day)
        return self.trips[self.trips["service_id"].astype(str).isin(services)].copy()


def load_feed(
    path_or_url: str | Path = RTD_GTFS_URL,
    cache_dir: str | Path = "data/raw",
    force_download: bool = False,
) -> GTFSFeed:
    """Load a GTFS feed from a URL, a local .zip, or an unzipped directory.

    Remote feeds are cached on disk so that an analysis run is reproducible
    against a fixed snapshot rather than whatever RTD published this morning.
    """
    path_or_url = str(path_or_url)

    if path_or_url.startswith(("http://", "https://")):
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / "google_transit.zip"
        if force_download or not cached.exists():
            log.info("Downloading GTFS feed from %s", path_or_url)
            resp = requests.get(path_or_url, timeout=120)
            resp.raise_for_status()
            cached.write_bytes(resp.content)
            log.info("Cached %.1f MB to %s", len(resp.content) / 1e6, cached)
        else:
            log.info("Using cached feed at %s", cached)
        return _read_zip(cached, source=path_or_url)

    p = Path(path_or_url)
    if p.is_dir():
        return _read_dir(p, source=str(p))
    return _read_zip(p, source=str(p))


def _read_zip(path: Path, source: str) -> GTFSFeed:
    tables: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(path) as zf:
        names = {Path(n).stem: n for n in zf.namelist() if n.endswith(".txt")}
        for table in REQUIRED_TABLES + OPTIONAL_TABLES:
            if table in names:
                with zf.open(names[table]) as fh:
                    tables[table] = pd.read_csv(
                        io.TextIOWrapper(fh, "utf-8-sig"), low_memory=False
                    )
    return _assemble(tables, source)


def _read_dir(path: Path, source: str) -> GTFSFeed:
    tables = {
        t: pd.read_csv(path / f"{t}.txt", low_memory=False)
        for t in REQUIRED_TABLES + OPTIONAL_TABLES
        if (path / f"{t}.txt").exists()
    }
    return _assemble(tables, source)


def _assemble(tables: dict[str, pd.DataFrame], source: str) -> GTFSFeed:
    missing = [t for t in REQUIRED_TABLES if t not in tables]
    if missing:
        raise ValueError(f"GTFS feed is missing required tables: {missing}")

    for name in ("stops", "trips", "stop_times", "routes"):
        df = tables[name]
        for col in ("stop_id", "trip_id", "route_id", "service_id", "parent_station"):
            if col in df.columns:
                df[col] = df[col].astype("string")

    st = tables["stop_times"].sort_values(["trip_id", "stop_sequence"])
    st["arrival_seconds"] = st["arrival_time"].map(_gtfs_time_to_seconds)
    st["departure_seconds"] = st["departure_time"].map(_gtfs_time_to_seconds)
    tables["stop_times"] = st

    return GTFSFeed(
        stops=tables["stops"],
        routes=tables["routes"],
        trips=tables["trips"],
        stop_times=tables["stop_times"],
        calendar=tables.get("calendar"),
        calendar_dates=tables.get("calendar_dates"),
        transfers=tables.get("transfers"),
        source=source,
    )


def _gtfs_time_to_seconds(value) -> float:
    """GTFS times may exceed 24:00:00 for trips crossing midnight."""
    if pd.isna(value):
        return float("nan")
    try:
        h, m, s = (int(x) for x in str(value).split(":"))
    except (ValueError, TypeError):
        return float("nan")
    return h * 3600 + m * 60 + s
