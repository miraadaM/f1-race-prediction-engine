"""Collect event calendars and classifications via FastF1's Jolpica client."""

import argparse
import logging
import time
from datetime import date

import fastf1
import pandas as pd
from fastf1.ergast import Ergast
from fastf1.exceptions import RateLimitExceededError

from src.common import CACHE, CFG, RAW, save, setup

logger = logging.getLogger(__name__)


def stamp(item: dict) -> str | None:
    if item.get("date"):
        return item["date"] + "T" + item.get("time", "00:00:00Z")


def pages(
    client: Ergast, endpoint: str, year: int, round_no: int | None = None
) -> list:
    """Page by driver records. A page boundary can split a race."""
    rows = []
    for offset in range(0, 2000, 100):
        time.sleep(0.65)
        for attempt in range(5):
            try:
                page = getattr(client, "get_" + endpoint)(
                    season=year, round=round_no, limit=100, offset=offset
                )
                break
            except RateLimitExceededError:
                raise
            except Exception:
                if attempt == 4:
                    raise
                logger.warning("Retrying %s %s offset %s", year, endpoint, offset)
                time.sleep(6 * 2**attempt)
        rows.extend(page)
        if offset + 100 >= int(page.total_results):
            return rows
    raise ValueError("Unexpected page count")


def collect(
    year: int, round_no: int | None = None, refresh: bool = False
) -> pd.DataFrame:
    path = RAW / (
        f"sample-{year}-{round_no}.parquet" if round_no else f"{year}.parquet"
    )
    if path.exists() and year < date.today().year and not refresh:
        return pd.read_parquet(path)
    fastf1.Cache.configure(cache_dir=str(CACHE), force_renew=refresh)
    client = Ergast(result_type="raw", auto_cast=False)
    schedule = pages(client, "race_schedule", year, round_no)
    meta = {}
    for event in schedule:
        r = int(event["round"])
        meta[r] = {
            "event": f"{year}-{r:02}",
            "season": year,
            "round": r,
            "gp": event["raceName"],
            "circuit": event["Circuit"]["circuitId"],
            "race_time": stamp(event),
            "q_time": stamp(event.get("Qualifying", {})),
            "sprint_time": stamp(event.get("Sprint", {})),
        }
    rows = []
    for ep, key, kind in [
        ("qualifying_results", "QualifyingResults", "Q"),
        ("race_results", "Results", "R"),
        ("sprint_results", "SprintResults", "S"),
    ]:
        if kind == "S" and not any(d["sprint_time"] for d in meta.values()):
            continue
        for event in pages(client, ep, year, round_no):
            for row in event[key]:
                driver = row["Driver"]
                rows.append(
                    dict(
                        **meta[int(event["round"])],
                        kind=kind,
                        driver=driver["driverId"],
                        name=driver["givenName"] + " " + driver["familyName"],
                        number=int(row["number"]),
                        team=row["Constructor"]["constructorId"],
                        position=int(row["position"]),
                        points=float(row.get("points", "nan")),
                        status=row.get("status"),
                        grid=row.get("grid"),
                        q1=row.get("Q1"),
                        q2=row.get("Q2"),
                        q3=row.get("Q3"),
                    )
                )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    if frame.duplicated(["event", "kind", "driver"]).any() or frame.position.min() < 1:
        raise ValueError("Invalid classifications")
    if path.exists() and len(frame) < len(pd.read_parquet(path)) and not refresh:
        raise ValueError(
            "Refusing partial update, inspect source and refresh explicitly"
        )
    save(frame, path)
    logger.info("Saved %s: %s", path.name, frame.kind.value_counts().to_dict())
    return frame


if __name__ == "__main__":
    setup()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--start", type=int, default=CFG["start"])
    cli.add_argument("--end", type=int, default=date.today().year)
    cli.add_argument("--sample", action="store_true")
    cli.add_argument("--refresh", action="store_true")
    args = cli.parse_args()
    if args.sample:
        sample = collect(2024, 1, args.refresh)
        assert sample.groupby("kind").size().to_dict() == {"Q": 20, "R": 20}
        assert sample.query("position==1").driver.unique().tolist() == [
            "max_verstappen"
        ]
    else:
        failed = []
        for year in range(args.start, args.end + 1):
            try:
                collect(year, refresh=args.refresh)
            except RateLimitExceededError:
                raise
            except Exception:
                logger.exception("Year %s failed", year)
                failed.append(year)
        if failed:
            raise SystemExit(f"Retry seasons {failed}")
