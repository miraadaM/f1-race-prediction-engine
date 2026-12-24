"""Optional OpenF1 archives. Keep race control separate from pre-start streams."""

import argparse
import logging
import time
from datetime import date

import pandas as pd
import requests

from src.common import RAW, save, setup

logger = logging.getLogger(__name__)

ARCHIVE = RAW / "sessions"
ARCHIVE.mkdir(exist_ok=True)
last_call = 0.0


def fetch(endpoint: str, params: dict) -> pd.DataFrame:
    global last_call
    for attempt in range(4):
        time.sleep(max(0, 2.15 - (time.monotonic() - last_call)))
        last_call = time.monotonic()
        try:
            response = requests.get(
                "https://api.openf1.org/v1/" + endpoint, params=params, timeout=50
            )
            if response.status_code == 404:
                return pd.DataFrame()
            response.raise_for_status()
            return pd.DataFrame(response.json())
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * 2**attempt)
    raise RuntimeError(endpoint)


def archive(year: int, refresh: bool = False) -> None:
    """Request bounded ranges, checkpoint individually and filter by session identity."""
    path = ARCHIVE / f"{year}-sessions.parquet"
    if refresh or not path.exists() or year == date.today().year:
        sessions = fetch("sessions", {"year": year})
        if sessions.empty:
            return
        save(sessions, path)
    sessions = pd.read_parquet(path)
    sessions = sessions[
        pd.to_datetime(sessions.date_end, utc=True, format="mixed")
        < pd.Timestamp.now(tz="UTC")
    ]
    sessions = sessions[
        ~sessions.get("is_cancelled", pd.Series(False, index=sessions.index)).fillna(
            False
        )
    ]
    for endpoint, size in [
        ("laps", 3),
        ("stints", 8),
        ("weather", 8),
        ("race_control", 8),
        ("overtakes", 8),
    ]:
        selected = sessions[
            sessions.session_name.eq("Race")
            if endpoint in ["race_control", "overtakes"]
            else sessions.session_name.str.match("Practice|Qualifying|Sprint")
        ]
        keys = selected.sort_values("date_start").meeting_key.unique()
        for start in range(0, len(keys), size):
            chunk = selected[selected.meeting_key.isin(keys[start : start + size])]
            ids = chunk.session_key
            dest = ARCHIVE / f"{year}-{endpoint}-{start}.parquet"
            if (
                dest.exists()
                and not refresh
                and (
                    year < date.today().year
                    or set(ids)
                    <= set(pd.read_parquet(dest, columns=["session_key"]).session_key)
                )
            ):
                continue
            try:
                params = {
                    "session_key>": int(ids.min() - 1),
                    "session_key<": int(ids.max() + 1),
                }
                if endpoint == "overtakes":
                    params = {
                        "meeting_key>": int(chunk.meeting_key.min() - 1),
                        "meeting_key<": int(chunk.meeting_key.max() + 1),
                    }
                frame = fetch(endpoint, params)
                if frame.empty:
                    logger.warning("Unavailable: %s", dest.name)
                    continue
                frame = frame[frame.session_key.isin(ids)].copy()
                frame = frame.drop(
                    columns=[c for c in frame if c.startswith("segments_")]
                )
                if len(frame):
                    save(frame, dest)
                    logger.info(
                        "%s: %d records, %d/%d sessions",
                        dest.name,
                        len(frame),
                        frame.session_key.nunique(),
                        len(ids),
                    )
            except requests.RequestException:
                logger.exception("Missing archive %s", dest.name)


if __name__ == "__main__":
    setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=2023)
    parser.add_argument("--end", type=int, default=date.today().year)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    for year in range(args.start, args.end + 1):
        archive(year, args.refresh)
