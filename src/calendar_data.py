"""Cache scheduled UTC starts independently of classifications."""

from datetime import date

import fastf1
import pandas as pd

from src.common import CACHE, CFG, RAW, save


def sync(end: int = date.today().year) -> None:
    fastf1.Cache.configure(cache_dir=str(CACHE))
    records = []
    for year in range(CFG["start"], end + 1):
        calendar = fastf1.get_event_schedule(
            year, backend="fastf1", include_testing=False
        )
        for _, event in calendar.iterrows():
            if event.RoundNumber < 1:
                continue
            row = {"event": f"{year}-{event.RoundNumber:02}"}
            for i in range(1, 6):
                key = {
                    "Race": "race_time",
                    "Qualifying": "q_time",
                    "Sprint": "sprint_time",
                    "Sprint Qualifying": "sprint_time" if year == 2021 else None,
                }.get(event[f"Session{i}"])
                if key:
                    row[key] = pd.to_datetime(event[f"Session{i}DateUtc"], utc=True)
            records.append(row)
    df = pd.DataFrame(records)
    if df.event.duplicated().any():
        raise ValueError("Duplicate round on calendar")
    save(df, RAW / "calendar.parquet")


if __name__ == "__main__":
    sync()
