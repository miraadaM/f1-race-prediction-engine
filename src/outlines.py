"""Dashboard illustrations from a qualifying lap. These never enter the model."""

import json
import logging

import numpy as np
import pandas as pd

from src.common import DATA, setup
from src.preprocessing import read_many, utc
from src.sessions import fetch

logger = logging.getLogger(__name__)


def main() -> None:
    d = pd.read_parquet(DATA / "entries.parquet")
    sessions = read_many("sessions/*-sessions.parquet")
    if sessions.empty:
        return
    q = sessions[sessions.session_name.eq("Qualifying")].copy()
    q["start"] = utc(q.date_start)
    laps = read_many("sessions/*-laps-*.parquet")
    target = DATA / "outlines.json"
    shapes = json.loads(target.read_text()) if target.exists() else {}
    for row in (
        d[(d.qualifying == 1) & (d.season >= 2023)]
        .sort_values("race_time")
        .itertuples()
    ):
        if row.circuit in shapes:
            continue
        keys = q[
            (q.start < row.cutoff) & (q.start > row.cutoff - pd.Timedelta("4D"))
        ].session_key
        sub = laps[
            laps.session_key.isin(keys) & (laps.driver_number == row.number)
        ].dropna(subset=["lap_duration", "date_start"])
        if sub.empty:
            continue
        lap = sub.nsmallest(1, "lap_duration").iloc[0]
        start = pd.Timestamp(lap.date_start)
        end = start + pd.Timedelta(seconds=lap.lap_duration)
        if end >= row.cutoff:
            continue
        try:
            loc = fetch(
                "location",
                {"session_key": int(lap.session_key), "driver_number": row.number}
                | {"date>": start.isoformat(), "date<": end.isoformat()},
            )
            if len(loc) < 100:
                continue
            xy = loc[["x", "y"]].to_numpy(float, copy=True)
            xy[:, 1] *= -1
            xy -= xy.mean(axis=0)
            if (
                np.max(np.linalg.norm(np.diff(xy, axis=0), axis=1))
                > np.ptp(xy, axis=0).max() * 0.15
            ):
                continue
            _, _, axes = np.linalg.svd(xy, full_matrices=False)
            if np.linalg.det(axes) < 0:
                axes[1] *= -1
            xy = xy @ axes.T
            xy -= xy.min(axis=0)
            xy *= min(290 / xy[:, 0].max(), 120 / xy[:, 1].max())
            xy += [155, 69] - xy.max(axis=0) / 2
            shapes[row.circuit] = {
                "from": row.event,
                "points": " ".join(f"{x:.1f},{y:.1f}" for x, y in xy),
            }
            target.write_text(json.dumps(shapes))
            logger.info("%s %s %d", row.circuit, row.event, len(loc))
        except Exception:
            logger.exception("Could not trace %s", row.circuit)


if __name__ == "__main__":
    setup()
    main()
