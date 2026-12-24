"""Build one row per qualifier, with independent race labels and pre-start evidence."""

import logging

import numpy as np
import pandas as pd

from src.common import DATA, RAW, REPORT, save, setup

logger = logging.getLogger(__name__)


def read_many(pattern: str) -> pd.DataFrame:
    files = sorted(RAW.glob(pattern))
    return (
        pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        if files
        else pd.DataFrame()
    )


def utc(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True, format="mixed")


def pace(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Normalize within session to reduce between-track and track evolution effects."""
    keys = ["session_key", "driver_number"]
    laps = laps[~laps.is_pit_out_lap & laps.lap_duration.between(35, 240)].copy()
    laps = laps[
        laps.lap_duration <= 1.12 * laps.groupby(keys).lap_duration.transform("min")
    ].copy()
    laps["speed"] = laps.st_speed.where(laps.st_speed.between(90, 400))
    for i in (1, 2, 3):
        sec = laps[f"duration_sector_{i}"]
        laps[f"s{i}"] = sec / session_best(sec.where(sec > 5), laps.session_key) - 1
    summary = (
        laps.groupby(keys)
        .agg(
            best=("lap_duration", "min"),
            spread=("lap_duration", "std"),
            trap=("speed", "max"),
            sector1=("s1", "min"),
            sector2=("s2", "min"),
            sector3=("s3", "min"),
        )
        .reset_index()
    )
    summary["gap"] = summary.best / session_best(summary.best, summary.session_key) - 1
    summary["spread"] /= summary.best
    if not stints.empty:
        runs = laps.merge(
            stints[keys + ["lap_start", "lap_end", "stint_number", "compound"]], on=keys
        )
        runs = runs[
            runs.lap_number.between(runs.lap_start, runs.lap_end)
            & runs.compound.isin(["SOFT", "MEDIUM", "HARD"])
        ].copy()
        groups = keys + ["stint_number"]
        runs = runs[runs.groupby(groups).lap_number.transform("nunique") >= 6].copy()
        runs["x"] = runs.lap_number - runs.groupby(groups).lap_number.transform("mean")
        runs["xy"] = runs.x * runs.lap_duration
        runs["xx"] = runs.x**2
        agg = (
            runs.groupby(groups)
            .agg(
                xy=("xy", "sum"),
                xx=("xx", "sum"),
                median=("lap_duration", "median"),
                compound=("compound", "first"),
            )
            .reset_index()
        )
        agg["slope"] = agg.xy / agg.xx
        peers = agg.groupby(["session_key", "compound"])
        agg["long_gap"] = (agg["median"] / peers["median"].transform("min") - 1).where(
            peers.driver_number.transform("nunique") >= 3
        )
        summary = summary.merge(
            agg.groupby(keys)[["slope", "long_gap"]].median(), on=keys, how="left"
        )
    return summary


def session_best(values: pd.Series, session: pd.Series) -> pd.Series:
    return values.groupby(session).transform("min")


def enrich(base: pd.DataFrame) -> pd.DataFrame:
    sessions = read_many("sessions/*-sessions.parquet")
    if sessions.empty:
        return base
    sessions["start"] = utc(sessions.date_start)
    sessions["end"] = utc(sessions.date_end)
    races = sessions[sessions.session_name.eq("Race")][
        ["meeting_key", "start"]
    ].sort_values("start")
    calendar = (
        base[["event", "race_time", "cutoff"]]
        .drop_duplicates()
        .sort_values("race_time")
    )
    meetings = pd.merge_asof(
        calendar,
        races,
        left_on="race_time",
        right_on="start",
        direction="nearest",
        tolerance=pd.Timedelta("12h"),
    ).dropna()
    link = sessions.merge(
        meetings[["event", "meeting_key", "cutoff"]], on="meeting_key"
    )
    pre = link[
        link.session_name.str.match("Practice|Qualifying|Sprint")
        & (link.end < link.cutoff)
    ]
    session_info = pre[["session_key", "event", "session_name", "cutoff", "end"]]
    laps = read_many("sessions/*-laps-*.parquet")
    if not laps.empty:
        laps = laps.merge(session_info, on="session_key", validate="many_to_one")
        laps = laps[
            utc(laps.date_start) + pd.to_timedelta(laps.lap_duration, unit="s")
            < laps.cutoff
        ]
        summary = pace(laps, read_many("sessions/*-stints-*.parquet")).merge(
            session_info, on="session_key"
        )
        for label, kind in [
            ("fp", "Practice"),
            ("qual", "Qualifying"),
            ("sprint", "Sprint"),
        ]:
            sub = summary[summary.session_name.str.startswith(kind)]
            cols = [
                "best",
                "gap",
                "spread",
                "trap",
                "sector1",
                "sector2",
                "sector3",
                "long_gap",
                "slope",
            ]
            med = (
                sub.groupby(["event", "driver_number"])[sub.columns.intersection(cols)]
                .median()
                .add_prefix(label + "_")
                .reset_index()
            )
            med = med.rename(columns={"driver_number": "number"})
            base = base.merge(
                med, on=["event", "number"], how="left", validate="many_to_one"
            )
    weather = read_many("sessions/*-weather-*.parquet")
    if not weather.empty:
        weather = weather.merge(session_info, on="session_key")
        weather["weather_at"] = utc(weather.date)
        weather = weather[weather.weather_at < weather.cutoff].sort_values("weather_at")
        last = weather.drop_duplicates("event", keep="last")
        base = base.merge(
            last[
                [
                    "event",
                    "air_temperature",
                    "track_temperature",
                    "humidity",
                    "rainfall",
                    "weather_at",
                ]
            ],
            on="event",
            how="left",
        )
    messages = read_many("sessions/*-race_control-*.parquet")
    if not messages.empty:
        race = messages.merge(
            link[link.session_name.eq("Race")][["session_key", "event"]],
            on="session_key",
        )
        deployed = (
            race.message.str.fullmatch("SAFETY CAR DEPLOYED", na=False)
            .groupby(race.event)
            .max()
        )
        base["sc_label"] = base.event.map(deployed).astype(float)
    return base


def build(raw: pd.DataFrame, extra: bool = True) -> pd.DataFrame:
    if raw.empty or raw.duplicated(["event", "kind", "driver"]).any():
        raise ValueError("Missing data or duplicate entrant")
    raw = raw.copy()
    for col in ["race_time", "q_time", "sprint_time"]:
        raw[col] = utc(raw[col])
    calendar = RAW / "calendar.parquet"
    if calendar.exists():
        times = pd.read_parquet(calendar).set_index("event")
        for col in ["race_time", "q_time", "sprint_time"]:
            raw[col] = raw.event.map(times[col]).fillna(raw[col])
    raw["cutoff"] = raw.race_time - pd.Timedelta("5min")
    keys = ["event", "driver"]
    q = (
        raw[raw.kind == "Q"]
        .drop(columns=["status", "points", "grid", "kind"])
        .rename(columns={"position": "qualifying"})
    )
    q = q[q.q_time.notna() & (q.q_time < q.cutoff)].copy()
    if q.empty:
        raise ValueError("No qualifying field with verified schedule")
    for col in ["q1", "q2", "q3"]:
        q[col] = pd.to_timedelta(
            "00:" + q[col].astype("string"), errors="coerce"
        ).dt.total_seconds()
    q["best_q"] = q[["q1", "q2", "q3"]].min(axis=1)
    pole = q[q.qualifying == 1].set_index("event")
    q["pole_gap"] = q.best_q / q.event.map(pole.q3.fillna(pole.best_q)) - 1
    q["q1_gap"] = q.q1 / q.groupby("event").q1.transform("min") - 1
    s = raw[(raw.kind == "S") & (raw.sprint_time < raw.cutoff)]
    q = q.merge(
        s[keys + ["position", "points"]].rename(
            columns={"position": "sprint_pos", "points": "sprint_points"}
        ),
        on=keys,
        how="left",
        validate="one_to_one",
    )
    results = raw[raw.kind == "R"][
        keys + ["position", "points", "status", "grid"]
    ].rename(columns={"position": "finish"})
    results["dnf"] = (
        ~results.status.str.match(r"Finished|Lapped|\+\d+ Lap", na=False)
    ).astype(float)
    results["grid"] = pd.to_numeric(results.grid, errors="coerce")
    base = q.merge(results, on=keys, how="left", validate="one_to_one")
    team_scores = (
        raw[raw.kind == "R"]
        .groupby(["event", "team"])
        .points.sum()
        .rename("team_gp_label")
    )
    base = base.join(team_scores, on=["event", "team"])
    base = base.join(
        s.groupby(["event", "team"]).points.sum().rename("team_sprint"),
        on=["event", "team"],
    )
    fields = q.groupby("event").driver.agg(set)
    actual = results.groupby("event").driver.agg(set)
    valid = {
        e for e in fields.index.intersection(actual.index) if fields[e] == actual[e]
    }
    base["complete"] = base.event.isin(valid)
    base["movement"] = (base.grid.where(base.grid > 0) - base.finish).abs()
    base["era"] = np.select(
        [base.season >= 2026, base.season >= 2022], [2026, 2022], default=2018
    )
    if extra:
        base = enrich(base)
    for col in [
        "sc_label",
        "air_temperature",
        "track_temperature",
        "rainfall",
        "humidity",
        "fp_gap",
        "fp_slope",
        "fp_long_gap",
        "fp_best",
        "fp_spread",
        "fp_trap",
        "fp_sector1",
        "fp_sector2",
        "fp_sector3",
        "qual_sector1",
        "qual_sector2",
        "qual_sector3",
        "qual_trap",
        "sprint_gap",
    ]:
        if col not in base:
            base[col] = np.nan
    return base.sort_values(["race_time", "qualifying"]).reset_index(drop=True)


def main() -> None:
    raw = read_many("[0-9][0-9][0-9][0-9].parquet")
    d = build(raw)
    audit = (
        raw.groupby(["event", "kind"])
        .size()
        .unstack()
        .join(
            d.groupby("event").agg(
                matched=("finish", "count"),
                complete=("complete", "first"),
                practice=("fp_gap", "count"),
                weather=("rainfall", "count"),
            )
        )
    )
    audit.to_csv(REPORT / "coverage.csv")
    for _, race in d[d.complete].groupby("event"):
        if sorted(race.finish) != list(range(1, len(race) + 1)):
            raise ValueError(race.event.iloc[0])
    save(d, DATA / "entries.parquet")
    logger.info(
        "Coverage by season\n%s",
        d.groupby("season").agg(
            events=("event", "nunique"),
            entries=("driver", "size"),
            matched=("finish", "count"),
            pace=("fp_gap", "count"),
            weather=("rainfall", "count"),
            safety=("sc_label", "count"),
        ),
    )


if __name__ == "__main__":
    setup()
    main()
