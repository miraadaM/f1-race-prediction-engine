"""Feature contract. Outcomes are aggregated to the correct grain before shifting."""

import pandas as pd

from src.common import CFG, DATA, save

CATEGORIES = ["driver", "team", "circuit", "era"]
NUMERIC = [
    "qualifying",
    "best_q",
    "pole_gap",
    "q1_gap",
    "teammate_q",
    "sprint_pos",
    "driver_finish",
    "driver_qual",
    "driver_podium",
    "driver_win",
    "driver_dnf",
    "driver_sd",
    "driver_trend",
    "track_finish",
    "team_finish",
    "team_points",
    "team_podium",
    "team_dnf",
    "standing",
    "team_delta",
    "track_movement",
    "track_dnf",
    "track_sc",
    "air_temperature",
    "track_temperature",
    "humidity",
    "rainfall",
    "fp_best",
    "fp_gap",
    "fp_spread",
    "fp_trap",
    "fp_sector1",
    "fp_sector2",
    "fp_sector3",
    "fp_long_gap",
    "fp_slope",
    "teammate_fp",
    "qual_sector1",
    "qual_sector2",
    "qual_sector3",
    "qual_trap",
    "sprint_gap",
]
FEATURES = NUMERIC + CATEGORIES


def lag(
    frame: pd.DataFrame,
    by: list[str],
    col: str,
    window: int | None = None,
    stat: str = "mean",
) -> pd.Series:
    def previous(series: pd.Series) -> pd.Series:
        prior = series.shift()
        intervals = (
            prior.rolling(window, min_periods=1) if window else prior.expanding()
        )
        return getattr(intervals, stat)()

    return frame.groupby(by, sort=False)[col].transform(previous)


def features(entries: pd.DataFrame, window: int = CFG["window"]) -> pd.DataFrame:
    d = (
        entries.sort_values(["race_time", "qualifying", "driver"])
        .reset_index(drop=True)
        .copy()
    )
    if (
        d.duplicated(["event", "driver"]).any()
        or d.groupby("event").race_time.nunique().ne(1).any()
    ):
        raise ValueError("Each driver must appear once per scheduled event")
    if d[["event", "race_time"]].drop_duplicates().race_time.duplicated().any():
        raise ValueError("Ambiguous event chronology")
    d["podium"] = (d.finish <= 3).astype(float).where(d.finish.notna())
    d["win"] = (d.finish == 1).astype(float).where(d.finish.notna())
    for label, col in [
        ("finish", "finish"),
        ("qual", "qualifying"),
        ("podium", "podium"),
        ("win", "win"),
        ("dnf", "dnf"),
    ]:
        d["driver_" + label] = lag(d, ["driver"], col, window)
    d["driver_sd"] = lag(d, ["driver"], "finish", window, "std")
    d["driver_trend"] = lag(d, ["driver"], "finish", 2) - d.driver_finish
    d["track_finish"] = lag(d, ["driver", "circuit"], "finish")
    team_keys = ["event", "team"]
    for col, name in [("qualifying", "teammate_q"), ("fp_gap", "teammate_fp")]:
        group = d.groupby(team_keys)[col]
        col_delta = 2 * d[col] - group.transform("sum")
        d[name] = col_delta.where(group.transform("count") == 2)
    t = d.groupby(team_keys, sort=False, as_index=False).agg(
        season=("season", "first"),
        finish=("finish", "mean"),
        points=("team_gp_label", "first"),
        sprint=("team_sprint", "first"),
        podium=("podium", "mean"),
        dnf=("dnf", "mean"),
    )
    for col in ["finish", "points", "podium", "dnf"]:
        t["team_" + col] = lag(t, ["team"], col, window)
    t["score"] = t.points + t.sprint.fillna(0)
    t["before"] = lag(t, ["season", "team"], "score", stat="sum").fillna(
        0
    ) + t.sprint.fillna(0)
    t["standing"] = t.groupby("event").before.rank(method="min", ascending=False)
    t["team_delta"] = t.team_finish - t.groupby("event").team_finish.transform("mean")
    d = d.merge(
        t[
            team_keys
            + [
                "team_finish",
                "team_points",
                "team_podium",
                "team_dnf",
                "standing",
                "team_delta",
            ]
        ],
        on=team_keys,
        validate="many_to_one",
    )
    c = d.groupby("event", sort=False).agg(
        circuit=("circuit", "first"),
        movement=("movement", "mean"),
        dnf=("dnf", "mean"),
        sc=("sc_label", "first"),
    )
    for col in ["movement", "dnf", "sc"]:
        d["track_" + col] = d.event.map(lag(c, ["circuit"], col))
    return d


if __name__ == "__main__":
    x = features(pd.read_parquet(DATA / "entries.parquet"))
    save(x, DATA / "features.parquet")
    print(x[FEATURES].count().to_string())
