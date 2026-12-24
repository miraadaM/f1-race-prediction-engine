"""Descriptive analysis of the development period only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.common import CFG, DATA, REPORT


def analyze(entries: pd.DataFrame) -> None:
    d = entries[(entries.season < CFG["holdout"]) & entries.finish.notna()].copy()
    d["error"] = (d.qualifying - d.finish).abs()
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), layout="constrained")
    a = axes.flat

    def bars(i: int, x: pd.Series, title: str) -> None:
        ax = a[i]
        if len(x):
            x.plot.barh(ax=ax, color="#156785", width=0.65)
        else:
            ax.text(0.1, 0.5, "Session data unavailable")
        ax.set_title(title, loc="left")
        ax.set_ylabel("")

    a[0].hexbin(d.qualifying, d.finish, gridsize=20, cmap="Blues", mincnt=1)
    a[0].set(
        xlabel="Qualifying position",
        ylabel="Finish",
        title="Starting pace and classification",
    )
    drivers = d.groupby("name").finish.agg(["size", "std", "mean"])
    regular = drivers[drivers["size"] >= 40]
    bars(
        1,
        regular["std"].nsmallest(8).sort_values(ascending=False),
        "Lowest finish SD · 40+ starts",
    )
    teams = d.groupby(["season", "team"]).points.sum().unstack()
    teams[teams.sum().nlargest(5).index].plot(
        ax=a[2], marker=".", title="Points from GP classifications"
    )
    circuits = d.groupby("circuit").agg(
        races=("event", "nunique"),
        shift=("movement", "mean"),
        dnf=("dnf", "mean"),
        error=("error", "mean"),
    )
    multi = circuits[circuits.races >= 3]
    bars(
        3,
        multi["shift"].nlargest(8).sort_values(),
        "Grid to finish · mean absolute change",
    )
    fp = d.dropna(subset=["fp_gap"]).copy()
    fp["pace_rank"] = fp.groupby("event").fp_gap.rank()
    if len(fp):
        a[4].scatter(fp.pace_rank, fp.finish, s=5, alpha=0.12, color="#156785")
        fp.groupby("pace_rank").finish.mean().plot(ax=a[4], color="#cd3434")
    a[4].set(
        title="Practice and classification",
        xlabel="Practice pace rank",
        ylabel="Finish",
    )
    weather = d.groupby(
        pd.cut(d.track_temperature, [0, 25, 35, 45, 70]), observed=True
    ).error.mean()
    bars(5, weather, "Qualifying MAE by pre-race track °C")
    bars(
        6,
        d[d.team.isin(d.team.value_counts().head(10).index)]
        .groupby("team")
        .dnf.mean()
        .sort_values(),
        "Team non-finish share · most starts",
    )
    bars(
        7,
        d[d.name.isin(regular.index)]
        .groupby("name")
        .dnf.mean()
        .nlargest(8)
        .sort_values(),
        "Driver non-finish share · 40+ starts",
    )
    bars(8, d.groupby("era").error.mean(), "Qualifying MAE by regulation era")
    fig.suptitle("From qualifying to the flag   /   development seasons", size=18)
    fig.savefig(REPORT / "figures/eda.png", dpi=145)
    plt.close(fig)
    drivers.to_csv(REPORT / "drivers.csv")
    circuits.to_csv(REPORT / "circuits.csv")
    teams.to_csv(REPORT / "constructors.csv")
    era = d.groupby("era").agg(
        events=("event", "nunique"), mae=("error", "mean"), nonfinish=("dnf", "mean")
    )
    from src.preprocessing import read_many, utc

    passes = read_many("sessions/*-overtakes-*.parquet")
    passing = ""
    if not passes.empty:
        times = read_many("sessions/*-sessions.parquet")
        times = times[times.session_name == "Race"].copy()
        times["start"] = utc(times.date_start)
        counts = passes.groupby("session_key").size().rename("changes")
        races = (
            d[["event", "circuit", "race_time"]]
            .drop_duplicates()
            .sort_values("race_time")
        )
        sample = pd.merge_asof(
            races,
            times.join(counts, on="session_key").sort_values("start"),
            left_on="race_time",
            right_on="start",
            direction="nearest",
            tolerance=pd.Timedelta("12h"),
        ).dropna(subset=["changes"])
        stats = (
            sample.groupby("circuit")
            .changes.agg(["size", "mean"])
            .query("size >= 2")
            .sort_values("mean")
        )
        stats.to_csv(REPORT / "overtakes.csv")
        if len(stats):
            passing = f"OpenF1 logged {sample.changes.sum():,.0f} position exchanges across {len(sample)} development races. Among tracks with at least two observations, {stats.index[0]} averaged {stats['mean'].iloc[0]:.1f} exchanges and {stats.index[-1]} averaged {stats['mean'].iloc[-1]:.1f}. These records can include changes in the pits. They are descriptive only."
    note = f"""# What the development races show

Across {d.event.nunique()} Grands Prix and {len(d):,} matched classifications, the pooled Spearman correlation between qualifying and finish was {d.qualifying.corr(d.finish, method="spearman"):.3f}. Qualifying MAE was {d.error.mean():.2f} positions overall and {d[d.dnf == 0].error.mean():.2f} among finishers. Keep qualifying as a benchmark and separate reliability from raw pace.

{regular["std"].idxmin()} had the smallest finish standard deviation ({regular["std"].min():.2f}) among drivers with at least 40 entries. Consistency can also mean repeatedly finishing near the back, so pair spread with the mean. Constructor GP points leaders by year were {", ".join(str(y) + " " + t for y, t in teams.idxmax(axis=1).items())}. Use recent team form to capture changes in relative strength.

Among tracks with at least three events, {multi["shift"].idxmax()} had the largest mean absolute grid-to-finish shift ({multi["shift"].max():.2f}) and {multi["shift"].idxmin()} the smallest ({multi["shift"].min():.2f}). This proxy mixes overtaking, penalties, pit strategy and retirements. Grid zero is excluded.

{passing}

Practice pace rank correlated {fp.pace_rank.corr(fp.finish, method="spearman"):.3f} with finish over {len(fp)} rows. Pace aggregates compare drivers within each practice session. The temperature chart groups qualifying errors by the last observed pre-race track temperature, with {d[d.track_temperature.notna()].event.nunique()} distinct weekends. Conditions may change by lights out. Circuit and season confounding preclude causal claims.

## Regulation periods

```
{era.round(3).to_string()}
```

The reliability panels count all statuses except finished and laps down as non-finishes, including exclusions. Treat these as outcome risk, not mechanical failure. Results use matched qualifiers, so missing entrants can affect team totals. The last season is reserved for testing.
"""
    (REPORT / "exploration.md").write_text(note)
    print(note)


if __name__ == "__main__":
    analyze(pd.read_parquet(DATA / "entries.parquet"))
