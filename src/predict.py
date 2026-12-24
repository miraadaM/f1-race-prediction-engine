"""Score an archived race or publish a live pre-start forecast from refreshed inputs."""

import argparse
import json

import pandas as pd

from src.baselines import predict
from src.common import DATA, MODEL, save
from src.train import MODELS, fit_before


def forecast(
    event: str,
    live: bool = False,
    now: pd.Timestamp | None = None,
    model: str | None = None,
) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    plan = json.loads((MODEL / "selection.json").read_text())
    name = model or plan["selected"]
    d = pd.read_parquet(DATA / "features.parquet")
    target = d[d.event == event].copy()
    if target.empty:
        raise ValueError(
            "Missing qualifying field. Refresh collection and features first."
        )
    year = int(target.season.iloc[0])
    if year < plan["config"]["holdout"]:
        raise ValueError("Use archived development predictions for earlier seasons")
    if live:
        if not target.finish.isna().all() or not (
            target.q_time.max() < now < target.race_time.min()
        ):
            raise ValueError(
                "Live mode requires a published qualifying field before lights out"
            )
        if "weather_at" in target and (target.weather_at > now).any():
            raise ValueError("Observation after forecast")
        target["cutoff"] = min(now, target.cutoff.min())
    elif now < target.race_time.min():
        raise ValueError("Use --live for upcoming events")
    scorer = fit_before(name, d, year, plan["parameters"].get(name, {}))
    result = predict(scorer, target).assign(
        generated_at=now, split="live" if live else "replay"
    )
    return result.sort_values("predicted").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", help="YYYY-RR, e.g. 2026-23")
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--model",
        choices=MODELS,
        help="Optional challenger, defaults to frozen selection",
    )
    args = parser.parse_args()
    output = forecast(args.event, args.live, model=args.model)
    save(output, DATA / ("live.parquet" if args.live else "replay.parquet"))
    print(
        output[
            ["predicted", "name", "expected", "p_win", "p_podium", "p_top10"]
        ].to_string(index=False)
    )
