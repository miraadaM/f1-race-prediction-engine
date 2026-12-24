import pandas as pd
import pytest

from src.feature_engineering import FEATURES, features
from src.preprocessing import RAW, build


@pytest.fixture
def raw():
    return pd.read_parquet(RAW / "2018.parquet").query("round<=5").copy()


def make(raw):
    return features(build(raw, extra=False))


def test_counterfactual(raw):
    original = make(raw)
    mask = (raw["round"] >= 3) & (raw.kind == "R")
    raw.loc[mask, "points"] = 900
    raw.loc[mask, "status"] = "Accident"
    raw.loc[mask, "grid"] = "0"
    raw.loc[mask, "position"] = 21 - raw.loc[mask, "position"]
    alt = make(raw)
    pd.testing.assert_frame_equal(
        original.loc[original["round"] <= 3, FEATURES],
        alt.loc[alt["round"] <= 3, FEATURES],
    )
    assert not original.driver_finish.equals(alt.driver_finish)


def test_future_removal(raw):
    full = make(raw)
    prior = make(raw[(raw["round"] < 4) | ((raw["round"] == 4) & (raw.kind == "Q"))])
    pd.testing.assert_frame_equal(full.iloc[: len(prior)][FEATURES], prior[FEATURES])
    assert prior.iloc[:20].team_finish.isna().all()
    assert prior.iloc[:20].standing.eq(1).all()


def test_order_invariant(raw):
    pd.testing.assert_frame_equal(
        make(raw)[FEATURES], make(raw.sample(frac=1, random_state=7))[FEATURES]
    )
    with pytest.raises(ValueError):
        make(pd.concat([raw, raw.head(1)]))


def test_weather_and_contract():
    assert set(FEATURES).isdisjoint(
        {
            "grid",
            "points",
            "finish",
            "dnf",
            "movement",
            "status",
            "sc_label",
            "team_gp_label",
            "complete",
        }
    )
    d = build(pd.read_parquet(RAW / "sample-2024-1.parquet"))
    if "weather_at" in d:
        assert (d.weather_at.isna() | (d.weather_at < d.cutoff)).all()
