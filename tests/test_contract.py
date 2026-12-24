"""Exercise archival boundaries, online shape parity and chart attribution integrity."""

import numpy as np
import pandas as pd
import pytest

from src import predict as inference
from src.common import DATA, RAW
from src.feature_engineering import FEATURES, features
from src.preprocessing import build, read_many


def test_live_without_race_feed(tmp_path, monkeypatch):
    raw = read_many("[0-9][0-9][0-9][0-9].parquet")
    target = "2026-23"
    without = raw[~((raw.event == target) & (raw.kind == "R"))]
    online = features(build(without))
    archived = pd.read_parquet(DATA / "features.parquet")
    # Missing optional sessions in a source-only checkout must not change the roster.
    row = online.event == target
    assert online.loc[row, "finish"].isna().all()
    assert (
        online.loc[row, "driver"].tolist()
        == archived.loc[archived.event == target, "driver"].tolist()
    )
    if (RAW / "sessions/2026-sessions.parquet").exists():
        pd.testing.assert_frame_equal(
            online.loc[row, FEATURES], archived.loc[row, FEATURES]
        )
    online.to_parquet(tmp_path / "features.parquet", index=False)
    monkeypatch.setattr(inference, "DATA", tmp_path)
    now = online.loc[row, "cutoff"].iloc[0]
    live = inference.forecast(target, True, now)
    assert len(live) == 22 and live.split.eq("live").all()
    assert set(live.columns).isdisjoint({"finish", "dnf", "grid"})
    with pytest.raises(ValueError):
        inference.forecast(target, True, now + pd.Timedelta("1h"))
    with pytest.raises(ValueError):
        inference.forecast(target, True, now - pd.Timedelta("3D"))


def test_additive_explanations():
    scores = pd.read_parquet(DATA / "predictions.parquet").query("split=='test'")
    contrib = pd.read_parquet(DATA / "attributions.parquet")
    keys = ["model", "event", "driver"]
    totals = (
        contrib.groupby(keys).contribution.sum() + contrib.groupby(keys).base.first()
    )
    truth = scores.set_index(keys).score
    assert len(totals) == len(truth)
    np.testing.assert_allclose(totals.reindex(truth.index), truth, atol=2e-4)


def test_race_status_schema():
    entries = pd.read_parquet(DATA / "entries.parquet")
    laps_down = entries.status.str.match(r"Lapped|\+\d+ Lap", na=False)
    assert entries.loc[laps_down, "dnf"].eq(0).all()
    assert entries.loc[entries.status.eq("Retired"), "dnf"].eq(1).all()
    assert entries.q_time.lt(entries.cutoff).all()
    assert (
        entries.loc[entries.sprint_pos.notna(), "sprint_time"]
        .lt(entries.loc[entries.sprint_pos.notna(), "cutoff"])
        .all()
    )


def test_race_history_has_no_current_weekend():
    d = pd.read_parquet(DATA / "features.parquet")
    early = d[d.event == "2024-01"]
    prev = d[(d.circuit == early.circuit.iloc[0]) & (d.race_time < early.cutoff.min())]
    assert np.allclose(early.track_dnf, prev.groupby("event").dnf.mean().mean())
    assert early.standing.eq(1).all()


def test_source_failure(monkeypatch):
    from requests import RequestException

    import src.sessions as sessions

    def fail(*args, **kwargs):
        raise RequestException("offline")

    monkeypatch.setattr(sessions.requests, "get", fail)
    monkeypatch.setattr(sessions.time, "sleep", lambda _: None)
    with pytest.raises(RequestException):
        sessions.fetch("sessions", {"year": 2024})
