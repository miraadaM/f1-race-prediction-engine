import numpy as np
import pandas as pd

from src.baselines import predict
from src.common import CFG, DATA
from src.evaluate import event_metrics
from src.train import fit_before


def test_unseen_labels_and_feature_transforms():
    d = pd.read_parquet(DATA / "features.parquet")
    field = d.query("event=='2024-01'")
    model = fit_before("Ridge", d, 2024)
    d.loc[d.season >= 2024, ["finish", "qualifying", "driver_finish"]] = -1000
    new = fit_before("Ridge", d, 2024)
    np.testing.assert_allclose(new.score(field), model.score(field))
    assert new.scale == model.scale
    assert predict(new, field).predicted.is_unique


def test_predictions():
    p = pd.read_parquet(DATA / "predictions.parquet")
    assert p.groupby("event").split.nunique().eq(1).all()
    assert p[p.split == "test"].season.eq(CFG["holdout"]).all()
    assert p[p.split != "test"].season.lt(CFG["holdout"]).all()
    assert p.groupby("event").model.nunique().eq(9).all()
    assert not p.duplicated(["model", "event", "driver"]).any()
    g = p.groupby(["model", "event"])
    np.testing.assert_allclose(g.p_win.sum(), 1)
    np.testing.assert_allclose(g.p_podium.sum(), 3)
    np.testing.assert_allclose(g.p_top10.sum(), 10)
    assert (p.p_win <= p.p_podium).all() and (p.p_podium <= p.p_top10).all()
    assert (p.cutoff < p.race_time).all()
    for _, r in g:
        assert sorted(r.predicted) == list(range(1, len(r) + 1))
    r = p[p.event == p.event.iloc[0]].query("model=='Qualifying'").copy()
    r["finish"] = r.predicted
    m = event_metrics(r)
    assert m["mae"] == 0 and m["win_accuracy"] == m["podium_f1"] == 1
