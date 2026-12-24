import numpy as np
import pandas as pd

from src.baselines import BASELINES, Scorer, calibrate, predict
from src.common import DATA


def test_hold_forward():
    d = pd.read_parquet(DATA / "features.parquet").query("complete")
    for name in BASELINES:
        model = Scorer(name).fit(d.query("season<2020"))
        model.scale = calibrate(model, d.query("season==2020"))
        target = d.query("season==2021 and round==1")
        p = predict(model, target, draws=3000)
        assert sorted(p.predicted) == list(range(1, len(p) + 1))
        assert np.allclose(p[["p_win", "p_podium", "p_top10"]].sum(), [1, 3, 10])
        assert np.isclose(p.expected.sum(), len(p) * (len(p) + 1) / 2)
        print(name, model.scale, p.loc[p.predicted == 1, "name"].item())
