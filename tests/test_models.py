import numpy as np
import pandas as pd
import pytest

from src.baselines import predict
from src.common import DATA
from src.train import ADVANCED, fit_before


@pytest.mark.parametrize("name", ADVANCED)
def test_models(name):
    d = pd.read_parquet(DATA / "features.parquet")
    model = fit_before(name, d, 2022, {"n_estimators": 15})
    field = d.query("season==2022 and round==1")
    f = predict(model, field, draws=2000)
    assert (f.p_win <= f.p_podium).all() and (f.p_podium <= f.p_top10).all()
    assert np.allclose(f[["p_win", "p_podium", "p_top10"]].sum(), [1, 3, 10])
    assert f.predicted.nunique() == len(field)
    print(name, f.loc[f.predicted == 1, "name"].item())
