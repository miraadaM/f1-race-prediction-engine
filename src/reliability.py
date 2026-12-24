"""Secondary development-only diagnostic for non-finish risk."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.baselines import transform
from src.common import CFG, DATA, REPORT
from src.feature_engineering import FEATURES


def investigate() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "features.parquet")
    d = d[d.complete & (d.season < CFG["holdout"])]
    results = []
    for y in CFG["validation"][2:]:
        tr = d[d.season < y]
        val = d[d.season == y]
        prep = transform()
        model = LogisticRegression(alpha=100, max_iter=1000).fit(
            prep.fit_transform(tr[FEATURES]), tr.dnf
        )
        risk = model.predict_proba(prep.transform(val[FEATURES]))[:, 1]
        for label, estimate in [
            ("prevalence", [tr.dnf.mean()] * len(val)),
            ("logistic", risk),
        ]:
            results.append(
                {
                    "year": y,
                    "method": label,
                    "entries": len(val),
                    "brier": brier_score_loss(val.dnf, estimate),
                    "logloss": log_loss(val.dnf, estimate),
                }
            )
    return pd.DataFrame(results)


if __name__ == "__main__":
    output = investigate()
    output.to_csv(REPORT / "reliability.csv", index=False)
    print(output)
