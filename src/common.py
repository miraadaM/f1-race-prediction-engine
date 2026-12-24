"""Shared paths, configuration and atomic writes."""

import logging
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
RAW = ROOT / "data/raw"
DATA = ROOT / "data/processed"
REPORT = ROOT / "reports"
MODEL = ROOT / "models"
CACHE = ROOT / "data/cache"
for folder in [RAW, DATA, REPORT / "figures", MODEL, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)


def save(df: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(".tmp")
    df.to_parquet(temp, index=False)
    temp.replace(path)


def setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
