from pathlib import Path

import pandas as pd
import pytest

from ragroute import X1_FEATURES, X2_FEATURES, BoostingRoutingPolicy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "oracle_routing.parquet"
MODELS = ROOT / "models"


class StoredFeatures:
    """Feature extractor that returns the X1 + X2 values stored in the dataset (no encoder needed)."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.rows = {(r["task"], r["query"]): r for r in df[["task", "query", *X1_FEATURES, *X2_FEATURES]]
                     .to_dict(orient="records")}
        self.device = "stored"

    def extract(self, task_name, query, documents):
        return dict(self.rows[(task_name, query)])


@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    return pd.read_parquet(DATA)


@pytest.fixture(scope="session")
def stored_extractor(df) -> StoredFeatures:
    return StoredFeatures(df)


@pytest.fixture(scope="session")
def policy(stored_extractor) -> BoostingRoutingPolicy:
    return BoostingRoutingPolicy.from_dir(MODELS, goal="quality_95", extractor=stored_extractor)
