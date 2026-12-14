"""Training / evaluation: reference numbers, threshold selection, and reproduction of the reported results."""

import json

import numpy as np
import pandas as pd
import pytest

from ragroute.training import Data, evaluate, fit_and_save, pick_threshold, references
from tests.conftest import MODELS


@pytest.fixture(scope="module")
def data(df) -> Data:
    return Data(df)


def test_dataset_shape(data):
    assert data.n == 691
    assert len(np.unique(data.groups)) == 668
    assert data.task.value_counts().to_dict() == {"reranking": 317, "context_compression": 217,
                                                  "question_answering": 157}
    assert data.df.source.value_counts().to_dict() == {"synthetic": 534, "ragbench": 157}


def test_reference_policies(data):
    """The numbers every comparison is made against (same 691 rows)."""
    refs = references(data).set_index("policy")
    assert refs.loc["always LLM", "pct_of_llm_quality"] == pytest.approx(1.0)
    expected = {"always SLM": (0.576, 0.36), "always LLM": (1.000, 4.96),
                "WeightedRuleBasedRoutingPolicy": (0.755, 1.21), "SLMRoutingPolicy": (0.971, 4.67),
                "perfect router (ceiling)": (1.026, None)}
    for name, (quality, usd) in expected.items():
        assert refs.loc[name, "pct_of_llm_quality"] == pytest.approx(quality, abs=6e-4), name
        if usd is not None:
            assert refs.loc[name, "usd_1k"] == pytest.approx(usd, abs=6e-3), name


def test_small_model_wins_on_80_questions(data):
    assert int((data.gain < 0).sum()) == 80


def test_pick_threshold_respects_the_budget(data):
    rng = np.random.default_rng(0)
    scores = rng.normal(size=data.n)
    idx = np.arange(data.n)
    t = pick_threshold(data, scores, idx, "match_rules_cost")
    assert data.usd_1k(scores >= t).mean() <= data.usd_1k(data.rules).mean() + 1e-12
    t95 = pick_threshold(data, scores, idx, "quality_95")
    assert data.quality(scores >= t95).mean() >= 0.95
    with pytest.raises(ValueError):
        pick_threshold(data, scores, idx, "fastest")


@pytest.mark.slow
def test_reported_results_are_reproduced(data):
    """Held-out (nested, grouped) evaluation gives the numbers reported in the README, report and paper."""
    res = evaluate(data, seeds=3, bootstrap=1000).drop(columns="seed").groupby("goal").mean()
    assert res.loc["match_rules_cost", "pct_of_llm_quality"] == pytest.approx(0.8411, abs=5e-4)
    assert res.loc["match_rules_cost", "usd_1k"] == pytest.approx(1.2048, abs=5e-4)
    assert res.loc["match_slm_router_cost", "pct_of_llm_quality"] == pytest.approx(1.0028, abs=5e-4)
    assert res.loc["match_slm_router_cost", "usd_1k"] == pytest.approx(4.6217, abs=5e-4)
    assert res.loc["quality_95", "pct_of_llm_quality"] == pytest.approx(0.9533, abs=5e-4)
    assert res.loc["quality_95", "usd_1k"] == pytest.approx(3.1265, abs=5e-4)
    assert res.loc["match_rules_cost", "P_vs_rules"] > 0.99
    assert res.loc["match_slm_router_cost", "P_vs_slm_router"] > 0.99


@pytest.mark.slow
def test_retraining_reproduces_the_shipped_model(data, df, tmp_path):
    cfg = fit_and_save(data, tmp_path, seeds=3)
    shipped = json.loads((MODELS / "boosting_router.json").read_text())
    for goal, value in shipped["thresholds"].items():
        assert cfg["thresholds"][goal] == pytest.approx(value, rel=1e-6), goal
    from catboost import CatBoostRegressor

    a, b = CatBoostRegressor(), CatBoostRegressor()
    a.load_model(str(MODELS / "boosting_router.cbm"))
    b.load_model(str(tmp_path / "boosting_router.cbm"))
    X = df[shipped["features"]]
    assert np.allclose(a.predict(X), b.predict(X))
