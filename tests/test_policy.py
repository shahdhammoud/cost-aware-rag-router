"""The routing policy: loading, goals, errors, and decision regression on all 691 stored questions."""

import asyncio

import numpy as np
import pytest

from ragroute import BoostingRoutingPolicy, RoutingDecision, SimpleRequest
from tests.conftest import MODELS


def test_loads_with_expected_config(policy):
    assert policy.tasks == ["context_compression", "question_answering", "reranking"]
    assert policy.features[-1] == "task" and len(policy.features) == 29
    assert policy.threshold == pytest.approx(46.65797, abs=1e-4)


def test_goal_thresholds_are_ordered(stored_extractor):
    t = {g: BoostingRoutingPolicy.from_dir(MODELS, goal=g, extractor=stored_extractor).threshold
         for g in ["quality_99", "quality_95", "quality_90", "match_rules_cost", "match_slm_router_cost"]}
    # Higher threshold = fewer requests sent to the LLM = cheaper.
    assert t["quality_99"] < t["quality_95"] < t["quality_90"] < t["match_rules_cost"]
    assert t["match_slm_router_cost"] < t["quality_99"]


def test_unknown_goal_and_task_raise(stored_extractor, df):
    with pytest.raises(ValueError, match="Unknown goal"):
        BoostingRoutingPolicy.from_dir(MODELS, goal="quality_50", extractor=stored_extractor)
    p = BoostingRoutingPolicy.from_dir(MODELS, extractor=stored_extractor)
    with pytest.raises(ValueError, match="No extra cost"):
        p.decide(SimpleRequest("summarization", df["query"].iloc[0], []))


def test_explicit_threshold_overrides_goal(stored_extractor, df):
    r = df.iloc[0]
    always = BoostingRoutingPolicy.from_dir(MODELS, threshold=-1e9, extractor=stored_extractor)
    never = BoostingRoutingPolicy.from_dir(MODELS, threshold=1e9, extractor=stored_extractor)
    assert always.route(r.task, r.query, list(r.documents)).route == "llm"
    assert never.route(r.task, r.query, list(r.documents)).route == "slm"
    assert always.goal == "custom"


def test_decision_object(policy, df):
    r = df.iloc[3]
    d = policy.route(r.task, r.query, list(r.documents))
    assert isinstance(d, RoutingDecision)
    assert d.route in {"slm", "llm"} and d.to_llm == (d.score >= d.threshold)
    assert d.features_ms >= 0 and d.model_ms >= 0


def test_all_691_decisions_match_the_offline_model(policy, df):
    """Regression: per-request routing == batch scoring of the stored features, on every stored question."""
    offline = policy.score_features(df).to_numpy() >= policy.threshold
    online = np.array([policy.route(r.task, r.query, list(r.documents)).to_llm for r in df.itertuples()])
    assert len(df) == 691
    assert (online == offline).all()
    assert int(online.sum()) == 368        # quality_95 sends 368 of 691 stored questions to the LLM


def test_async_protocol_used_by_itmo_slm_flow(policy, df):
    r = df.iloc[5]
    req = SimpleRequest(r.task, r.query, list(r.documents))
    assert asyncio.run(policy.call_large_model(None, req)) == policy.decide(req).to_llm
