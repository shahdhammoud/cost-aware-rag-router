"""End to end with the real local encoder (X2), the CLI, and (optionally) itmo_slm_flow's LMRouter.

These tests download BAAI/bge-small-en-v1.5 (~130 MB) once. Run them with ``pytest -m slow``.
The itmo_slm_flow test runs only when ITMO_SLM_FLOW points to a checkout of that repository.
"""

import asyncio
import json
import os
import sys

import numpy as np
import pytest

from ragroute import X2_FEATURES, BoostingRoutingPolicy
from tests.conftest import MODELS

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_policy():
    from ragroute.extractor import BoostingFeatureExtractor

    return BoostingRoutingPolicy.from_dir(MODELS, goal="quality_95", extractor=BoostingFeatureExtractor(device="cpu"))


def test_encoder_features_match_the_stored_dataset(real_policy, df):
    sample = df.sample(25, random_state=2)
    for r in sample.itertuples():
        row = real_policy.extractor.encoder_features(r.query, [str(d) for d in r.documents])
        assert list(row) == X2_FEATURES
        for k in X2_FEATURES:
            if k == "cosL_n_above_06":
                assert abs(row[k] - getattr(r, k)) <= 1, (k, r.Index)   # count can flip at exactly 0.6
            else:
                assert row[k] == pytest.approx(getattr(r, k), abs=2e-3), (k, r.Index)


def test_live_decisions_match_offline_decisions(real_policy, df):
    sample = df.sample(60, random_state=3)
    offline = real_policy.score_features(sample).to_numpy()
    live = np.array([real_policy.route(r.task, r.query, list(r.documents)).score for r in sample.itertuples()])
    agree = (live >= real_policy.threshold) == (offline >= real_policy.threshold)
    assert agree.mean() >= 0.98
    assert np.median(np.abs(live - offline) / np.maximum(np.abs(offline), 1)) < 0.01


def test_cli_examples(capsys):
    from ragroute.cli import main

    assert main(["--examples", "2", "--device", "cpu", "--json"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2 and all(x["route"] in {"slm", "llm"} for x in lines)


def test_cli_single_request(capsys):
    from ragroute.cli import main

    assert main(["--task", "question_answering", "--query", "How do I reset the admin password?",
                 "--doc", "Run reset-password in the admin console.", "--device", "cpu"]) == 0
    assert "->" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("ITMO_SLM_FLOW"), reason="set ITMO_SLM_FLOW=<path to itmo_slm_flow>")
def test_inside_itmo_slm_flow_lmrouter(real_policy, df):
    sys.path.insert(0, os.environ["ITMO_SLM_FLOW"])
    from core.router import LMRouter, RAGFeatureExtractor
    from core.tasks import RAGTask

    router = LMRouter("dynamic", {t: real_policy for t in real_policy.tasks},
                      RAGFeatureExtractor.from_model_names(nlp="en_core_web_lg", tokenizer="o200k_base"))
    sample = df.sample(20, random_state=4)
    for r in sample.itertuples():
        task = RAGTask(r.task, r.query, list(r.documents))
        _, route = asyncio.run(router.select_language_model(task))
        assert route == ("_llm" if real_policy.decide(task).to_llm else "_slm")
