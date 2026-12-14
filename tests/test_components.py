"""Unit tests of the small building blocks: text helpers, statistics, BM25, static features (X1)."""

import math

import numpy as np
import pytest

from ragroute import X1_FEATURES, BM25Scorer, FeatureStats
from ragroute.text import STOPWORDS, words


def test_words_lowercases_and_splits():
    assert words("How do I install IBM MQ v9.1?") == ["how", "do", "i", "install", "ibm", "mq", "v9", "1"]
    assert words("") == []


def test_stopwords_are_lowercase():
    assert all(w == w.lower() for w in STOPWORDS)


def test_feature_stats_empty_is_all_zero():
    s = FeatureStats.from_values([])
    assert (s.maximum, s.mean, s.minimum, s.std, s.gap12) == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_feature_stats_single_value_has_no_gap():
    s = FeatureStats.from_values([0.4])
    assert s.maximum == s.minimum == s.mean == 0.4 and s.gap12 == 0.0 and s.std == 0.0


def test_feature_stats_values():
    s = FeatureStats.from_values([1.0, 3.0, 2.0])
    assert s.maximum == 3.0 and s.minimum == 1.0 and s.mean == 2.0
    assert s.gap12 == 1.0
    assert math.isclose(s.std, np.std([1, 2, 3]))


def test_bm25_ranks_the_relevant_document_first():
    docs = ["The weather in Paris is mild in spring.",
            "To reset the admin password, open the console and run reset-password.",
            "Bananas are rich in potassium."]
    scores = BM25Scorer().score("How do I reset the admin password?", docs)
    assert scores.shape == (3,)
    assert int(np.argmax(scores)) == 1
    assert scores[0] == 0.0 and scores[2] == 0.0


def test_bm25_handles_no_documents_and_no_overlap():
    assert BM25Scorer().score("anything", []).shape == (0,)
    assert BM25Scorer().score("zebra", ["apple pie"]).tolist() == [0.0]


@pytest.mark.parametrize("kwargs", [{"k1": 0}, {"b": -0.1}, {"b": 1.5}])
def test_bm25_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        BM25Scorer(**kwargs)


@pytest.fixture(scope="module")
def extractor():
    from ragroute.extractor import BoostingFeatureExtractor

    return BoostingFeatureExtractor(device="cpu")   # the encoder is loaded lazily, not here


def test_static_features_schema(extractor):
    row = extractor.static_features("What is BM25?", ["BM25 is a ranking function.", "Unrelated text."])
    assert list(row) == X1_FEATURES
    assert row["n_docs"] == 2 and row["q_questions"] == 1
    assert extractor.encoder is None, "X1 must not load the encoder"


def test_static_features_without_documents(extractor):
    row = extractor.static_features("hello?", [])
    assert row["n_docs"] == 0 and row["ctx_tokens"] == 0 and row["bm25_max"] == 0.0


def test_static_features_match_the_stored_dataset(extractor, df):
    """X1 recomputed from the raw text equals the values the router was trained on.

    Exact on 690 of 691 rows. Row 440 (synthetic, reranking) was featurised from a slightly different copy of one
    document (1 token); its routing decision is the same either way (see test_policy / test_end_to_end).
    """
    mismatched = set()
    for r in df.itertuples():
        row = extractor.static_features(r.query, [str(d) for d in r.documents])
        if any(not math.isclose(row[k], getattr(r, k), rel_tol=1e-9, abs_tol=1e-9) for k in X1_FEATURES):
            mismatched.add(r.Index)
    assert mismatched <= {440}


def test_extractor_rejects_bad_max_length():
    from ragroute.extractor import BoostingFeatureExtractor

    with pytest.raises(ValueError):
        BoostingFeatureExtractor(max_length=0)
