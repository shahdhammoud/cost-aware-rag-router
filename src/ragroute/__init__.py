"""ragroute: a trained, cost-aware SLM/LLM router for RAG requests.

Quick use::

    from ragroute import BoostingRoutingPolicy
    policy = BoostingRoutingPolicy.from_dir(goal="quality_95")
    decision = policy.route("question_answering", "How do I ...?", ["doc 1", "doc 2"])
    decision.route   # "slm" or "llm"
"""

from ragroute.bm25 import BM25Scorer
from ragroute.policy import (
    DEFAULT_ARTIFACTS_DIR,
    BoostingRoutingPolicy,
    RAGRequest,
    RoutingDecision,
    SimpleRequest,
)
from ragroute.statistics import FeatureStats
from ragroute.types import (
    ROUTING_FEATURES,
    X1_FEATURES,
    X2_FEATURES,
    BoostingRouterConfig,
    EncoderConfig,
    EncoderFeatures,
    RoutingFeatures,
    StaticFeatures,
)

__version__ = "1.0.0"


def __getattr__(name: str):
    # The extractor imports tiktoken; keep it lazy so light-weight imports stay fast.
    if name == "BoostingFeatureExtractor":
        from ragroute.extractor import BoostingFeatureExtractor

        return BoostingFeatureExtractor
    raise AttributeError(name)


__all__ = [
    "BM25Scorer",
    "BoostingFeatureExtractor",
    "BoostingRouterConfig",
    "BoostingRoutingPolicy",
    "DEFAULT_ARTIFACTS_DIR",
    "EncoderConfig",
    "EncoderFeatures",
    "FeatureStats",
    "RAGRequest",
    "ROUTING_FEATURES",
    "RoutingDecision",
    "RoutingFeatures",
    "SimpleRequest",
    "StaticFeatures",
    "X1_FEATURES",
    "X2_FEATURES",
]
