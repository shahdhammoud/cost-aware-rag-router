"""Feature-row contracts and the trained-router configuration schema."""

from typing import TypedDict

from pydantic import BaseModel


class StaticFeatures(TypedDict):
    """X1: query/document statistics, lexical overlap and BM25 (one row per request)."""

    n_docs: int
    q_tokens: int
    q_words: int
    q_ttr: float
    q_digits: int
    q_avg_word_len: float
    q_questions: int
    ctx_tokens: int
    doc_tok_mean: float
    doc_tok_max: int
    doc_tok_std: float
    lex_max: float
    lex_mean: float
    lex_min: float
    lex_std: float
    lex_gap12: float
    bm25_max: float
    bm25_mean: float
    bm25_min: float
    bm25_std: float
    bm25_gap12: float


class EncoderFeatures(TypedDict):
    """X2: query-document and document-document cosine similarities from the local encoder."""

    cosL_max: float
    cosL_mean: float
    cosL_min: float
    cosL_std: float
    cosL_gap12: float
    cosL_n_above_06: int
    docdocL_cos_mean: float


class RoutingFeatures(StaticFeatures, EncoderFeatures):
    """Full CatBoost input row: X1 + X2 + the task name."""

    task: str


X1_FEATURES: list[str] = list(StaticFeatures.__annotations__)
X2_FEATURES: list[str] = list(EncoderFeatures.__annotations__)
ROUTING_FEATURES: list[str] = X1_FEATURES + X2_FEATURES + ["task"]


class EncoderConfig(BaseModel):
    """Local-encoder settings stored in the router JSON; defaults match ``BoostingFeatureExtractor``."""

    encoder_name: str = "BAAI/bge-small-en-v1.5"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    max_length: int = 512
    device: str | None = None
    tokenizer: str = "o200k_base"


class BoostingRouterConfig(BaseModel):
    """Schema of ``boosting_router.json`` written by ``scripts/train_boosting_router.py``."""

    features: list[str]
    extra_cost_per_task: dict[str, float]
    thresholds: dict[str, float]
    encoder: EncoderConfig
