"""Trained routing policy: a CatBoost model scores how much the large model would help per extra dollar."""

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from catboost import CatBoostRegressor

from ragroute.types import BoostingRouterConfig, RoutingFeatures

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models"


class RAGRequest(Protocol):
    """Anything with a task name, a query and retrieved documents (e.g. ``core.tasks.RAGTask`` in itmo_slm_flow)."""

    name: str
    query: str
    documents: list[str]


class FeatureExtractor(Protocol):
    """Builds one feature row (X1 + X2 + task) for a request."""

    def extract(self, task_name: str, query: str, documents: list[str]) -> RoutingFeatures: ...


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Result of one routing call."""

    route: str            # "llm" or "slm"
    score: float          # predicted quality gain of the LLM per extra dollar
    threshold: float
    features_ms: float    # time to compute X1 + X2
    model_ms: float       # time for the CatBoost prediction

    @property
    def to_llm(self) -> bool:
        return self.route == "llm"


@dataclass(frozen=True, slots=True)
class SimpleRequest:
    """Minimal request object for standalone use."""

    name: str
    query: str
    documents: list[str]


class BoostingRoutingPolicy:
    """Routes to the LLM when the CatBoost score (expected quality gain per extra dollar) reaches a threshold.

    One model serves all tasks. In itmo_slm_flow, register the same instance for every task name in
    ``LMRouter.routing_policies``: the class follows its ``Routable`` protocol (``call_large_model``).

    Args:
        model_path: Trained CatBoost model (``.cbm``).
        config_path: JSON written by the training script (feature order, per-task extra cost, thresholds).
        goal: Name of a threshold in the config, e.g. ``"quality_95"`` (cheapest threshold that kept 95% of
            always-LLM quality on the training data, out-of-fold).
        threshold: Explicit threshold; overrides ``goal``.
        extractor: Feature extractor; a ``BoostingFeatureExtractor`` built from the config if not given.
    """

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        goal: str = "quality_95",
        threshold: float | None = None,
        extractor: FeatureExtractor | None = None,
    ) -> None:
        self.config = BoostingRouterConfig.model_validate_json(Path(config_path).read_text(encoding="utf-8"))
        if threshold is None and goal not in self.config.thresholds:
            raise ValueError(f"Unknown goal {goal!r}; available: {sorted(self.config.thresholds)}")
        self.model: CatBoostRegressor = CatBoostRegressor()
        self.model.load_model(str(model_path))

        self.goal = goal if threshold is None else "custom"
        self.features: list[str] = self.config.features
        self.extra_cost: dict[str, float] = self.config.extra_cost_per_task
        self.threshold = threshold if threshold is not None else self.config.thresholds[goal]
        if extractor is None:
            from ragroute.extractor import BoostingFeatureExtractor

            extractor = BoostingFeatureExtractor(**self.config.encoder.model_dump())
        self.extractor: FeatureExtractor = extractor

    @classmethod
    def from_dir(cls, path: str | Path = DEFAULT_ARTIFACTS_DIR, **kwargs: Any) -> "BoostingRoutingPolicy":
        """Load ``boosting_router.cbm`` and ``boosting_router.json`` from ``path``."""
        artifacts_dir = Path(path)
        return cls(artifacts_dir / "boosting_router.cbm", artifacts_dir / "boosting_router.json", **kwargs)

    @property
    def tasks(self) -> list[str]:
        return sorted(self.extra_cost)

    def _extra_cost(self, task_name: str) -> float:
        try:
            extra_cost = self.extra_cost[task_name]
        except KeyError as error:
            raise ValueError(f"No extra cost configured for task {task_name!r}; known: {self.tasks}") from error
        if extra_cost <= 0:
            raise ValueError(f"Extra cost for task {task_name!r} must be positive")
        return extra_cost

    def score_features(self, rows: pd.DataFrame) -> pd.Series:
        """Scores for precomputed feature rows (must contain ``self.features``). Used for offline evaluation."""
        costs = rows["task"].astype(str).map(self._extra_cost).to_numpy()
        return pd.Series(self.model.predict(rows.loc[:, self.features]) / costs, index=rows.index)

    def decide(self, request: RAGRequest) -> RoutingDecision:
        """Full decision for one request, with timings."""
        extra_cost = self._extra_cost(request.name)
        t0 = time.perf_counter()
        feature_row = self.extractor.extract(request.name, request.query, [str(d) for d in request.documents])
        t1 = time.perf_counter()
        frame = pd.DataFrame([feature_row]).loc[:, self.features]
        score = float(self.model.predict(frame)[0]) / extra_cost
        t2 = time.perf_counter()
        return RoutingDecision(
            route="llm" if score >= self.threshold else "slm",
            score=score,
            threshold=self.threshold,
            features_ms=(t1 - t0) * 1000,
            model_ms=(t2 - t1) * 1000,
        )

    def score(self, task_instance: RAGRequest) -> float:
        """Predicted quality gain of the LLM over the SLM, per extra dollar (higher = route to the LLM)."""
        return self.decide(task_instance).score

    def route(self, task: str, query: str, documents: list[str]) -> RoutingDecision:
        """Convenience wrapper: route one request given as plain strings."""
        return self.decide(SimpleRequest(task, query, list(documents)))

    async def call_large_model(self, fvector: Any, task_instance: RAGRequest) -> bool:
        """``Routable`` protocol of itmo_slm_flow: ``True`` when the score reaches the threshold.

        ``fvector`` (itmo_slm_flow's own feature vector) is not used; features come from the query and documents.
        """
        del fvector
        decision = await asyncio.to_thread(self.decide, task_instance)
        return decision.to_llm
