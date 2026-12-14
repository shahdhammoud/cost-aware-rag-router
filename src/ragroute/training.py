"""Training and held-out evaluation of the CatBoost router on the offline oracle table.

Data: one row per question with the stored metric and cost of both the SLM and the LLM, the decisions of the two
reference policies (itmo_slm_flow's ``WeightedRuleBasedRoutingPolicy`` and ``SLMRoutingPolicy``) and the router
features (X1 + X2).

Target: quality gain of the LLM over the SLM on the stored metric (reranking exact_match, compression / QA rouge_l),
divided by the task's mean LLM quality. At inference the prediction is divided by the task's mean extra cost, so the
score means "quality gain per extra dollar". Route to the LLM when score >= threshold.

Evaluation protocol (``evaluate``):
    seeds x grouped, stratified 5-fold. Groups = near-duplicate questions and questions sharing a document, so they
    never sit on both sides of a split. Inside each training part, a grouped 4-fold gives validation scores and the
    threshold is chosen on them only. The test fold is scored once. P = share of group bootstrap resamples in which
    our router has higher quality than the reference policy.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import StratifiedGroupKFold

from ragroute.types import ROUTING_FEATURES as FEATURES

CATBOOST = dict(iterations=400, depth=4, learning_rate=0.03, l2_leaf_reg=5, random_seed=0, verbose=0,
                allow_writing_files=False, cat_features=["task"])
ENCODER = {"encoder_name": "BAAI/bge-small-en-v1.5",
           "query_instruction": "Represent this sentence for searching relevant passages: ", "max_length": 512}
QUALITY_GOALS = (0.90, 0.95, 0.99)
GOALS = ["match_rules_cost", "match_slm_router_cost"] + [f"quality_{int(q * 100)}" for q in QUALITY_GOALS]
EVAL_GOALS = ["match_rules_cost", "match_slm_router_cost", "quality_95"]
SLM_ROUTER_THRESHOLD = 4   # SLMRoutingPolicy routes to the LLM when its confidence score is >= 4


class Data:
    """Oracle table plus the quality / cost helpers shared by training and evaluation."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.n = len(self.df)
        self.task = self.df["task"].astype(str)
        self.gain = (self.df.metric_llm - self.df.metric_slm).values
        self.big_mean = self.df.groupby("task").metric_llm.transform("mean").values
        self.extra_cost = (self.df.cost_llm - self.df.cost_slm).values
        self.rules = self.df.rules_route_llm.values.astype(bool)
        self.slm_router = (self.df.slm_router_confidence >= SLM_ROUTER_THRESHOLD).values
        self.router_call = self.df.slm_router_cost.values * 1000
        self.groups = self.df.group.values
        self.strata = self.task + (self.gain > 0).astype(str)

    def quality(self, to_llm, idx=slice(None)):
        """Per-row quality as a share of the task's always-LLM mean."""
        return np.where(to_llm, self.df.metric_llm.values[idx], self.df.metric_slm.values[idx]) / self.big_mean[idx]

    def usd_1k(self, to_llm, idx=slice(None), extra=0):
        """Model spend in $ per 1,000 requests (plus ``extra``, e.g. the SLM router's own call)."""
        return np.where(to_llm, self.df.cost_llm.values[idx], self.df.cost_slm.values[idx]) * 1000 + extra


class Router:
    """CatBoost regressor on the relative gain; ``predict`` returns gain per extra dollar."""

    def __init__(self, data: Data, idx: np.ndarray, features: list[str] = FEATURES) -> None:
        self.features = list(features)
        t = data.task.values[idx]
        big = pd.Series(data.df.metric_llm.values[idx]).groupby(t).mean()
        y = data.gain[idx] / pd.Series(t).map(big).values
        self.extra_cost = pd.Series(data.extra_cost[idx]).groupby(t).mean()
        params = dict(CATBOOST, cat_features=[c for c in CATBOOST["cat_features"] if c in self.features])
        self.model = CatBoostRegressor(**params).fit(data.df.iloc[idx][self.features], y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.features]) / X.task.astype(str).map(self.extra_cost).values


def pick_threshold(data: Data, scores: np.ndarray, idx: np.ndarray, goal: str) -> float:
    """Threshold for a goal, chosen on ``scores`` of rows ``idx`` (validation or out-of-fold)."""
    cands = np.r_[np.inf, np.sort(scores)[::-1]]
    if goal == "match_rules_cost":
        budget = data.usd_1k(data.rules[idx], idx).mean()
        return min(c for c in cands if data.usd_1k(scores >= c, idx).mean() <= budget)
    if goal == "match_slm_router_cost":
        budget = data.usd_1k(data.slm_router[idx], idx, data.router_call[idx]).mean()
        return min(c for c in cands if data.usd_1k(scores >= c, idx).mean() <= budget)
    if not goal.startswith("quality_"):
        raise ValueError(f"Unknown goal {goal!r}")
    level = float(goal.split("_")[1]) / 100          # "quality_95" -> cheapest threshold keeping 95% of always-LLM
    ok = [c for c in cands if data.quality(scores >= c, idx).mean() >= level]
    return max(ok) if ok else -np.inf


def held_out_decisions(data: Data, seed: int, goals=EVAL_GOALS, features: list[str] = FEATURES,
                       return_scores: bool = False):
    """Decisions on every row from a model that never saw that row's group (nested grouped CV, one seed)."""
    decisions = {g: np.zeros(data.n, bool) for g in goals}
    scores = np.zeros(data.n)
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=500 + seed)
    for tr, ts in outer.split(data.df, data.strata, data.groups):
        val = np.zeros(len(tr))
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=600 + seed)
        for a, b in inner.split(data.df.iloc[tr], data.strata.iloc[tr], data.groups[tr]):
            val[b] = Router(data, tr[a], features).predict(data.df.iloc[tr[b]])
        test_scores = Router(data, tr, features).predict(data.df.iloc[ts])
        scores[ts] = test_scores
        for g in goals:
            decisions[g][ts] = test_scores >= pick_threshold(data, val, tr, g)
    return (decisions, scores) if return_scores else decisions


def evaluate(data: Data, seeds: int = 3, bootstrap: int = 4000, features: list[str] = FEATURES) -> pd.DataFrame:
    """Held-out evaluation against the two reference policies; one row per (seed, goal)."""
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        decisions = held_out_decisions(data, seed, features=features)
        uniq = np.unique(data.groups)
        members = [np.where(data.groups == u)[0] for u in uniq]
        resamples = [np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
                     for _ in range(bootstrap)]
        q_rules, q_slm = data.quality(data.rules), data.quality(data.slm_router)
        for g, m in decisions.items():
            q = data.quality(m)
            rows.append(dict(seed=seed, goal=g, to_llm=m.mean(), pct_of_llm_quality=q.mean(),
                             usd_1k=data.usd_1k(m).mean(),
                             P_vs_rules=np.mean([q[i].mean() > q_rules[i].mean() for i in resamples]),
                             P_vs_slm_router=np.mean([q[i].mean() > q_slm[i].mean() for i in resamples])))
    return pd.DataFrame(rows)


def references(data: Data) -> pd.DataFrame:
    """The reference policies on the same rows (the SLM router also pays for its own call)."""
    none, all_ = np.zeros(data.n, bool), np.ones(data.n, bool)
    oracle = data.gain > 0
    refs = [("always SLM", none, 0), ("always LLM", all_, 0), ("WeightedRuleBasedRoutingPolicy", data.rules, 0),
            ("SLMRoutingPolicy", data.slm_router, data.router_call), ("perfect router (ceiling)", oracle, 0)]
    return pd.DataFrame([dict(policy=p, to_llm=m.mean(), pct_of_llm_quality=data.quality(m).mean(),
                              usd_1k=data.usd_1k(m, extra=e).mean()) for p, m, e in refs])


def recompute_features(df: pd.DataFrame, device: str | None = None) -> pd.DataFrame:
    """Recompute X1 + X2 from the stored queries and documents."""
    from ragroute.extractor import BoostingFeatureExtractor
    from ragroute.types import X1_FEATURES, X2_FEATURES

    ext = BoostingFeatureExtractor(**ENCODER, device=device)
    feats = pd.DataFrame([ext.extract(t, q, list(d)) for t, q, d in zip(df.task, df["query"], df.documents)])
    cols = X1_FEATURES + X2_FEATURES
    return df.drop(columns=cols).join(feats[cols])


def fit_and_save(data: Data, out: Path, seeds: int = 3) -> dict:
    """Out-of-fold thresholds (mean score over seeds), then one model on all rows; writes ``.cbm`` + ``.json``."""
    oof = np.zeros(data.n)
    for seed in range(seeds):
        for tr, ts in StratifiedGroupKFold(5, shuffle=True, random_state=500 + seed).split(
                data.df, data.strata, data.groups):
            oof[ts] += Router(data, tr).predict(data.df.iloc[ts]) / seeds
    everything = np.arange(data.n)
    thresholds = {g: float(pick_threshold(data, oof, everything, g)) for g in GOALS}
    summary = {g: {"to_llm": round(float((oof >= c).mean()), 4),
                   "pct_of_llm_quality": round(float(data.quality(oof >= c).mean()), 4),
                   "usd_1k": round(float(data.usd_1k(oof >= c).mean()), 4)} for g, c in thresholds.items()}
    final = Router(data, everything)

    out.mkdir(parents=True, exist_ok=True)
    final.model.save_model(str(out / "boosting_router.cbm"))
    config = {"features": FEATURES, "extra_cost_per_task": final.extra_cost.round(10).to_dict(),
              "thresholds": thresholds, "out_of_fold_at_threshold": summary, "encoder": ENCODER,
              "catboost": {k: v for k, v in CATBOOST.items() if k != "cat_features"}, "rows": data.n}
    (out / "boosting_router.json").write_text(json.dumps(config, indent=1))
    return config
