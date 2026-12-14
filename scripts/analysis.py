"""Component analysis and figures (everything from data/oracle_routing.parquet; no API calls).

Writes:
    results/evaluation.json   held-out results of the final router + reference policies (as in scripts/train.py)
    results/ablation.csv      same protocol with feature subsets (which components matter)
    results/shap_share.json   share of mean |SHAP| per feature group for the shipped model
    docs/figures/pareto.png   quality vs cost: our held-out curve and operating points vs the reference policies
    docs/figures/shap.png     top features of the shipped model

Usage: python scripts/analysis.py [--seeds 3] [--bootstrap 2000]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragroute.training import Data, evaluate, held_out_decisions, references  # noqa: E402
from ragroute.types import ROUTING_FEATURES, X1_FEATURES, X2_FEATURES  # noqa: E402

VARIANTS = {
    "X1 + X2 + task (final)": ROUTING_FEATURES,
    "X1 + task": X1_FEATURES + ["task"],
    "X2 + task": X2_FEATURES + ["task"],
    "X1 + X2 (no task)": X1_FEATURES + X2_FEATURES,
    "task only": ["task"],
}
# Colour-blind-safe (Okabe-Ito); ours is the strongest colour.
C = {"ours": "#0072B2", "rules": "#E69F00", "slm_router": "#CC79A7", "always": "#555555", "random": "#999999",
     "ceiling": "#009E73"}


def pareto(data: Data, seeds: int):
    """Held-out score per row (mean over seeds), swept over all thresholds."""
    s = np.mean([held_out_decisions(data, seed, goals=[], return_scores=True)[1] for seed in range(seeds)], axis=0)
    cuts = np.r_[np.inf, np.sort(s)[::-1]]
    return pd.DataFrame([{"usd_1k": data.usd_1k(s >= c).mean(), "quality": data.quality(s >= c).mean()} for c in cuts])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--figures-only", action="store_true", help="reuse results/ablation.csv, redraw figures")
    args = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs/figures").mkdir(parents=True, exist_ok=True)

    data = Data(pd.read_parquet(ROOT / "data/oracle_routing.parquet"))
    refs = references(data)

    # 1. Ablation: same nested protocol, different feature sets.
    if args.figures_only:
        abl = pd.read_csv(ROOT / "results/ablation.csv")
        final = abl[abl.variant == "X1 + X2 + task (final)"]
    rows = [] if not args.figures_only else None
    for name, feats in ({} if args.figures_only else VARIANTS).items():
        res = evaluate(data, args.seeds, args.bootstrap, features=feats).drop(columns="seed")
        for goal, r in res.groupby("goal", sort=False).mean().iterrows():
            rows.append({"variant": name, "goal": goal, **r.round(4).to_dict()})
        print(name, "done", flush=True)
    if not args.figures_only:
        abl = pd.DataFrame(rows)
        abl.to_csv(ROOT / "results/ablation.csv", index=False)
        final = abl[abl.variant == "X1 + X2 + task (final)"]
        (ROOT / "results/evaluation.json").write_text(json.dumps(
        {"references": refs.round(4).to_dict(orient="records"),
         "router": final.drop(columns="variant").to_dict(orient="records"),
         "protocol": f"{args.seeds} seeds x grouped stratified 5-fold, threshold on inner grouped 4-fold, "
                     f"group bootstrap B={args.bootstrap}"}, indent=1))
    print(abl.pivot(index="variant", columns="goal", values="pct_of_llm_quality").round(4).to_string())

    # 2. SHAP of the shipped model.
    import shap
    from catboost import CatBoostRegressor, Pool

    model = CatBoostRegressor()
    model.load_model(str(ROOT / "models/boosting_router.cbm"))
    X = data.df[ROUTING_FEATURES]
    sv = np.abs(model.get_feature_importance(Pool(X, cat_features=["task"]), type="ShapValues")[:, :-1])
    per_feature = pd.Series(sv.mean(0), index=ROUTING_FEATURES)
    share = {"X1 static": per_feature[X1_FEATURES].sum(), "X2 local encoder": per_feature[X2_FEATURES].sum(),
             "task": per_feature["task"]}
    total = sum(share.values())
    share = {k: round(v / total, 3) for k, v in share.items()}
    (ROOT / "results/shap_share.json").write_text(json.dumps(
        {"group_share": share, "per_feature_mean_abs": per_feature.sort_values(ascending=False).round(5).to_dict()},
        indent=1))
    print("SHAP share", share)
    del shap

    # 3. Figures.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})
    curve = pareto(data, args.seeds)
    R = refs.set_index("policy")
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    lo, hi = R.loc["always SLM"], R.loc["always LLM"]
    ax.plot([lo.usd_1k, hi.usd_1k], [lo.pct_of_llm_quality * 100, hi.pct_of_llm_quality * 100], "--",
            color=C["random"], lw=1.5, label="random routing")
    ax.plot(curve.usd_1k, curve.quality * 100, color=C["ours"], lw=2, label="our router (held-out, all thresholds)")
    ax.axhline(R.loc["perfect router (ceiling)", "pct_of_llm_quality"] * 100, color=C["ceiling"], lw=1, ls=":",
               label="perfect router (ceiling)")
    for name, key, mk in [("always SLM", "always", "s"), ("always LLM", "always", "s"),
                          ("WeightedRuleBasedRoutingPolicy", "rules", "D"), ("SLMRoutingPolicy", "slm_router", "D")]:
        r = R.loc[name]
        ax.scatter(r.usd_1k, r.pct_of_llm_quality * 100, s=70, marker=mk, color=C[key], zorder=3,
                   edgecolor="white", linewidth=1.5)
        label = {"WeightedRuleBasedRoutingPolicy": "rules policy", "SLMRoutingPolicy": "SLM-router policy\n(incl. its own call)"}.get(name, name)
        ax.annotate(f"{label}\n{r.pct_of_llm_quality * 100:.1f}%", (r.usd_1k, r.pct_of_llm_quality * 100),
                    textcoords="offset points", fontsize=9,
                    xytext={"always SLM": (8, 6), "always LLM": (-20, 10), "WeightedRuleBasedRoutingPolicy": (10, -26),
                            "SLMRoutingPolicy": (-30, -42)}[name])
    for goal, label, off in [("match_rules_cost", "same cost as rules", (14, -34)),
                             ("match_slm_router_cost", "same cost as SLM router", (-215, 6)),
                             ("quality_95", "95% quality", (12, -38))]:
        r = final.set_index("goal").loc[goal]
        ax.scatter(r.usd_1k, r.pct_of_llm_quality * 100, s=80, color=C["ours"], zorder=4, edgecolor="white", linewidth=1.5)
        ax.annotate(f"ours, {label}\n{r.pct_of_llm_quality * 100:.1f}% at ${r.usd_1k:.2f}",
                    (r.usd_1k, r.pct_of_llm_quality * 100), textcoords="offset points", xytext=off,
                    fontsize=9, color=C["ours"], fontweight="bold")
    ax.set_ylim(55, 105)
    ax.set_xlabel("model cost, $ per 1,000 requests")
    ax.set_ylabel("quality, % of always-LLM")
    ax.set_title("Quality vs cost on 691 held-out questions", loc="left", fontsize=12)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/pareto.png")

    top = per_feature.sort_values(ascending=True).tail(12)
    group_color = lambda f: C["ours"] if f in X1_FEATURES else (C["slm_router"] if f in X2_FEATURES else C["rules"])
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=200)
    ax.barh(top.index, top.values, color=[group_color(f) for f in top.index], height=0.6)
    ax.set_xlabel("mean |SHAP| (contribution to the predicted relative gain)")
    ax.set_title(f"What the router looks at  (X1 {share['X1 static']:.0%}, X2 {share['X2 local encoder']:.0%}, "
                 f"task {share['task']:.0%})", loc="left", fontsize=11)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=C["ours"], label="X1 text statistics"), Patch(color=C["slm_router"], label="X2 local encoder"),
                       Patch(color=C["rules"], label="task")], frameon=False, loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/shap.png")
    print("figures written")


if __name__ == "__main__":
    main()
