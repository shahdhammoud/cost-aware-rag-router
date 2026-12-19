# ragroute: cost-aware SLM/LLM routing for RAG

> A small trained router that decides, **per RAG request**, whether a cheap small language model can answer or the
> request is worth a large one. It keeps **95% of large-model quality for 37% less money**, and it beats both routing
> policies of the [itmo_slm_flow](https://github.com/MikhaelProskurin/itmo_slm_flow) framework at equal cost. It makes
> no extra API call.

![Quality vs cost](docs/figures/pareto.png)

## Results

691 held-out questions; reranking, context compression and QA, on synthetic data and RAGBench TechQA. Quality is the
framework's own metric (exact match, ROUGE-L) as a % of always-LLM. Cost is real API spend per 1,000 requests.

| Policy | Quality | $ / 1k requests |
|---|---|---|
| always small model (ministral-8b) | 57.6% | 0.36 |
| always large model (qwen3.5) | 100% | 4.96 |
| `WeightedRuleBasedRoutingPolicy` (rules) | 75.5% | 1.21 |
| **this router, same cost as rules** | **84.1%** | 1.20 |
| `SLMRoutingPolicy` (incl. its own model call) | 97.1% | 4.67 |
| **this router, same cost as SLM router** | **100.3%** | 4.62 |
| **this router, keep 95% quality** | **95.3%** | **3.13** |

- Group bootstrap (B = 4000): our router has higher quality than each reference policy at equal cost in 100% of resamples.
- Quality above 100% is possible: on 80 questions the small model is better, and the router leaves them on it.
- Decision time: **40 ms** median with the encoder on a laptop GPU (RTX 4060), 0.79 s on CPU only. No network calls.

## How it works

![Architecture](presentation/assets/architecture.png)

1. **X1** has 21 text statistics: token counts, query word stats, word overlap, and BM25 over the request's own documents.
2. **X2** has 7 similarity statistics from a local encoder (`BAAI/bge-small-en-v1.5`).
3. One **CatBoost** model for all tasks predicts the large model's quality gain per extra dollar.
4. Route to the LLM if `score ≥ τ`. τ is chosen per goal: `match_rules_cost`, `match_slm_router_cost`,
   `quality_90`, `quality_95` or `quality_99`.

Details, design decisions and the full analysis are in the [technical report](docs/REPORT.md) ([PDF](docs/REPORT.pdf)). Also: [article](docs/ARTICLE.md), [paper](paper/paper.pdf), [5-minute deck](presentation/defence_deck.pdf).

## Install

Python ≥ 3.11. Tested on 3.12 and 3.14 (Linux).

```bash
git clone https://github.com/shahdhammoud/cost-aware-rag-router.git
cd cost-aware-rag-router
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0   # CPU build; skip for a CUDA machine
pip install -e ".[dev]"
```

All versions are pinned in `pyproject.toml`. `requirements.txt` holds the exact environment that passed the tests.

## Use

Command line:

```bash
ragroute --task question_answering --query "How do I reset the admin password?" \
         --doc "Run reset-password in the admin console." --doc "The console runs on port 9443."
ragroute --examples 4                       # route 4 stored questions and show their stored quality
ragroute --examples 4 --goal match_rules_cost --device cpu
```

![CLI](presentation/assets/cli_demo.png)

Python:

```python
from ragroute import BoostingRoutingPolicy

policy = BoostingRoutingPolicy.from_dir(goal="quality_95")        # loads models/
decision = policy.route("reranking", query, documents)
decision.route, decision.score, decision.features_ms               # "llm" | "slm", float, ms
```

Inside itmo_slm_flow, the same object is a drop-in `Routable` policy:

```python
router = LMRouter("dynamic", {task: policy for task in policy.tasks}, feature_extractor)
```

The first call downloads the encoder (~130 MB) from Hugging Face.

## Reproduce

```bash
pytest -m "not slow"                          # 25 fast tests, ~10 s, no downloads
pytest -m slow                                # 7 slow tests: encoder, full evaluation, retraining, CLI (~3 min)
ITMO_SLM_FLOW=/path/to/itmo_slm_flow pytest -m slow -k itmo    # optional: run inside the real LMRouter
python scripts/train.py --evaluate --no-save  # held-out evaluation -> the table above
python scripts/train.py                       # retrain and overwrite models/ (reproduces the shipped model)
python scripts/analysis.py                    # ablation, SHAP, figures -> results/, docs/figures/
```

The evaluation is nested and grouped:

- 3 seeds × grouped, stratified 5-fold.
- τ is chosen on inner folds only, and each test fold is scored once.
- Near-duplicate questions and questions that share a document stay in the same fold.

## Repository layout

```
src/ragroute/     package: text, statistics, bm25, extractor (X1 + X2), types, policy, training, cli
scripts/          train.py (train / evaluate), analysis.py (ablation, SHAP, figures)
models/           shipped model (boosting_router.cbm) and config with thresholds (boosting_router.json)
data/             oracle_routing.parquet: 691 questions with both models' quality and cost, plus features
tests/            pytest suite (unit, regression, reproduction, end to end, integration)
results/          evaluation.json, ablation.csv, shap_share.json
docs/             REPORT.md (technical report), ARTICLE.md (article), HISTORY.md, figures/
paper/            paper (docx + pdf)
presentation/     5-minute defence deck (ITMO template) and its build script
```

## Limitations

- The data is small: 691 questions, three tasks, one small/large model pair per dataset.
- The router does not transfer between datasets. For a new domain, label data and run `scripts/train.py` (about one minute).
- On CPU only, the encoder dominates decision time. The ablation shows that X1 alone is almost as good, so an
  X1-only variant is the natural CPU option.

## How this project came about

This router is the fourth stage of a two-month study of when small models pay off. The earlier stages were routing
among small models, small agents, and an open re-implementation of frontier-model routing. See
[docs/HISTORY.md](docs/HISTORY.md).

## Credits

- **[itmo_slm_flow](https://github.com/MikhaelProskurin/itmo_slm_flow)** (Mikhail Proskurin): the framework, the
  synthetic data generator, the reference policies and the metrics. The router was contributed back as
  [PR #2](https://github.com/MikhaelProskurin/itmo_slm_flow/pull/2).
- Sergey V. Ivanov: scientific supervisor.
- Maxim V. Dunaev: scientific consultant; guidance, and the typed-module refactor during code review. Stage 2 of the
  study extends his work "When Does a Small Model Pay?" ([code](https://github.com/Mawwlle/slm-agents),
  [project page](https://mawwlle.github.io/slm-agents/)).
- RAGBench TechQA (Friel et al., 2024) for the real-data questions.

Author: Shahd Hammoud, ITMO University, 2026. Code under the MIT licence (see `LICENSE`). The data in `data/` comes
from the sources above.
