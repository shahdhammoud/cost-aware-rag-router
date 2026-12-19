# A Trained, Cost-Aware Router Between Small and Large Language Models for RAG

**Technical report, MSc Technological Project**

Shahd Hammoud, group J4133, ITMO University, December 2026

Scientific supervisor: Sergey V. Ivanov. Scientific consultant: Maxim V. Dunaev.

Repository: `https://github.com/shahdhammoud/cost-aware-rag-router`

---

## 1. Summary

This project builds a router that decides, for every request of a retrieval-augmented generation (RAG) pipeline,
whether a small language model (SLM, ministral-8b) is enough or the request should go to a large one (LLM, qwen3.5).
The router is one CatBoost regressor over 29 cheap features of the query and the retrieved documents. It plugs into
the existing `itmo_slm_flow` framework as a routing policy.

It was tested on 691 questions over three RAG tasks, held-out, with grouped nested cross-validation:

- At the cost of the existing rule-based policy it reaches **84.1%** of always-LLM quality; the rules policy reaches 75.5%.
- At the cost of the existing SLM-based router it reaches **100.3%**; that router reaches 97.1%.
- Bootstrap P = 1.00 in both comparisons.
- It keeps **95.3%** of always-LLM quality for **$3.13** per 1,000 requests instead of $4.96 (**−37%**).

The router makes no external API call. A full decision takes 39.7 ms (median) on a laptop GPU. A 32-test suite and two
scripts reproduce all the results.

---

## 2. Problem and relevance

### 2.1 The cost of generation in RAG

A RAG pipeline retrieves documents for a user query and then asks a language model to do something with them: rerank
them, compress them into a shorter context, or answer the question. Each of these steps is a model call. With
retrieved documents in the prompt, the inputs are long. The model call is the main running cost of the pipeline.

Large models give better answers, but each call costs several times more. On the data used in this project:

- sending every request to the LLM costs $4.96 per 1,000 requests;
- sending every request to the SLM costs $0.36;
- the SLM alone reaches only 57.6% of the LLM's quality.

### 2.2 Small models are often enough

The gap between the two models is not the same on every request. On many requests the SLM's answer is as good as the
LLM's, and on 80 of the 691 questions it is even better. Small models (below about 10B parameters) are increasingly
seen as the right default for many narrow, repetitive steps in agentic and RAG systems [8]. The open question is
*which* requests can safely stay on the small model.

### 2.3 The problem is current

Large industrial labs are working on the same question right now. On 15 December 2026 Sber AI released **CHORUS** [14],
an open-source system with two parts:

- a trained 9B router that predicts whether a small model will solve a task;
- an ensemble in which several LLMs answer and a judge model picks the best answer.

On the LLMRouterBench benchmark its router keeps 92.7% of GPT-5 quality at 58% lower cost. Their comparison table
also shows a quality above 100% of the large model, for RouteLLM (104.3% of GPT-5): the same effect as our 100.3%
(Section 10.3).

CHORUS addresses a much larger problem than this project: general tasks and agents, a 9B neural router that needs a
GPU, and training on about 10,000 tasks from 19 benchmarks. This project solves a much smaller, specific task: one SLM
and one LLM inside a RAG pipeline, decided by a CatBoost model on cheap text statistics, trained on 691 questions.

### 2.4 Why route per request

There are three simple strategies:

- always use the SLM: cheap, low quality;
- always use the LLM: expensive, high quality;
- split traffic at random: quality and cost move along a straight line between the two.

A per-request router can beat all three if the request itself says something about when the LLM helps. A perfect
router knows in advance which model will do better on each question. It would reach 102.6% of always-LLM quality
while sending 52.8% of requests to the LLM. So there is real room for routing on this data. The technological problem
is to capture as much of it as possible with a decision that is cheap, fast and reliable.

**Technological problem.** Build a routing component for an existing RAG framework. For each request it predicts
whether the large model is worth its extra cost. At the same spend, it must give better quality than the framework's
existing routing policies.

---

## 3. Requirements and constraints

### 3.1 Functional requirements

| ID | Requirement |
|---|---|
| F1 | Given a task name, a query and a list of retrieved documents, return a route (`slm` or `llm`). |
| F2 | Serve all three tasks of the framework: reranking, context compression, question answering. |
| F3 | Let the operator choose an operating point: match a given budget, or keep a given share of always-LLM quality (90/95/99%). An explicit threshold must also be accepted. |
| F4 | Expose the score and the timing of each decision, so the decision can be logged and audited. |
| F5 | Provide a training script that rebuilds the model and the thresholds from data, and an evaluation that compares against the existing policies on the same rows. |

### 3.2 Non-functional requirements and constraints

| ID | Constraint | How it is met |
|---|---|---|
| N1 | Decision latency must be small compared with a model call. | 39.7 ms median on GPU; no network round trip (Section 10.4). |
| N2 | No external API call inside the router. | All features are computed locally; the encoder runs on the local machine. |
| N3 | One model for all tasks, to keep deployment simple. | A single CatBoost model with the task as a categorical feature. |
| N4 | Integration with `itmo_slm_flow` without changing its core. | The policy implements the framework's `Routable` protocol (`call_large_model`) and is registered in `LMRouter.routing_policies`. |
| N5 | Reproducibility. | Pinned dependencies, fixed seeds, stored dataset, tests that re-derive every reported number. |
| N6 | Hardware: a laptop with 16 GB RAM. | Model size and training time are small (retraining takes about a minute). |

### 3.3 Success criteria

1. At the same cost, give higher quality than **both** existing policies of `itmo_slm_flow`, with the difference
   supported by a group bootstrap.
2. Reach **95%** of always-LLM quality at a clearly lower cost than always-LLM.

Quality is measured only with the framework's own stored metrics: exact match for reranking, and ROUGE-L for context
compression and question answering.

---

## 4. Existing solutions

### 4.1 The two policies in `itmo_slm_flow`

`itmo_slm_flow` (SLMFlow, by Mikhail Proskurin) is a framework of RAG pipelines that routes each request between an
SLM and an LLM. It ships two routing policies. This project uses them as the baselines, exactly as they are.

- **`WeightedRuleBasedRoutingPolicy` ("rules").**
  - How it works: a set of hand-weighted rules over features of the query and documents, computed with spaCy and a tokenizer.
  - Strengths: it needs no training data and no extra model call, and its behaviour is easy to read.
  - On our data: it sends 20.8% of requests to the LLM and reaches 75.5% of always-LLM quality for $1.21 per 1,000 requests.
- **`SLMRoutingPolicy` ("SLM router").**
  - How it works: it asks a small model (ministral-3b) to rate how hard the request is on a 1–5 scale, and routes to the LLM when the rating is 4 or higher.
  - Strengths: it uses a model's language understanding directly and needs no training.
  - Cost: one extra API call per request.
  - On our data: it sends 87.4% of requests to the LLM and reaches 97.1% of always-LLM quality for $4.67 per 1,000 requests, its own call included.

These two policies define two natural budgets: about $1.2 and about $4.7 per 1,000 requests. The main comparison in
this report is made at exactly those budgets.

### 4.2 Published approaches

- **FrugalGPT** [1] uses LLM cascades. A request goes to a cheap model first, and a learned scorer judges the answer.
  The request moves to a more expensive model only if the answer is judged insufficient. The saving comes from
  stopping early, but a hard request pays for several calls.
- **RouteLLM** [2] trains routers between a strong and a weak model from human preference data. It studies several
  router types. The decision is made before any answer is generated, and a threshold sets the cost/quality trade-off.
- **Hybrid LLM** [3] trains a router that predicts the quality gap between a small and a large model for a query. It
  routes with a threshold that can be tuned at deployment time. It is the closest in spirit to this project.
- **AutoMix** [4] lets the small model answer first, asks it to verify its own answer, and escalates to the large
  model when the verification is not convincing. It needs the small model's answer and extra verification calls
  before it can decide.
- **Frontier-scale routing.** Sakana AI's Fugu [5] trains a small "manager" model that decides which frontier closed
  model handles each step of a task. GitHub's Copilot Fusion [6] is an industry example of routing among coding
  agents to cut cost. Both route between agents and frontier models, not between models for individual RAG steps.
- **Sber AI CHORUS** [14] (December 2026) combines a trained 9B router, which predicts from the task text whether a
  small model solves it on the first try, with an ensemble of LLMs and a judge. It targets general tasks and agents.
  On LLMRouterBench its router keeps 92.7% of GPT-5 quality at 58% lower cost. These numbers come from different
  data and models, so they cannot be compared directly with ours.

### 4.3 Comparison

| Approach | Extra LLM call per request? | Trained? | Cost-aware objective? | Uses RAG request features (query + documents)? |
|---|---|---|---|---|
| Rules (`itmo_slm_flow`) | No | No (hand-weighted) | Indirectly (through the rule weights) | Yes |
| SLM router (`itmo_slm_flow`) | Yes (ministral-3b rating) | No (prompted) | No | Reads the request in its prompt |
| FrugalGPT [1] | Yes (cascade; answers are generated then scored) | Yes (answer scorer) | Yes | No |
| RouteLLM [2] | Depends on router type; the lightweight ones do not | Yes (preference data) | Via threshold | No (query only) |
| Hybrid LLM [3] | No | Yes (quality-gap predictor) | Via threshold | No (query only) |
| AutoMix [4] | Yes (small answer + self-verification) | Partly | Yes | No |
| Fugu [5], Copilot Fusion [6] | Yes (a manager model) | Yes | Yes | No (agent steps) |
| Sber CHORUS router [14] | Yes (a 9B model, on GPU) | Yes (10k tasks, 19 benchmarks) | Via threshold | No (task text only) |
| **This work** | **No** | **Yes** | **Yes (gain per extra dollar)** | **Yes** |

### 4.4 Chosen approach and why

The design takes the idea of a trained router that decides before any answer is generated, as in RouteLLM and Hybrid
LLM. It makes three changes for the RAG setting:

1. **Features of the whole request, not just the query.** In RAG, the retrieved documents are part of the request.
   Their length, their overlap with the query and their similarity to each other say a lot about how hard the step
   is. All of these are cheap to compute.
2. **A cost-aware target.** The model predicts the relative quality gain of the LLM. That prediction is divided by
   the task's extra cost of the LLM. The score then means "expected quality gain per extra dollar", which can be
   compared across tasks with different prices.
3. **No model call in the decision.** All features are computed locally, so the decision adds milliseconds, not
   seconds, and adds no API cost.

The model is gradient-boosted trees (CatBoost), for three reasons:

- the data is small (691 rows), tabular and mixed: numeric features plus a categorical task;
- trees are fast on CPU;
- trees are easy to inspect with SHAP.

---

## 5. Background: the path to this design

The router is the fourth stage of one line of work. Every stage asks the same question at a different scale: *when is
a cheap small model enough, and when is a bigger one worth paying for?* The full history is in
[`HISTORY.md`](HISTORY.md).

- **Stage 1 (28 Sep – 18 Nov): routing among small models.**
  - Setup: routing among models of up to 10B parameters, against one 27B model. Benchmarks: GSM8K, MBPP, MATH-500, IFEval and HumanEval+. Every test was pre-registered.
  - A learned prompt-only router lost to the best simple policy (pre-registered test G3 failed).
  - The pool of small models reached 0.832, against 0.910 for the 27B model.
  - One positive result was confirmed on fresh data: disagreement between models' outputs detects errors (AUC 0.761 vs 0.519, and 0.863 vs 0.611).
- **Stage 2 (13 – 22 Nov): small agents.**
  - This stage extends the work of the scientific consultant, Maxim Dunaev: his study "When Does a Small Model Pay?" [15]
    (19 open models, 221k episodes) and its code, `Mawwlle/slm-agents`. He gave us the study to answer its reviewers'
    feedback and extend it; we added new pre-registered analyses on top of his code and data.
  - From the same failed state of a 4B agent, a 27B takeover recovered 22.9% of tasks against 11.3% for a 4B retry (+11.6 points, p = 0.0001).
  - A "check-and-assist" scheme matched the 27B model at 0.60× its GPU time.
  - But a 9B model alone (44.4%) beat every combined system.
- **Stage 3 (23 Nov – 7 Dec): an open version of Sakana AI's Fugu.**
  - Setup: open workers via OpenRouter, on Terminal-Bench 2.1, LiveCodeBench v6 and Pro, GPQA Diamond and DeepSWE.
  - One open 27B model already tied Fugu on code: LiveCodeBench v6 92.8 vs 92.9; LiveCodeBench Pro 87.4 vs 87.8.
  - The honest routing headroom was at most about 2 points (LiveCodeBench v6 rescue 93.9, +1.1).
  - On Terminal-Bench, the honest oracle gain was −2.3 (CI −8.1 to +6.4).
  - About $78 was spent. The direction was stopped, and a fully logged dataset of every attempt remains.

**Lesson carried into Stage 4.** At frontier scale and on general tasks, one strong model is hard to beat by
routing, and only honest, leakage-free evaluation shows that. In a specific setting, RAG with retrieved documents,
the request itself carries signal about when the small model is enough. Stages 1–3 also produced the methods used
here: grouped cross-validation, nested threshold selection, group bootstrap, and logging of every attempt.

**Stage 4 (7 – 14 Dec)** is this router. Two pull requests went to `itmo_slm_flow`:

- PR #1 (merged 8 Dec) let the framework's router accept any policy and retry rate-limited calls.
- PR #2 (opened 10 Dec) added `BoostingRoutingPolicy`, the training script, data, the trained model and documentation.

---

## 6. Data

### 6.1 Questions and tasks

Both models were run on every question. For each call, the stored metric and the real API cost were recorded. The
SLM is ministral-8b. Following the framework's own setup, the LLM is qwen3.5-122b on the synthetic data and
qwen3.5-35b on RAGBench.

| Source | Questions |
|---|---|
| Synthetic, original set of the framework | 300 |
| Synthetic, new, made with the framework's own generator and settings | 234 |
| RAGBench TechQA [7] | 157 |
| **Total** | **691** |

RAGBench TechQA has 314 rows, but each question is stored twice, with two reference answers. Each pair of twins was
merged into one question, and the metric was averaged.

| Task | Metric | Rows |
|---|---|---|
| Reranking | exact match | 317 |
| Context compression | ROUGE-L | 217 |
| Question answering | ROUGE-L | 157 |

On 80 of the 691 questions the SLM scores higher than the LLM.

### 6.2 Leakage control

Questions are grouped before any split. One group holds near-duplicate questions (TF-IDF cosine ≥ 0.8) and questions
that share a document. There are 668 groups, and a group never sits on both sides of a split. Grouping was introduced
after an early RAGBench result leaked through the twin rows described above. That result was withdrawn.

### 6.3 Quality and cost

- **Quality** of a policy: for each question, the chosen model's metric divided by the task's mean LLM metric,
  averaged over questions. It is reported as a percentage of always-LLM quality, so always-LLM is 100% by definition.
- **Cost:** the real API cost of each model call, in dollars per 1,000 requests. For the SLM router, the cost of its
  own rating call is added.

---

## 7. Architecture and implementation

### 7.1 Overview

![Architecture of the router](../presentation/assets/architecture.png)

Data flow for one request:

```
RAG request (task, query, documents)
        |
        v
BoostingFeatureExtractor
   X1: 21 text statistics  (tiktoken o200k_base, word overlap, BM25 over the request's own documents)
   X2: 7 cosine statistics (local BAAI/bge-small-en-v1.5, query-doc and doc-doc)
   task: categorical
        |  29 features
        v
CatBoost regressor  -> predicted relative quality gain of the LLM
        |
        v
divide by the task's mean extra cost of the LLM  -> score = gain per extra dollar
        |
        v
score >= tau(goal) ?  -> "llm" : "slm"
```

### 7.2 Modules of `src/ragroute`

| Module | Role |
|---|---|
| `text.py` | Lower-case alphanumeric word tokenizer and a small stop-word list, shared by all lexical features. |
| `statistics.py` | `FeatureStats`: max, mean, min, population standard deviation, and the gap between the top two values of any list of numbers. Empty input gives zeros, so a request with no documents still yields a complete, finite row. |
| `bm25.py` | `BM25Scorer`: Okapi BM25 (k1 = 1.5, b = 0.75). IDF is computed over the request's own documents only, so no corpus index is needed. It validates its parameters. |
| `types.py` | Typed contracts: `StaticFeatures` (X1, 21 fields), `EncoderFeatures` (X2, 7 fields), `RoutingFeatures` (X1 + X2 + task), and the feature-order lists derived from them. Also the pydantic schemas `EncoderConfig` and `BoostingRouterConfig` for the JSON artifact. |
| `extractor.py` | `BoostingFeatureExtractor`. `static_features` computes X1 without loading PyTorch. `encoder_features` loads the encoder lazily and thread-safely, embeds the query (with the bge retrieval instruction) and the documents in one batch, and takes the normalised CLS vectors. From them it computes query–document similarity statistics, the count above 0.6, and the mean document–document similarity. `extract` returns one complete typed row. |
| `policy.py` | `BoostingRoutingPolicy`: loads the `.cbm` model and the JSON config, and takes the threshold from a goal name or an explicit value. It exposes `decide` (decision with score and timings), `route` (takes plain strings), `score_features` (batch scoring of stored rows for offline evaluation) and the async `call_large_model` used by `itmo_slm_flow`. Unknown goals and tasks raise clear errors. |
| `training.py` | `Data`: the oracle table with quality and cost helpers. `Router`: CatBoost fit on the relative gain; its prediction is divided by the extra cost. `pick_threshold`: the threshold for each goal. `held_out_decisions`: nested grouped CV. `evaluate`: seeds × folds, plus the group bootstrap. `references`: baselines on the same rows. Also `recompute_features` and `fit_and_save`. |
| `cli.py`, `__main__.py` | The `ragroute` command (Section 7.3). |
| `__init__.py` | Public API. The extractor is imported lazily, so a light import stays fast. |

Two scripts sit on top of the package:

- `scripts/train.py` trains on all rows, chooses thresholds out-of-fold and saves the artifacts. Options:
  - `--evaluate` also runs the held-out evaluation;
  - `--no-save` leaves the shipped model untouched;
  - `--recompute-features` first rebuilds X1 and X2 from the raw text.
- `scripts/analysis.py` runs the ablation under the same protocol, computes the SHAP shares of the shipped model and
  draws the figures. It writes `results/evaluation.json`, `results/ablation.csv`, `results/shap_share.json`,
  `docs/figures/pareto.png` and `docs/figures/shap.png`.

### 7.3 Command-line interface

`ragroute` routes either one request given on the command line or N stored examples. For each request it prints:

- the route, the score and the threshold;
- the time spent on features and on the model;
- for stored examples, the stored metric of both models, so you can check the decision against what actually
  happened.

Options include `--goal`, `--threshold`, `--device cpu|cuda` and `--json`.

![CLI demo](../presentation/assets/cli_demo.png)

### 7.4 Integration with `itmo_slm_flow`

`itmo_slm_flow`'s `LMRouter` holds one routing policy per task name and calls its
`call_large_model(fvector, task_instance)` coroutine. `BoostingRoutingPolicy` implements this `Routable` protocol:

- the same instance is registered for all three task names;
- it ignores the framework's own feature vector and computes its features from `task_instance.query` and
  `task_instance.documents`;
- it runs the decision in a worker thread (`asyncio.to_thread`), so the event loop is not blocked.

No change to the framework's core is needed beyond PR #1, which made the router accept any policy.

### 7.5 Artifacts in `models/`

- `boosting_router.cbm`: the CatBoost model trained on all 691 rows.
- `boosting_router.json`:
  - the feature order (29 names);
  - the mean extra cost of the LLM per task;
  - the thresholds for the five goals;
  - the out-of-fold quality and cost at each threshold;
  - the encoder settings, the CatBoost parameters and the number of rows.

The deployed `quality_95` threshold is τ = 46.658.

### 7.6 Authorship

| Part | Author |
|---|---|
| RAG pipelines, task definitions, synthetic data generator, metrics, `LMRouter`, `WeightedRuleBasedRoutingPolicy`, `SLMRoutingPolicy` | Base framework `itmo_slm_flow` (Mikhail Proskurin) |
| Data collection (both models on all 691 questions, 234 new synthetic questions, RAGBench integration, grouping), the routing method (features, target, cost-aware score, goals), the training and evaluation protocol, the trained model, the analysis, the tests, the CLI, this standalone package, PR #1 and PR #2 | Shahd Hammoud |
| Splitting the policy code into typed modules with TypedDict schemas during the review of PR #2 (verified to give identical decisions on 691/691 questions) | Scientific consultant (Maxim Dunaev) |

---

## 8. Key technical decisions

| Decision | Alternatives considered | Reason |
|---|---|---|
| Regression on the relative quality gain, scored per extra dollar | A yes/no classifier ("is the LLM better?") | The classifier was tried and did not help. Regression keeps the size of the gain, so a request where the LLM is much better ranks above one where it is slightly better. Dividing by the extra cost makes the score comparable across tasks. |
| One router for all three tasks, task as a categorical feature | One model per task | Simpler deployment: one artifact, one instance registered for every task. It also pools the small per-task data. The ablation shows the task feature itself adds little once text features are present (Section 11). |
| Local `BAAI/bge-small-en-v1.5` for X2 | Remote `bge-m3` encoder | The swap lost no quality and removed every network call from the router. |
| CatBoost (400 iterations, depth 4, lr 0.03, l2 5, seed 0) | Other learners; kNN features | Suits small tabular data with a categorical feature; fast on CPU; deterministic with a fixed seed; SHAP is available. kNN features were tried and did not help. |
| Threshold τ chosen per goal on inner validation folds only | One fixed threshold; tuning τ on the test fold | Different users need different operating points. Choosing τ on the test fold would overstate results. |
| Grouped, stratified splits (668 groups; strata = task × "LLM better") | Plain random K-fold | Near-duplicates and shared documents leaked an early result, and grouping prevents that. Stratification keeps the task mix and the share of "LLM better" stable across folds. |
| Feature level X3 (Qwen3-0.6B + LoRA scores) dropped | Keep X3 with 1, 4 or 7 scores, including three "risk factors" | Under the same strict protocol it did not improve results, and it would add a GPU model to the decision path. Even perfect hand-labelled risk factors did not help. |
| Target from the framework's stored metrics only | Training on the judge score | Training on the judge score was tried and did not help. Using the stored metrics keeps the target identical to how the framework measures quality. |
| Deployed thresholds from out-of-fold scores (mean of 3 seeds), final model on all rows | Thresholds from in-sample scores | In-sample scores are optimistic and would put τ in the wrong place. |

---

## 9. Evaluation protocol

1. **Outer loop.** 3 seeds × grouped stratified 5-fold cross-validation. Each question is scored once per seed, by a
   model that never saw its group.
2. **Inner loop.** Inside each outer training part, a grouped 4-fold split produces validation scores. The threshold
   for each goal is chosen on these validation scores only.
3. **Goals.**
   - `match_rules_cost` and `match_slm_router_cost`: the lowest threshold whose spend does not exceed the reference
     policy's spend on the same rows (the SLM router's own call included).
   - `quality_90/95/99`: the cheapest threshold that keeps 90/95/99% of always-LLM quality.
4. **Test.** The outer test fold is scored once, with the threshold from step 2.
5. **Significance.** For each seed there are B = 4000 group bootstrap resamples, in which whole groups are resampled.
   P is the share of resamples in which our quality is higher than the reference policy's. Reported numbers are means
   over the 3 seeds.
6. **References.** Always SLM, always LLM, rules, SLM router and the perfect router are evaluated on exactly the same
   691 rows, with the same quality and cost definitions.

---

## 10. Results compared with existing solutions

### 10.1 Main table

Held-out, mean of 3 seeds. Quality is in % of always-LLM quality.

| Policy | Quality | $ / 1k requests | Sent to LLM |
|---|---|---|---|
| always SLM | 57.6% | 0.36 | 0% |
| always LLM | 100% | 4.96 | 100% |
| rules (`WeightedRuleBasedRoutingPolicy`) | 75.5% | 1.21 | 20.8% |
| SLM router (`SLMRoutingPolicy`, incl. its own call) | 97.1% | 4.67 | 87.4% |
| **ours, same cost as rules** | **84.1%** | 1.20 | 21.6% |
| **ours, same cost as SLM router** | **100.3%** | 4.62 | 90.6% |
| **ours, keep 95% quality** | **95.3%** | **3.13** | 59.0% |
| perfect router (ceiling) | 102.6% | 3.16 | 52.8% |

Bootstrap comparison at equal cost:

| Comparison | Quality, ours vs reference | P(ours better) |
|---|---|---|
| Same cost as rules | 84.1% vs 75.5% (+8.6 points) | 1.00 |
| Same cost as SLM router | 100.3% vs 97.1% | 1.00 |

Both success criteria are met:

- the router beats both existing policies at equal cost;
- it keeps 95% of always-LLM quality at $3.13 instead of $4.96 per 1,000 requests, a 37% reduction.

At the `quality_95` point the router is cheaper than the SLM router ($3.13 vs $4.67), but its quality is lower (95.3%
vs 97.1%). That pair is not an equal-cost comparison, and the bootstrap does not show our quality to be higher there
(P = 0.05).

### 10.2 Quality–cost curve

![Quality vs cost](figures/pareto.png)

The blue curve is the router's held-out quality and cost over all thresholds. Random routing at the same spend lies on
the dashed straight line between always-SLM and always-LLM. Both reference policies lie below the router's curve: at
the rules policy's budget and at the SLM router's budget, the curve is higher.

### 10.3 Why quality can exceed 100%

Quality is measured relative to always-LLM, and on 80 of 691 questions the SLM scores higher than the LLM. A router
that sends most requests to the LLM but keeps many of those 80 on the SLM can therefore exceed 100%. The perfect
router reaches 102.6% for the same reason. At the SLM router's budget, our router sends 90.6% of requests to the LLM
and reaches 100.3%.

### 10.4 Latency

Measured one request at a time on 200 stored requests, after warm-up. Hardware: a laptop with an Intel Core i7-12650H
(16 threads), an NVIDIA RTX 4060 Laptop GPU (8 GB) and 16 GB of RAM.

| Component | GPU (encoder on CUDA), median | CPU only, median |
|---|---|---|
| X1 text statistics | 3.5 ms | 8.5 ms |
| X2 encoder similarities | 27.6 ms | 778 ms |
| CatBoost prediction | 6.1 ms | 16.1 ms |
| **Whole decision** | **39.7 ms** (p90 88.3 ms) | **785 ms** (p90 2.37 s) |

Reference points:

| Reference | Median | p90 | Notes |
|---|---|---|---|
| Feature extractor used by the rules policy (spaCy `en_core_web_lg`) | 385 ms | 1.28 s | CPU |
| Extra API call of the SLM router (ministral-3b via OpenRouter) | 8.3 s | 14.9 s | 851 calls in our runs, network included |

- **On GPU**, the router's decision is about 200 times faster than the SLM router's extra call, and it costs nothing
  per request.
- **On CPU only**, the decision takes about 0.8 s, mostly the encoder on documents of up to 512 tokens each. That is
  slower than the rules policy's feature extraction. It is still about ten times faster than the SLM router's call,
  with no network dependency.

---

## 11. Component analysis

### 11.1 Ablation

Every variant was retrained and evaluated with the same nested, grouped protocol (from `results/ablation.csv`).
Quality is in % of always-LLM; cost is in $ per 1,000 requests.

| Variant | Same cost as rules | Same cost as SLM router | Keep 95% quality: quality / cost |
|---|---|---|---|
| X1 + X2 + task (final) | 84.1% | 100.3% | 95.3% / $3.13 |
| X1 + task | 83.9% | 100.2% | 95.4% / $3.13 |
| X1 + X2 (no task) | 83.6% | 100.1% | 95.2% / $3.27 |
| X2 + task | 75.8% | 99.2% | 95.5% / $3.86 |
| task only | 74.4% | 98.2% | 95.4% / $3.69 |

At the `quality_95` goal every variant reaches about 95% by construction; what differs is the cost of getting there.
For the first column, the rules policy reaches 75.5% at its budget.

### 11.2 SHAP

![SHAP feature importance](figures/shap.png)

Share of mean |SHAP| in the shipped model, by feature group (`results/shap_share.json`):

| Group | Share |
|---|---|
| X1 text statistics | 83.5% |
| X2 local encoder | 9.6% |
| task | 6.8% |

The most important single features, in order:

1. the mean document length in tokens (`doc_tok_mean`);
2. the gap between the two best word-overlap scores (`lex_gap12`);
3. the spread of document lengths (`doc_tok_std`);
4. the total context length (`ctx_tokens`);
5. the task;
6. the mean BM25 score (`bm25_mean`).

### 11.3 Interpretation

- **X1 carries most of the signal.**
  - Text statistics hold 83.5% of the SHAP mass.
  - X1 + task alone is almost as good as the final model at every goal: 83.9 vs 84.1, 100.2 vs 100.3, and the same $3.13 at 95%.
  - The main cues for when the LLM is worth paying for are the length of the retrieved context and how sharply one document matches the query.
- **X2 adds little quality but most of the CPU latency.**
  - Without X1, the encoder features plus the task reach only 75.8% at the rules budget, about the level of the rules policy, and need $3.86 for 95% quality.
  - Added to X1, they give a small improvement.
  - On CPU they take 778 of the 785 ms of a decision.
- **The task feature matters little once text features are present.**
  - Removing it costs 0.5 points at the rules budget, and $0.14 per 1,000 requests at 95% quality.
  - On its own it can only route by task, and lands near the rules policy at the low budget.
- **Deployment option (not shipped).**
  - X1 + task is nearly as good as the final model, so an X1-only variant is a sensible option for CPU-only deployment.
  - It removes the encoder: about 8.5 ms + 16.1 ms on CPU instead of 785 ms.
  - This is a next step; the shipped model uses X1 + X2 + task.
- **What was tried and did not help** (under the same strict protocol):
  - X3 features from Qwen3-0.6B + LoRA (1, 4 and 7 scores, including three "risk factors");
  - the three risk factors given as perfect hand-labelled inputs;
  - kNN features;
  - a yes/no classifier instead of regression;
  - training on the judge score.

  Separately, the remote `bge-m3` encoder was replaced by the local `bge-small` with no loss.

---

## 12. Testing

### 12.1 Test suite

There are 32 pytest tests:

- 25 fast tests (no model download, about 9 s);
- 7 slow tests (marked `slow`).

| File | Fast / slow | What it checks |
|---|---|---|
| `tests/test_components.py` | 14 / 0 | Units: word tokenizer and stop words; `FeatureStats` on empty, single and normal input; BM25 ranks the relevant document first, handles no documents and no overlap, rejects bad parameters. X1: schema and order; does not load the encoder; works without documents. **X1 recomputed from raw text equals the stored training features**: exact on 690 of 691 rows (row 440 was featurised from a copy of one document that differs by one token, and its decision is the same). Invalid `max_length` is rejected. |
| `tests/test_policy.py` | 7 / 0 | The config loads with 29 features, three tasks and τ = 46.658 for `quality_95`. The thresholds of the five goals are in the right order. Unknown goals or tasks raise errors. An explicit threshold overrides the goal. The decision object is consistent. **All 691 per-request decisions equal batch scoring** (368 of 691 to the LLM at `quality_95`). The async `call_large_model` protocol of `itmo_slm_flow` returns the same decision. |
| `tests/test_training.py` | 4 / 2 | Fast: dataset shape (691 rows, 668 groups, task and source counts); reference-policy numbers; the SLM wins on 80 questions; threshold selection respects the budget and the quality goal. Slow: **the full held-out evaluation reproduces 84.1 / 100.3 / 95.3% at $3.13**; **retraining from scratch reproduces the shipped thresholds and predictions**. |
| `tests/test_end_to_end.py` | 0 / 5 | X2 recomputed with the real encoder matches the stored features. Live decisions agree with offline decisions. The CLI works on stored examples and on a single request. **Inside `itmo_slm_flow`'s real `LMRouter`**, 20 of 20 routes match the policy's own decisions (this test runs when `ITMO_SLM_FLOW` points to a checkout of the framework). |

The fast tests use a stored-feature extractor (`tests/conftest.py`), so they need neither PyTorch inference nor a model
download.

### 12.2 Further checks

- A clean virtual environment built from the pinned requirements (Python 3.14, CPU PyTorch) passes all tests.
- The earlier version of the policy in PR #2 was checked end to end through `LMRouter` on all 691 questions: 691/691
  identical decisions.
- The scientific consultant's typed refactor was verified to give identical decisions on 691/691 questions.

---

## 13. Reproducibility

### 13.1 Installation

```bash
git clone https://github.com/shahdhammoud/cost-aware-rag-router
cd cost-aware-rag-router
python -m venv .venv && source .venv/bin/activate

# On a machine without a GPU, install the CPU build of PyTorch first (much smaller download):
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev]"            # package + pytest
pip install -e ".[dev,research]"   # also matplotlib and shap, needed for scripts/analysis.py
```

### 13.2 Commands

```bash
pytest -m "not slow"                          # 25 fast tests, ~9 s
pytest -m slow                                # 7 slow tests (downloads the encoder once, ~130 MB)
ITMO_SLM_FLOW=/path/to/itmo_slm_flow pytest -m slow   # also runs the LMRouter integration test

python scripts/train.py --evaluate --no-save  # held-out evaluation; shipped model untouched
python scripts/train.py                       # retrain and save models/ (about a minute)
python scripts/analysis.py                    # ablation, SHAP, figures -> results/, docs/figures/

ragroute --examples 4                         # route 4 stored questions and show stored outcomes
ragroute --task question_answering --query "How do I reset the admin password?" \
         --doc "Run reset-password in the admin console." --device cpu
```

### 13.3 Pinned versions

| Package | Version |
|---|---|
| catboost | 1.2.10 |
| numpy | 2.4.2 |
| pandas | 3.0.1 |
| pyarrow | 26.0.1 |
| pydantic | 2.12.5 |
| scikit-learn | 1.9.1 |
| tiktoken | 0.12.0 |
| torch | 2.10.0 |
| transformers | 5.3.0 |
| pytest (dev) | 9.2.0 |
| matplotlib, shap (research) | 3.10.8, 0.54.1 |

Python ≥ 3.11 is required; the clean-environment check used Python 3.14. The full environment that passed the tests is
in `requirements.txt`. Seeds are fixed in three places:

- CatBoost (`random_seed=0`);
- the outer and inner splits (500 + seed, 600 + seed);
- the bootstrap.

### 13.4 Hardware

A laptop with an Intel Core i7-12650H (16 threads), an NVIDIA RTX 4060 Laptop GPU (8 GB) and 16 GB of RAM. A GPU is
optional; it only speeds up the X2 encoder.

### 13.5 Data

`data/oracle_routing.parquet` holds one row per question with:

- task, source, group, query and documents;
- the stored metric and cost of both models;
- the decisions of the two reference policies, and the SLM router's rating and call cost;
- the X1 and X2 features.

No API call is needed to reproduce any number in this report.

---

## 14. Practical value

- **Where it plugs in.** Any `itmo_slm_flow` pipeline: register the same `BoostingRoutingPolicy` instance for every
  task in `LMRouter.routing_policies`. Outside the framework, `policy.route(task, query, documents)` works on plain
  strings.
- **Savings.** Keeping 95% of always-LLM quality costs $3.13 instead of $4.96 per 1,000 requests, 37% less.
- **Better quality at the same spend.**
  - At the rules policy's budget, quality rises by 8.6 points (84.1% vs 75.5%).
  - At the SLM router's budget, quality rises from 97.1% to 100.3%.
- **No extra API call.** The SLM router spends a model call per request (8.3 s median, network included). This router
  decides locally, in 39.7 ms on GPU, with no per-request cost and no external dependency.
- **Adjustable.** An operator picks a goal (`match_rules_cost`, `match_slm_router_cost`, `quality_90/95/99`) or a
  custom threshold, without retraining.
- **Auditable.** Each decision returns its score, threshold and timings.

---

## 15. Limitations and next steps

**Limitations.**

- **Small data.** 691 questions, three tasks, and one SLM/LLM pair per dataset. The results hold for this setting;
  they say nothing about other model pairs.
- **No transfer between datasets.** Trained only on synthetic data and tested on RAGBench (or the reverse), the gain
  does not carry over. For a new type of data the router must be retrained. Once both models' outcomes on that data
  are available, the training script does this in about a minute.
- **CPU latency.** Without a GPU the decision takes about 0.8 s median, mostly the encoder.

**Next steps.**

1. Collect more data, from more sources and with more model pairs, and re-test transfer across datasets.
2. Build an X1-only variant for CPU-only deployment, since X1 + task is nearly as good as the final model in the
   ablation.
3. Run the experiments the scientific consultant plans on supervised fine-tuning and caching, with the router as a component.

---

## 16. References

1. L. Chen, M. Zaharia, J. Zou. *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.* 2023. arXiv:2305.05176.
2. I. Ong et al. *RouteLLM: Learning to Route LLMs with Preference Data.* 2024. arXiv:2406.18665.
3. D. Ding et al. *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing.* ICLR 2024. arXiv:2404.14618.
4. P. Aggarwal et al. *AutoMix: Automatically Mixing Language Models.* 2023. arXiv:2310.12963.
5. Sakana AI. *Fugu* technical report. arXiv:2606.21228.
6. GitHub. *Copilot Fusion.* GitHub Blog, 2026.
7. R. Friel et al. *RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems.* 2024. arXiv:2407.11005.
8. P. Belcak et al. *Small Language Models are the Future of Agentic AI.* 2025. arXiv:2506.02153.
9. L. Prokhorenkova et al. *CatBoost: Unbiased Boosting with Categorical Features.* NeurIPS 2018.
10. S. Lundberg, S.-I. Lee. *A Unified Approach to Interpreting Model Predictions.* NeurIPS 2017.
11. S. Xiao et al. *C-Pack: Packaged Resources to Advance General Chinese Embedding* (BGE). 2023. arXiv:2309.07597.
12. S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* 2009.
13. M. Proskurin. *itmo_slm_flow* (SLMFlow): SLM/LLM routing framework for RAG pipelines. MSc work, ITMO University.
14. Sber AI (R&D NLP SberAI). *Одна LLM хорошо, а CHORUS лучше* [One LLM is good, but CHORUS is better]. Habr, 15 December 2026. https://habr.com/ru/companies/sberbank/articles/1120294/ ; code: https://github.com/ai-forever/CHORUS
15. M. Dunaev. *When Does a Small Model Pay? A Pre-Registered Study of Escalation, Harness Routing and Delegation for Agentic Small Language Models.* Preprint, 2026. Code: https://github.com/Mawwlle/slm-agents ; project page: https://mawwlle.github.io/slm-agents/
