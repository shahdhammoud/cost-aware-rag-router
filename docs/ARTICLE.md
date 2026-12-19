# Small models lose on general tasks. In RAG, the request tells you when they don't

*Shahd Hammoud (group J4133), ITMO University. Scientific supervisor: Sergey V. Ivanov. Scientific consultant: Maxim V. Dunaev.*

For two months we tried to make small language models beat large ones by routing between them. On general tasks we failed, and we can show why. Then we moved to a narrow setting, retrieval-augmented generation (RAG), and found something that does work. The question together with its retrieved documents carries enough signal to tell, before any model is called, whether a small model will do the job. A cheap trained router built mostly on plain text statistics beats both existing routing policies of the `itmo_slm_flow` framework at equal cost. It keeps 95% of large-model quality for 37% less money, and it makes no extra API call.

This article covers the whole path: the negative results, the strict protocol, the data leak we caught and withdrew, the router itself, and the limits we found.

## Why routing at all

The idea is simple. Large models are expensive and usually better. Small models are cheap and sometimes good enough. If you could tell in advance which requests are "easy", you would send only the hard ones to the large model and pay much less for nearly the same quality.

There is a lot of work on this. FrugalGPT (Chen, Zaharia, Zou, 2023) chains models into cascades. RouteLLM (Ong et al., 2024) learns routers between a strong and a weak model from preference data. Hybrid LLM (Ding et al., ICLR 2024) routes queries between small and large models with a quality-aware router. AutoMix (Aggarwal et al., 2023) lets the small model check its own answer and escalate. In 2026 the idea went to the frontier: Sakana AI's Fugu is a small manager model that routes steps of a task among closed frontier models, and GitHub described "Copilot Fusion", routing among coding agents at a fraction of the cost. The topic is very much alive: on 15 December 2026 Sber AI published [CHORUS](https://habr.com/ru/companies/sberbank/articles/1120294/), a trained 9B router plus an ensemble of LLMs with a judge, which keeps 92.7% of GPT-5 quality at 58% lower cost on LLMRouterBench. Those are big systems for general tasks and agents, and they need a GPU and a lot of training data. Our task is much smaller: one small and one large model inside a RAG pipeline.

The catch is that a router only pays off if there is real headroom: requests where the cheap model is right and the expensive one is not needed, and a way to recognise them in advance. Whether that headroom exists depends heavily on the setting. We learned this the hard way.

## Two months of negative results (and what they taught us)

The project ran in four stages. Each one asked the same question at a different scale: when does a cheap small model suffice, and when is it worth paying for a bigger one?

**Stage 1 (28 Sep – 18 Nov): routing among small models.** We routed each task to one of several models of up to 10B parameters and compared against a single 27B model on GSM8K, MBPP, MATH-500, IFEval and HumanEval+. Every test was pre-registered: the hypothesis, the metric and the pass criterion were written down before the run. The learned router that looked only at the prompt lost to the best simple policy, so pre-registered test G3 failed. Even the whole pool of small models reached 0.832 against 0.910 for the 27B model. One positive result survived and was confirmed on fresh data: disagreement between models' outputs detects errors (AUC 0.761 vs 0.519, and 0.863 vs 0.611).

**Stage 2 (13 – 22 Nov): small agents.** Here we extended the work of my scientific consultant, Maxim Dunaev: his study "When Does a Small Model Pay?" (19 open models, 221k episodes; code at github.com/Mawwlle/slm-agents). He gave us the study to answer its reviewers' feedback and to take it further. We asked what a large model adds when a small agent fails mid-task. From the same failed state of a 4B agent, a 27B takeover recovered 22.9% of tasks against 11.3% for a 4B retry (+11.6 points, p = 0.0001). A "check-and-assist" scheme matched the 27B model at 0.60x its GPU time. But a 9B model alone (44.4%) beat every combined system we built.

**Stage 3 (23 Nov – 7 Dec): an open Fugu.** We tried to rebuild Fugu with open models served through OpenRouter, on Terminal-Bench 2.1, LiveCodeBench v6, LiveCodeBench Pro, GPQA Diamond and DeepSWE. One open model of 27B already tied Fugu on code: 92.8 vs 92.9 on LiveCodeBench v6, 87.4 vs 87.8 on LiveCodeBench Pro. The honest routing headroom was at most about 2 points (a "rescue" setup on LiveCodeBench v6 reached 93.9, +1.1). On Terminal-Bench the honest oracle gain was -2.3 (CI -8.1 to +6.4). We spent about $78 and stopped the direction. What remains is a fully logged dataset of every attempt.

A note on "honest". An oracle that picks the best of several attempts *after* seeing which one passed looks great on paper, but part of that gain is just extra sampling. We used a split-attempt oracle: decide on one set of attempts, score on another. Under that rule most of the headroom disappeared.

**What this taught us.** At frontier scale and on general tasks, one strong model is hard to beat by routing, and only honest, leakage-free evaluation shows it. We also did not have the resources to build a real Fugu or a Copilot Fusion. But the methods we built along the way (pre-registration, split oracles, grouped cross-validation, group bootstrap, logging every attempt) were exactly what the next stage needed.

And one idea carried over. In general benchmarks the prompt alone tells you little about difficulty. In RAG the request is richer: you get the question *and* the documents the retriever found. That extra context might say a lot about whether a small model can cope.

## The setting: RAG in itmo_slm_flow

`itmo_slm_flow` is a framework by Mikhail Proskurin (his MSc work, SLMFlow). It runs RAG pipelines that route each request between a small LM (SLM) and a large LM (LLM). It covers three RAG tasks, each with its own stored metric:

- **reranking**, measured by exact match;
- **context compression**, measured by ROUGE-L;
- **question answering**, measured by ROUGE-L.

We use only these stored metrics as quality throughout.

The framework ships two routing policies, and they are our baselines:

- `WeightedRuleBasedRoutingPolicy` ("rules"): hand-weighted rules over query and document features (spaCy plus a tokenizer).
- `SLMRoutingPolicy` ("SLM router"): asks a small model (ministral-3b) to rate the request from 1 to 5 and routes to the LLM if the rating is 4 or higher. It costs one extra API call per request.

The models follow Mikhail's setup. The SLM is ministral-8b. The LLM is qwen3.5-122b on the synthetic data and qwen3.5-35b on RAGBench.

The question for Stage 4 (7 – 14 Dec) was concrete: can a trained router decide per request between these two models better than the existing policies, at the same spend?

## Data and the leakage we almost missed

To train a router you need both answers for every request, so you know where the small model was enough. We ran both models on every question.

The dataset has **691 questions**:

- 534 synthetic: Mikhail's 300 original questions plus 234 new ones, made with the framework's own generator and settings;
- 157 from RAGBench TechQA (Friel et al., 2024).

By task, that is 317 reranking, 217 context compression and 157 question answering rows. Cost per request is the real API cost of each model call, reported as dollars per 1,000 requests.

One fact makes the problem interesting: **on 80 of 691 questions the SLM scores higher than the LLM.** The large model is not always the better choice, even before cost.

Now the leak. RAGBench TechQA has 314 rows, but each question appears twice, with two different reference answers. Early in the project we split rows at random, so a question could sit in training with one reference and in the test set with the other. The router effectively saw the test questions. A RAGBench result from that period looked good, and it was wrong. We withdrew it.

The fix had two parts. First, the twins were merged into one question and the metric averaged over the two references, which gives the 157 RAGBench questions. Second, we introduced groups. Near-duplicate questions (TF-IDF cosine of 0.8 or more) and questions that share a document form one group, and a group is never split between training and test. That gives **668 groups** for 691 questions. Every number in this article uses this grouping.

It is a small thing to miss, and it would have made the whole result unreliable. This is the main reason we keep repeating the word "honest".

## The router

![Architecture of the router](../presentation/assets/architecture.png)

The router reads a request (task, query, retrieved documents), turns it into 29 numbers, and asks a gradient-boosted model one question: how much would the large model help here, per extra dollar?

**Features.** Three groups:

- **X1, 21 text statistics.** Token counts (tiktoken `o200k_base`), word statistics of the query, word overlap between the query and each document, and BM25 scores of the query over the request's own documents.
- **X2, 7 similarity statistics.** Cosine similarities from a small local encoder, BAAI/bge-small-en-v1.5: query to document and document to document.
- **Task**, as a categorical feature.

An earlier version used a remote encoder (bge-m3). Replacing it with the local bge-small cost nothing in quality and removed every network call from the router.

**Model.** One CatBoost regressor serves all three tasks (400 iterations, depth 4, learning rate 0.03, L2 5, seed 0).

**Target: gain per dollar.** We did not train a yes/no classifier ("is the LLM better?"). We trained a regressor on the *relative quality gain* of the large model:

```
target = (metric_LLM - metric_SLM) / mean LLM metric of the task
```

At inference the prediction is divided by the mean extra cost of the LLM for that task. The result is an **expected quality gain per extra dollar**. A request goes to the LLM if this score is at least a threshold τ.

Why this form? Think of a shop with a fixed budget. You do not ask "is the expensive item better?" (it usually is). You ask "how much better is it for each extra unit of money?" and buy where that ratio is highest. Normalising by the task's mean LLM metric also puts exact match and ROUGE-L on a common scale, so one model can serve all tasks.

**Thresholds as goals.** τ is not fixed. It is chosen for a goal:

- `match_rules_cost` and `match_slm_router_cost`: spend exactly as much as the reference policy (the SLM router's own call included);
- `quality_90`, `quality_95`, `quality_99`: the cheapest τ that keeps 90, 95 or 99% of always-LLM quality.

The deployed thresholds come from out-of-fold scores (mean of 3 seeds); the final model is trained on all 691 rows. For `quality_95`, τ = 46.658.

**Usage.** The package is called `ragroute`:

```python
from ragroute import BoostingRoutingPolicy

policy = BoostingRoutingPolicy.from_dir(goal="quality_95")
decision = policy.route("question_answering", "How do I ...?", ["doc 1", "doc 2"])

decision.route   # "slm" or "llm"
decision.score   # predicted quality gain of the LLM per extra dollar
```

Inside `itmo_slm_flow` the same instance is registered for every task name in `LMRouter.routing_policies`; the class follows the framework's routing protocol. The policy was contributed to the framework through two pull requests: the first (the router accepts any policy, rate-limited calls are retried) is merged, the second adds the policy itself. The scientific consultant, Maxim Dunaev, refactored it into typed modules during code review, and we checked that the refactor gives identical decisions on 691 of 691 questions.

## How we evaluated

With 691 questions, it is easy to fool yourself. The protocol:

- **3 seeds x grouped stratified 5-fold.** Strata are task x "LLM better". Groups never cross folds.
- **Nested threshold choice.** Inside each training part, a grouped 4-fold produces validation scores, and τ is chosen only on those. The test fold is scored once.
- **Group bootstrap.** P is the share of B = 4000 group-level bootstrap resamples where our quality is higher than the reference quality.

All numbers below are held-out, averaged over the 3 seeds, and expressed as a percentage of always-LLM quality on Mikhail's metrics.

## Results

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

![Quality vs cost of all policies](figures/pareto.png)

Three readings of this table:

1. **At the rules policy's budget** ($1.20 vs $1.21 per 1k requests), the router reaches 84.1% of LLM quality against 75.5%. P = 1.00.
2. **At the SLM router's budget** ($4.62 vs $4.67, the SLM router's extra call included), the router reaches 100.3% against 97.1%. P = 1.00.
3. **If 95% quality is enough**, the router gets there at $3.13 per 1k requests instead of $4.96 for always-LLM, which is **37% cheaper**. It sends 59.0% of requests to the LLM.

Quality above 100% is not a typo. On 80 questions the SLM beats the LLM, and the router keeps many of those on the SLM. The perfect router, which knows every outcome in advance, reaches 102.6%.

On the figure, random routing at the same spend lies on the straight line between always-SLM and always-LLM. Every point of the router lies above that line.

To be precise about what we do not claim: at the 95% goal the router's quality (95.3%) is below the SLM router's 97.1%, and the bootstrap does not show it as better there (P = 0.05). That point is about spending less, not about winning on quality. The equal-cost comparisons are the ones where the router wins on quality.

**Speed.** The router makes no external API call. On a laptop GPU (RTX 4060 Laptop, 8 GB) the whole decision takes 39.7 ms median (88.3 ms p90). For comparison, the SLM router's extra API call, measured over 851 calls in our runs, took 8.3 s median (14.9 s p90), network included.

![The CLI routing stored requests](../presentation/assets/cli_demo.png)

## What actually matters

We expected the encoder similarities to do the heavy lifting. They did not.

![SHAP importance of feature groups](figures/shap.png)

SHAP on the shipped model splits the importance as follows:

| Feature group | SHAP share |
|---|---|
| X1, text statistics | 83.5% |
| X2, local encoder | 9.6% |
| task | 6.8% |

The top individual features are all plain statistics: the mean document length in tokens (`doc_tok_mean`), the gap between the best and second-best query-document word overlap (`lex_gap12`), the spread of document lengths (`doc_tok_std`), and the total context length (`ctx_tokens`). The task comes fifth.

The ablation, run with the same nested, grouped protocol, tells the same story:

| Variant | Quality at rules' cost | Quality at SLM router's cost | $ / 1k at 95% goal |
|---|---|---|---|
| X1 + X2 + task (final) | 84.1% | 100.3% | 3.13 |
| X1 + task | 83.9% | 100.2% | 3.13 |
| X1 + X2 (no task) | 83.6% | 100.1% | 3.27 |
| X2 + task | 75.8% | 99.2% | 3.86 |
| task only | 74.4% | 98.2% | 3.69 |

Dropping the encoder (X1 + task) changes almost nothing. Dropping the text statistics (X2 + task) loses most of the gain at the low budget and costs much more at the 95% goal. The task label alone gets about as far as the rules policy at its budget.

Why would token counts and word overlap predict anything? A plausible reading: long, numerous, or uneven documents make the job harder for a small model, and a clear gap between the best-matching document and the rest means the answer is easy to locate. These are the kinds of signals a retriever's output carries and a bare prompt does not. That is the difference between this setting and the general benchmarks of Stages 1–3.

## What did not work

Under the same strict protocol, these ideas did not help:

- **A small LM as a feature extractor (X3).** Qwen3-0.6B with LoRA, trained to output 1, 4 or 7 scores, including three "risk factors" for the request.
- **The three risk factors as perfect hand-labelled inputs.** Even with ideal values, they added nothing beyond X1 and X2.
- **kNN features** from similar training requests.
- **A yes/no classifier** instead of the gain regressor.
- **Training on a judge score** instead of the stored metrics.

The X3 result was the most surprising. A 0.6B model reading the whole request should, in principle, see more than 21 counts. In practice it did not add measurable signal on 691 questions, and it was slower and heavier. We shipped the simpler router.

## Limits

- **Small data.** 691 questions, three tasks, one SLM/LLM pair per dataset. The P values are strong, but the population is narrow.
- **No transfer between datasets.** Trained on synthetic data only and tested on RAGBench, or the reverse, the gain does not carry over. The router must be retrained for a new data type. The training script does this in about a minute, but you need both models' outputs on your own questions first.
- **CPU latency.** On CPU only, the decision takes 785 ms median (2.37 s p90), almost all of it in the encoder, with documents up to 512 tokens each. On GPU it is about 40 ms. Since the encoder adds little quality, the X1 + task variant from the ablation is the obvious option for CPU deployments.

## Try it

```bash
git clone https://github.com/shahdhammoud/cost-aware-rag-router && cd cost-aware-rag-router
pip install -e .
ragroute --examples 5
```

The last command routes five stored questions with the shipped model and prints each decision. Use `--task`, `--query` and `--doc` to route your own request, and `--goal` to pick a threshold. The repository includes 32 tests; among them, a full re-run of the held-out evaluation reproduces 84.1 / 100.3 / 95.3% at $3.13, and retraining from scratch reproduces the shipped thresholds.

## Acknowledgements

Thanks to Mikhail Proskurin for the `itmo_slm_flow` framework, its routing policies and the data this work is built on. Thanks to my scientific supervisor, Sergey V. Ivanov, and to my scientific consultant, Maxim V. Dunaev, for the guidance through all four stages and for the careful code review that shaped the final module.
