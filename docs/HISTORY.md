# Development history (28 Sep – 14 Dec 2026)

This router is the result of four consecutive stages of work. Each stage asked the same question at a different
scale: *when does a cheap small model suffice, and when is it worth paying for a bigger one?* Stages 1–3 produced
mostly negative or "small-headroom" results. They also produced the methods that made Stage 4 work: pre-registration,
honest (split) oracles, grouped cross-validation, group bootstrap, and logging every attempt.

| Stage | Dates | Question | Outcome | Record |
|---|---|---|---|---|
| 1. Routing among small models | 28 Sep – 18 Nov | Can routing each task to one of several small models (≤10B) match one 27B model at lower compute? | Prompt-only learned router lost to the best simple policy (pre-registered test G3 failed). Confirmed: disagreement between models' outputs detects errors (AUC 0.76–0.86 on fresh data). | [`slm-routing-thesis-history`](https://github.com/shahdhammoud/slm-routing-thesis-history/commits/main), branch `main`: 42 commits |
| 2. Small agents: extending Maxim Dunaev's study ["When Does a Small Model Pay?"](https://mawwlle.github.io/slm-agents/) ([code](https://github.com/Mawwlle/slm-agents)) | 13 – 22 Nov | When a small agent fails mid-task, what does a large model add? | Confirmed: from the same failed state, a 27B takeover recovers 22.9% of tasks vs 11.3% for a 4B retry (+11.6 pts, p = 0.0001). But a 9B model alone beat every combined system. | same repo, branch [`slm-agents-feedback`](https://github.com/shahdhammoud/slm-routing-thesis-history/commits/slm-agents-feedback): 21 commits |
| 3. Open Fugu | 23 Nov – 7 Dec | Can open models + a small router reproduce Sakana AI's Fugu (routing among frontier models)? | One open 27B model already ties Fugu on code (LiveCodeBench v6 92.8 vs 92.9; LCB Pro 87.4 vs 87.8). Honest routing headroom ≤ ~2 points; direction stopped. A logged dataset of every attempt remains. | same repo, branch [`open-fugu`](https://github.com/shahdhammoud/slm-routing-thesis-history/commits/open-fugu): 7 commits |
| 4. Trained router for RAG (this repo) | 7 – 14 Dec | In a RAG pipeline, can a trained router decide per request between a small and a large model better than existing policies? | Yes: 84.1% vs 75.5% and 100.3% vs 97.1% of large-model quality at equal cost; 95% quality for $3.13 instead of $4.96 per 1k requests. | public PRs below |

## Stage 4 in detail (public trail)

| Date | Event | Link |
|---|---|---|
| 7 Dec | Start on `itmo_slm_flow` (M. Proskurin's SLM/LLM routing framework for RAG). PR #1 opened. | https://github.com/MikhaelProskurin/itmo_slm_flow/pull/1 |
| 7–8 Dec | Both models run on every question; 234 new synthetic questions with the framework's own generator; all 314 RAGBench TechQA rows. Duplicate questions found and grouped. | |
| 8 Dec | PR #1 merged: the router accepts any policy, rate-limited API calls are retried. | PR #1 |
| 8–9 Dec | Feature levels X1 (text statistics), X2 (encoder similarities), X3 (Qwen3-0.6B + LoRA) compared under a strict nested, grouped protocol. X3, kNN features, a yes/no classifier and judge-score targets did not help. | |
| 9–10 Dec | Final design: one router for all tasks, target = gain of the large model per extra dollar, X1 + local X2 + task. | |
| 10 Dec | PR #2 opened: `BoostingRoutingPolicy`, training script, data, trained model, docs. 691/691 decisions reproduced end to end. | https://github.com/MikhaelProskurin/itmo_slm_flow/pull/2 |
| 14 Dec | Scientific consultant's review: typed modules (TypedDict schemas). Refactor verified: identical decisions on 691/691 questions. | PR #2 |
| 14 Dec | This standalone repository: package, tests, CLI, report, article, paper, presentation. | |

## Commit trail

- Stage 4 commits are public on the fork `shahdhammoud/itmo_slm_flow` and in the two PRs above.
- Stages 1–3: [https://github.com/shahdhammoud/slm-routing-thesis-history](https://github.com/shahdhammoud/slm-routing-thesis-history), 70 commits with their original dates (28 Sep – 7 Dec 2026),
  branches `main`, `slm-agents-feedback` and `open-fugu`. It is a public copy of the working repository in which only
  the internal lab server address was replaced by a placeholder.
