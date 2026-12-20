// Builds paper.docx for "Text Statistics Know When a Small Model Is Enough: Cost-Aware SLM/LLM Routing for Retrieval-Augmented Generation".
// Usage: npm install docx@9 && node build_paper.js   (writes paper.docx next to this script)
// All numbers come from results/evaluation.json, results/ablation.csv, results/shap_share.json and the project fact sheet.

const fs = require("fs");
const path = require("path");

function loadDocx() {
  const candidates = [
    "docx",
    process.env.DOCX_MODULE,   // optional: path to a local copy of the docx package
  ];
  for (const c of candidates.filter(Boolean)) {
    try { return require(c); } catch (e) { /* try next */ }
  }
  throw new Error("The 'docx' npm package was not found; run `npm install docx`.");
}
const d = loadDocx();
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, BorderStyle, LevelFormat, Footer, PageNumber, TabStopType, Tab, VerticalAlign,
  Math: OMath, MathRun, MathFraction, MathSubScript, MathSum,
} = d;

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(__dirname, "paper.docx");
const FONT = "Times New Roman";
const BODY = 22;           // 11 pt
const SMALL = 19;          // 9.5 pt (tables)
const CAPTION = 20;        // 10 pt
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1440;
const TEXT_W = PAGE_W - 2 * MARGIN; // 9026 DXA

// ---------- data ----------
const evaluation = JSON.parse(fs.readFileSync(path.join(ROOT, "results/evaluation.json"), "utf8"));
const shap = JSON.parse(fs.readFileSync(path.join(ROOT, "results/shap_share.json"), "utf8"));
const ablation = fs.readFileSync(path.join(ROOT, "results/ablation.csv"), "utf8").trim().split("\n").slice(1)
  .map((line) => { const c = line.split(","); return { variant: c[0], goal: c[1], to_llm: +c[2], q: +c[3], usd: +c[4], p_rules: +c[5], p_slm: +c[6] }; });

const pct = (x, k = 1) => (100 * x).toFixed(k) + "%";
const usd = (x) => "$" + x.toFixed(2);
const p2 = (x) => x.toFixed(2);

// ---------- inline markup: **bold**, *italic*, _{sub}, ^{sup} ----------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: BODY, ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), font: FONT, size: BODY, ...base, bold: true }));
    else if (tok.startsWith("*")) out.push(new TextRun({ text: tok.slice(1, -1), font: FONT, size: BODY, ...base, italics: true }));
    else if (tok.startsWith("_")) out.push(new TextRun({ text: tok.slice(2, -1), font: FONT, size: BODY, ...base, subScript: true, italics: true }));
    else out.push(new TextRun({ text: tok.slice(2, -1), font: FONT, size: BODY, ...base, superScript: true }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: BODY, ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({
  children: runs(text, opts.run || {}),
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: opts.after ?? 100, before: opts.before ?? 0, line: 240 },
  keepNext: opts.keepNext || false,
  indent: opts.indent,
});
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text, font: FONT })] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text, font: FONT })] });
const bullet = (text) => new Paragraph({
  children: runs(text), numbering: { reference: "bullets", level: 0 },
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 240 },
});

// ---------- equations ----------
const mr = (t) => new MathRun(t);
const sub = (b, s) => new MathSubScript({ children: [mr(b)], subScript: [mr(s)] });
const frac = (n, den) => new MathFraction({ numerator: n, denominator: den });
let eqNo = 0;
// parts: array of Math children arrays (rendered as equation objects) or plain strings (rendered as upright text)
function equation(parts) {
  eqNo += 1;
  if (!Array.isArray(parts[0]) && typeof parts[0] !== "string") parts = [parts];
  const body = parts.map((x) => typeof x === "string" ? new TextRun({ text: x, font: FONT, size: BODY }) : new OMath({ children: x }));
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(TEXT_W / 2) }, { type: TabStopType.RIGHT, position: TEXT_W }],
    spacing: { before: 60, after: 100 },
    children: [new TextRun({ children: [new Tab()], font: FONT, size: BODY }), ...body,
      new TextRun({ children: [new Tab(), `(${eqNo})`], font: FONT, size: BODY })],
  });
}

// ---------- figures and captions ----------
let figNo = 0, tabNo = 0;
function figure(file, widthPx, caption) {
  figNo += 1;
  const buf = fs.readFileSync(file);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); // PNG IHDR
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
        altText: { title: `Figure ${figNo}`, description: caption, name: `figure${figNo}` } })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 160, line: 240 },
      children: [new TextRun({ text: `Figure ${figNo}. `, bold: true, font: FONT, size: CAPTION }), ...runs(caption, { size: CAPTION })] }),
  ];
}
function tableCaption(caption) {
  tabNo += 1;
  return new Paragraph({ alignment: AlignmentType.JUSTIFIED, keepNext: true, spacing: { before: 160, after: 80, line: 240 },
    children: [new TextRun({ text: `Table ${tabNo}. `, bold: true, font: FONT, size: CAPTION }), ...runs(caption, { size: CAPTION })] });
}

// three-rule table (booktabs style)
function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const rule = { style: BorderStyle.SINGLE, size: 8, color: "000000" };
  const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const cell = (text, i, { top = none, bottom = none, bold = false, shade = null, isLast = false } = {}) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    borders: { top, bottom, left: none, right: none },
    verticalAlign: VerticalAlign.CENTER,
    margins: { top: 25, bottom: 25, left: 60, right: 60 },
    shading: shade ? { type: d.ShadingType.CLEAR, color: "auto", fill: shade } : undefined,
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: { after: 0 }, keepNext: !isLast,
      children: runs(text, { size: SMALL, bold }) })],
  });
  const out = [];
  if (opts.groupHeader) {   // optional first header row with column spans: [{ text, span }]
    let col = 0;
    out.push(new TableRow({ tableHeader: true, cantSplit: true, children: opts.groupHeader.map((g) => {
      const w = widths.slice(col, col + g.span).reduce((a, b) => a + b, 0); const first = col; col += g.span;
      return new TableCell({ columnSpan: g.span, width: { size: w, type: WidthType.DXA },
        borders: { top: rule, bottom: g.text ? thin : none, left: none, right: none }, margins: { top: 25, bottom: 25, left: 60, right: 60 },
        children: [new Paragraph({ alignment: first === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: { after: 0 }, keepNext: true,
          children: runs(g.text, { size: SMALL, bold: true }) })] });
    }) }));
  }
  out.push(new TableRow({ tableHeader: true, cantSplit: true,
    children: header.map((t, i) => cell(t, i, { top: opts.groupHeader ? none : rule, bottom: thin, bold: true })) }));
  rows.forEach((r, k) => {
    const last = k === rows.length - 1;
    const sep = (opts.separators || []).includes(k);
    const bold = (opts.boldRows || []).includes(k);
    const shade = (opts.shadeRows || []).includes(k) ? "EEF3F8" : null;
    out.push(new TableRow({ cantSplit: true,
      children: r.map((t, i) => cell(t, i, { top: sep ? thin : none, bottom: last ? rule : none, bold, shade, isLast: last })) }));
  });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER, rows: out });
}

// ---------- tables from results ----------
const ref = Object.fromEntries(evaluation.references.map((r) => [r.policy, r]));
const ours = Object.fromEntries(evaluation.router.map((r) => [r.goal, r]));
const mainRows = [
  ["Always SLM (ministral-8b)", pct(ref["always SLM"].pct_of_llm_quality), usd(ref["always SLM"].usd_1k), pct(ref["always SLM"].to_llm), "–", "–"],
  ["Always LLM (qwen3.5)", pct(ref["always LLM"].pct_of_llm_quality), usd(ref["always LLM"].usd_1k), pct(ref["always LLM"].to_llm), "–", "–"],
  ["Rule-based policy [9]", pct(ref["WeightedRuleBasedRoutingPolicy"].pct_of_llm_quality), usd(ref["WeightedRuleBasedRoutingPolicy"].usd_1k), pct(ref["WeightedRuleBasedRoutingPolicy"].to_llm), "–", "–"],
  ["SLM router [9], incl. its own call", pct(ref["SLMRoutingPolicy"].pct_of_llm_quality), usd(ref["SLMRoutingPolicy"].usd_1k), pct(ref["SLMRoutingPolicy"].to_llm), "–", "–"],
  ["Ours, same cost as rules", pct(ours.match_rules_cost.pct_of_llm_quality), usd(ours.match_rules_cost.usd_1k), pct(ours.match_rules_cost.to_llm), p2(ours.match_rules_cost.P_vs_rules), p2(ours.match_rules_cost.P_vs_slm_router)],
  ["Ours, same cost as SLM router", pct(ours.match_slm_router_cost.pct_of_llm_quality), usd(ours.match_slm_router_cost.usd_1k), pct(ours.match_slm_router_cost.to_llm), p2(ours.match_slm_router_cost.P_vs_rules), p2(ours.match_slm_router_cost.P_vs_slm_router)],
  ["Ours, keep 95% quality", pct(ours.quality_95.pct_of_llm_quality), usd(ours.quality_95.usd_1k), pct(ours.quality_95.to_llm), p2(ours.quality_95.P_vs_rules), p2(ours.quality_95.P_vs_slm_router)],
  ["Perfect router (ceiling)", pct(ref["perfect router (ceiling)"].pct_of_llm_quality), usd(ref["perfect router (ceiling)"].usd_1k), pct(ref["perfect router (ceiling)"].to_llm), "–", "–"],
];

const variants = [...new Set(ablation.map((r) => r.variant))];
const ablRows = variants.map((v) => {
  const g = Object.fromEntries(ablation.filter((r) => r.variant === v).map((r) => [r.goal, r]));
  return [v, pct(g.match_rules_cost.q), usd(g.match_rules_cost.usd), p2(g.match_rules_cost.p_rules),
    pct(g.match_slm_router_cost.q), usd(g.match_slm_router_cost.usd), p2(g.match_slm_router_cost.p_slm),
    pct(g.quality_95.q), usd(g.quality_95.usd), pct(g.quality_95.to_llm)];
});

const latencyRows = [
  ["X1 text statistics", "3.5 ms", "–", "8.5 ms", "–"],
  ["X2 local encoder (bge-small)", "27.6 ms", "–", "778 ms", "–"],
  ["CatBoost prediction", "6.1 ms", "–", "16.1 ms", "–"],
  ["**Whole decision (ours)**", "**39.7 ms**", "**88.3 ms**", "**785 ms**", "**2.37 s**"],
  ["Reference: spaCy extractor (rules policy)", "–", "–", "385 ms", "1.28 s"],
  ["Reference: SLM router's API call", "8.3 s", "14.9 s", "–", "–"],
];

// ---------- text ----------
const F = (name) => path.join(ROOT, name);
const children = [];
const add = (...xs) => xs.flat().forEach((x) => children.push(x));

// Title block
add(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new TextRun({ text: "Text Statistics Know When a Small Model Is Enough: Cost-Aware SLM/LLM Routing for Retrieval-Augmented Generation", bold: true, font: FONT, size: 32 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new TextRun({ text: "Shahd Hammoud (group J4133)", font: FONT, size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "ITMO University, Saint Petersburg, Russia", font: FONT, size: 22, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [new TextRun({ text: "Scientific supervisor: Sergey V. Ivanov", font: FONT, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 280 }, children: [new TextRun({ text: "Scientific consultant: Maxim V. Dunaev", font: FONT, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Abstract", bold: true, font: FONT, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 567, right: 567 }, spacing: { after: 280, line: 240 },
    children: runs(
      "Routing each request between a small language model (SLM) and a large one (LLM) promises lower cost at similar quality. " +
      "In our own preliminary studies on general tasks and at frontier scale, however, routing found little headroom: one strong model was hard to beat. " +
      "We ask whether this changes in a specific setting, retrieval-augmented generation (RAG), where every request carries the retrieved documents. " +
      "We train a single CatBoost regressor on 29 cheap features (text statistics, BM25, similarities from a small local encoder, and the task) to predict the LLM's quality gain over the SLM, normalised by the task's mean LLM quality. " +
      "Dividing the prediction by the task's mean extra cost gives an expected gain per extra dollar, and a threshold chosen per goal decides the route. " +
      "On 691 questions from three RAG tasks (reranking, context compression, question answering) in the SLMFlow framework, under nested grouped cross-validation with 3 seeds, " +
      "the router reaches 84.1% of always-LLM quality at the cost of a rule-based policy (75.5%) and 100.3% at the cost of an SLM-based router (97.1%); " +
      "in both comparisons it is better in all 4,000 group-bootstrap resamples. Keeping 95% of always-LLM quality costs $3.13 instead of $4.96 per 1,000 requests (−37%). " +
      "The decision takes 39.7 ms (median) on a laptop GPU and makes no external API call. Simple text statistics carry most of the signal, and the gain does not transfer between datasets without retraining.",
      { size: 20 }) }),
);

// 1 Introduction
add(
  H1("1  Introduction"),
  P("Large language models (LLMs) are expensive to call, yet many requests in a production pipeline could be served by a much smaller model. " +
    "Routing, that is, deciding per request which model answers, is the natural way to exploit this, and a growing body of work proposes cascades [1, 2], learned routers [3, 4] and, recently, small models that orchestrate frontier models [5, 6] and industrial router-plus-ensemble systems [14]. " +
    "Belcak et al. [7] argue that small language models (SLMs, below roughly 10B parameters) are sufficient for many agentic sub-tasks."),
  P("Our own experience was more sobering. Over three preliminary studies (Section 3), we tried routing among small models on general benchmarks, letting a larger model take over from a failing small agent, and an open reproduction of a frontier-model router. " +
    "Once the evaluation was made honest (pre-registered tests, split oracles, grouped splits), the headroom was small: on general tasks and at frontier scale one strong model was hard to beat by routing."),
  P("Retrieval-augmented generation (RAG) is a different setting. Each request arrives with a query, a set of retrieved documents and a known task, and these carry signal about difficulty before any model is called: " +
    "how long the documents are, how much they overlap with the query, how clearly one document stands out. The tasks are narrow, and the price of the large model differs by task. " +
    "We therefore ask a concrete question: *in a RAG pipeline, can a cheap trained router decide per request between an SLM and an LLM better than existing policies at the same cost?* " +
    "We study this inside SLMFlow [9], an open framework for RAG pipelines that route between an SLM and an LLM and already provides two routing policies, which serve as our references."),
  P("Our contributions are:", { keepNext: true, after: 60 }),
  bullet("**A cost-aware routing formulation.** One regressor predicts the LLM's quality gain normalised by the task's mean LLM quality; dividing by the task's mean extra cost gives an expected gain per extra dollar, and a single threshold serves several operating goals (equal cost, or a quality floor)."),
  bullet("**A leakage-aware evaluation protocol** for small RAG datasets: groups of near-duplicate questions and questions sharing a document, nested threshold selection, and a group bootstrap."),
  bullet("**Results on three RAG tasks.** At equal cost the router improves on the rule-based policy (84.1% vs 75.5% of always-LLM quality) and on the SLM-based router (100.3% vs 97.1%); 95% quality costs 37% less than always using the LLM."),
  bullet("**Analysis**: a feature ablation, SHAP attributions, and the variants that did not help."),
  bullet("**An open implementation**: a routing policy that plugs into SLMFlow, the training script, data, trained model and tests."),
);

// 2 Related work
add(
  H1("2  Related Work"),
  P("**Cascades.** FrugalGPT [1] queries models in order of cost and stops when a scorer accepts the answer. AutoMix [2] lets a small model verify its own output and escalates to a larger model when the self-verification is not confident. " +
    "Cascades decide after a cheap model has answered; our router decides before any generation and calls exactly one model."),
  P("**Learned routers.** RouteLLM [3] learns routers between a strong and a weak model from preference data. Hybrid LLM [4] routes queries between a small and a large model according to a predicted quality difference with a tunable threshold. " +
    "Our target is close in spirit to Hybrid LLM; we differ in dividing the prediction by the task's extra cost, in using cheap non-neural features of the retrieved documents, and in training one router for several RAG tasks with task-specific metrics."),
  P("**Routing among frontier models.** Sakana AI's Fugu [5] trains a small manager model that chooses which frontier model performs each step of a task. GitHub's Copilot Fusion [6] is an industry example of routing among coding agents to reduce cost. " +
    "Our Stage 3 (Section 3) attempted an open version of Fugu. " +
    "Sber AI's CHORUS [14] combines a 9B neural router, which predicts from the task text whether a small model solves the task, with an ensemble of LLMs and a judge; on LLMRouterBench its router keeps 92.7% of GPT-5 quality at 58% lower cost. " +
    "These systems target general tasks and agents and need GPU-served neural routers and large training sets; we address a much smaller problem, one SLM/LLM pair inside RAG pipelines, with a CPU-friendly tree model. " +
    "Note that CHORUS also reports a router above 100% of the large model's quality (RouteLLM, 104.3% of GPT-5), the effect we discuss in Section 6.4."),
  P("**Small language models.** Belcak et al. [7] argue that SLMs below about 10B parameters are the economical default for agentic systems, with larger models used selectively. Our question, when a small model suffices, is the operational side of this argument."),
  P("**SLMFlow.** SLMFlow [9], the MSc work of M. Proskurin, implements RAG pipelines for reranking, context compression and question answering, in which each request is routed between an SLM and an LLM. It ships two policies. " +
    "The *weighted rule-based policy* combines hand-weighted rules over query and document features computed with spaCy and a tokenizer. " +
    "The *SLM routing policy* asks a small model (ministral-3b) to rate the request on a 1–5 scale and routes to the LLM if the rating is at least 4; this costs one extra API call per request. " +
    "We evaluate both exactly as provided, on the same requests, and add a third, trained policy through the same interface. " +
    "For data we additionally use the TechQA subset of RAGBench [8]."),
);

// 3 Preliminary studies
add(
  H1("3  Preliminary Studies"),
  P("This paper is the fourth stage of one line of work (September–December 2026). Each stage asked the same question at a different scale: when does a cheap model suffice, and when is it worth paying for a bigger one? Each stage tested pre-registered hypotheses."),
  P("**Stage 1: routing among small models.** We routed tasks from GSM8K, MBPP, MATH-500, IFEval and HumanEval+ among models of at most 10B parameters and compared with a single 27B model. " +
    "A learned prompt-only router lost to the best simple policy, so the pre-registered test G3 failed; the pool of small models reached 0.832 against 0.910 for the 27B model. " +
    "One finding was confirmed on fresh data: disagreement between models' outputs detects errors (AUC 0.761 vs 0.519, and 0.863 vs 0.611, in two confirmatory comparisons)."),
  P("**Stage 2: small agents.** Extending our scientific consultant's study of small agents [15] (19 open models, 221k episodes), we asked what a larger model adds when a small agent fails mid-task. " +
    "From the same failed state of a 4B agent, a 27B takeover recovered 22.9% of tasks against 11.3% for a 4B retry (+11.6 points, p = 0.0001), and a check-and-assist scheme matched the 27B model at 0.60× its GPU time. " +
    "However, a 9B model alone (44.4%) beat every combined system."),
  P("**Stage 3: an open Fugu.** We tried to reproduce a frontier-model router [5] with open workers on Terminal-Bench 2.1, LiveCodeBench v6, LiveCodeBench Pro, GPQA Diamond and DeepSWE. " +
    "A single open 27B model already tied Fugu on code (LiveCodeBench v6: 92.8 vs 92.9; LiveCodeBench Pro: 87.4 vs 87.8). The honest (split-attempt) routing headroom was at most about 2 points (LiveCodeBench v6 rescue: 93.9, +1.1), " +
    "and on Terminal-Bench the honest oracle gain was −2.3 points (CI −8.1 to +6.4). After about $78 of API spend the direction was stopped; a fully logged dataset of every attempt remains."),
  P("**Lesson.** At frontier scale and on general tasks, one strong model is hard to beat by routing, and only honest, leakage-free evaluation shows it. " +
    "In a specific setting, RAG with retrieved documents, the request itself carries signal about when the small model suffices. We carried the evaluation discipline of Stages 1–3 (grouped splits, nested selection, bootstrap) into the present study."),
);

// 4 Method
add(
  H1("4  Method"),
  H2("4.1  Problem formulation"),
  P("We have *N* requests *i* = 1, …, *N*. Request *i* has a task *t*_{i} ∈ {reranking, compression, QA}, a query and retrieved documents, from which we compute a feature vector *x*_{i}. " +
    "Both models were run on every request, so we know the quality of the SLM and LLM outputs, *q*_{S,i} and *q*_{L,i}, measured with the task's own metric, and their costs *c*_{S,i} and *c*_{L,i} in dollars. " +
    "A policy *π* sends each request to S or L. Let *μ*_{L}(*t*) be the mean LLM quality on task *t*. We report quality as a share of always-LLM quality and cost per 1,000 requests:"),
  equation([[mr("Q(π)="), frac([mr("1")], [mr("N")]), sub("∑", "i"), frac([sub("q", "π(i),i")], [sub("μ", "L"), mr("("), sub("t", "i"), mr(")")])],
    ",      ", [mr("C(π)="), frac([mr("1000")], [mr("N")]), sub("∑", "i"), sub("c", "π(i),i")]]),
  P("By construction, always-LLM has *Q* = 100%. A per-request router can exceed 100% because on some requests the SLM is better (Section 6.4)."),
  H2("4.2  Target and routing score"),
  P("The regressor *f* is trained on the relative quality gain of the LLM,", { keepNext: true }),
  equation([sub("y", "i"), mr("="), frac([sub("q", "L,i"), mr("−"), sub("q", "S,i")], [sub("μ", "L"), mr("("), sub("t", "i"), mr(")")])]),
  P("where *μ*_{L}(*t*) is computed on the training rows only. The normalisation puts the three metrics on one scale, so that one model serves all tasks. At inference, the prediction is divided by the mean extra cost of the LLM for the task, *δ*(*t*), the average of *c*_{L} − *c*_{S} over the training rows of task *t*:", { keepNext: true }),
  equation([[sub("s", "i"), mr("="), frac([mr("f("), sub("x", "i"), mr(")")], [mr("δ("), sub("t", "i"), mr(")")])], ",      route to the LLM if  ", [sub("s", "i"), mr("≥τ")]]),
  P("The score *s*_{i} is an expected relative quality gain per extra dollar. Within one task the ordering of requests equals the ordering of predicted gains; across tasks the score favours spending on requests where the LLM is cheap relative to what it adds. " +
    "We regress the size of the gain instead of classifying \"LLM better or not\", because a router that spends money should prefer large gains to small ones (a classifier variant did not help, Section 7.3)."),
  H2("4.3  Features"),
  P("All features are computed from the request alone, without calling any language model (29 inputs in total):"),
  bullet("**X1, 21 text statistics.** Query statistics (tokens, words, type–token ratio, digits, average word length, question count); context statistics (number of documents, total context tokens, mean, maximum and standard deviation of document length); " +
    "word overlap between the query and each document and BM25 [13] scores of the documents against the query, computed over the request's own documents, each summarised by maximum, mean, minimum, standard deviation and the gap between the top two values. Tokens are counted with tiktoken o200k_base."),
  bullet("**X2, 7 similarity statistics** from a local encoder, BAAI/bge-small-en-v1.5 [12] (maximum input 512 tokens, with its retrieval query instruction): maximum, mean, minimum, standard deviation and top-two gap of the query–document cosine similarities, the number of documents with cosine above 0.6, and the mean document–document cosine."),
  bullet("**Task**, as a categorical feature."),
  H2("4.4  Model and thresholds"),
  P("*f* is a single CatBoost regressor [10] for all tasks (400 iterations, depth 4, learning rate 0.03, L2 regularisation 5, seed 0, task as a categorical feature). " +
    "One trained model yields a whole family of policies indexed by *τ*. We pick *τ* per **goal** on held-out scores: " +
    "*match_rules_cost* and *match_slm_router_cost* take the smallest *τ* (most requests to the LLM) whose cost does not exceed that of the reference policy on the same rows, the SLM router's own call included; " +
    "*quality_90/95/99* take the largest *τ* (cheapest policy) that keeps at least 90/95/99% of always-LLM quality."),
  P("For deployment, out-of-fold scores (mean over 3 seeds of grouped 5-fold cross-validation) select *τ* for each goal, and the final model is trained on all 691 rows; for the 95% goal *τ* = 46.658. " +
    "The policy implements SLMFlow's routing interface, so one instance is registered for all three tasks (Figure 1). It makes no external API call: the encoder runs locally."),
  figure(F("presentation/assets/architecture.png"), 560,
    "The router. X1 text statistics, X2 local-encoder similarities and the task feed one CatBoost model that predicts the LLM's relative quality gain per extra dollar; the request goes to the LLM if the score reaches the threshold *τ*, chosen per goal. Timings are medians on a laptop GPU (Table 2)."),
);

// 5 Setup
add(
  H1("5  Experimental Setup"),
  P("**Data.** We use 691 questions. 534 are synthetic: 300 from SLMFlow's original data and 234 new ones made with the framework's own generator and settings. " +
    "157 come from the TechQA subset of RAGBench [8]; RAGBench stores each of these questions twice (314 rows) with two reference answers, so we merged the twins and averaged the metric. " +
    "By task there are 317 reranking, 217 context-compression and 157 question-answering requests. On 80 of the 691 questions the SLM scores higher than the LLM."),
  P("**Grouping.** Near-duplicate questions (TF-IDF cosine ≥ 0.8) and questions that share a document form one group, giving 668 groups; a group never sits on both sides of a split. " +
    "We introduced grouping after an early RAGBench result turned out to have leaked through the twin rows; that result was withdrawn."),
  P("**Models and costs.** The SLM is ministral-8b. As in the framework's setup, the LLM is qwen3.5-122b on the synthetic data and qwen3.5-35b on RAGBench. " +
    "Cost per request is the real API cost of each model call, reported in dollars per 1,000 requests; for the SLM routing policy we add the cost of its own ministral-3b call."),
  P("**Metrics.** Quality uses the framework's stored metrics only: exact match for reranking and ROUGE-L for context compression and question answering, aggregated as *Q*(*π*) in Eq. (1)."),
  P("**Evaluation protocol.** We run 3 seeds of grouped, stratified 5-fold cross-validation (strata: task × whether the LLM is better). Inside each training part, a grouped 4-fold split produces validation scores, and *τ* is chosen on these alone; " +
    "the test fold is scored once. Every reported number is the mean over the 3 seeds of decisions made by models that never saw the request's group. " +
    "The reference policies are evaluated on the same rows with their stored decisions. To compare policies we draw B = 4,000 group bootstrap resamples and report *P*, the share of resamples in which our quality is higher than the reference's. " +
    "*P* is a bootstrap share, not a p-value; *P* = 1.00 means our router was better in every resample."),
  P("**Hardware.** All features, training and timings run on a laptop with an Intel Core i7-12650H (16 threads), an NVIDIA RTX 4060 Laptop GPU (8 GB) and 16 GB RAM."),
);

// 6 Results
add(
  H1("6  Results"),
  tableCaption("Held-out results on 691 questions (mean of 3 seeds). Quality is the percentage of always-LLM quality on the framework's metrics; cost is the model spend in $ per 1,000 requests. *P* is the share of 4,000 group-bootstrap resamples in which our router has higher quality than the reference."),
  table(["Policy", "Quality", "$ / 1k req.", "Sent to LLM", "P vs rules", "P vs SLM router"], mainRows,
    [3226, 1000, 1150, 1150, 1150, 1350], { separators: [2, 4, 7], boldRows: [4, 5, 6], shadeRows: [4, 5, 6] }),
  P("", { after: 60 }),
  P("Table 1 and Figure 2 summarise the main results. Always using the SLM costs $0.36 per 1,000 requests and gives 57.6% of always-LLM quality; always using the LLM costs $4.96. Random routing at any spend lies on the straight line between these two points (Figure 2)."),
  ...figure(F("docs/figures/pareto.png"), 420,
    "Quality against cost on the 691 held-out questions. The curve traces our router over all thresholds (held-out decisions); dots mark the three goals of Table 1. Diamonds are SLMFlow's two policies; the dashed line is random routing and the dotted line the perfect router."),
  H2("6.1  Equal-cost comparisons"),
  P("At the cost of the rule-based policy ($1.20 vs $1.21 per 1,000 requests), our router reaches **84.1%** of always-LLM quality against 75.5%, sending 21.6% of requests to the LLM against 20.8%. " +
    "At the cost of the SLM routing policy including its own call ($4.62 vs $4.67), it reaches **100.3%** against 97.1%. In both comparisons *P* = 1.00. " +
    "The two references are thus dominated: for the same money, the trained router chooses better which requests need the LLM."),
  H2("6.2  Cost at a fixed quality"),
  P("Keeping 95% of always-LLM quality, the router reaches 95.3% at **$3.13** per 1,000 requests instead of $4.96 for always-LLM, a cost reduction of **37%**, with 59.0% of requests sent to the LLM. " +
    "At this operating point it is better than the rule-based policy (*P* = 1.00) and slightly below the SLM routing policy in quality (95.3% vs 97.1%, *P* = 0.05), while costing $3.13 instead of $4.67."),
  H2("6.3  Latency"),
  P("Table 2 reports the time to make one decision, one request at a time over 200 stored requests after warm-up. On the GPU the whole decision takes 39.7 ms (median). " +
    "On a CPU alone it takes 785 ms, dominated by the encoder on documents of up to 512 tokens each; X1 and CatBoost take 8.5 ms and 16.1 ms. " +
    "For context, the spaCy feature extractor used by the rule-based policy takes 385 ms on CPU, and the extra API call of the SLM routing policy, measured on 851 calls in our runs, takes 8.3 s (median, network included)."),
  tableCaption("Decision latency, one request at a time (200 stored requests, after warm-up). The SLM router's API call (ministral-3b, 851 calls) includes the network; our router makes no external API call."),
  table(["Component", "GPU median", "GPU p90", "CPU median", "CPU p90"], latencyRows, [4226, 1200, 1200, 1200, 1200], { separators: [3, 4] }),
  P("", { after: 60 }),
  H2("6.4  Why quality can exceed 100%"),
  P("The LLM is not better on every request: on 80 of the 691 questions the SLM scores higher. A perfect per-request router would reach 102.6% of always-LLM quality at $3.16, sending 52.8% of requests to the LLM. " +
    "Our router at the SLM router's cost keeps many of those 80 questions on the SLM, which is why it reaches 100.3% while spending less than always-LLM."),
);

// 7 Analysis
add(
  H1("7  Analysis"),
  H2("7.1  Feature ablation"),
  P("Table 3 repeats the full protocol of Section 5 for five feature sets. Removing the encoder features (X1 + task) changes almost nothing: 83.9%, 100.2% and 95.4% at $3.13, against 84.1%, 100.3% and 95.3% at $3.13 for the final model. " +
    "Removing the text statistics (X2 + task) hurts most at low budgets: at the rules' cost quality falls to 75.8% and the advantage over the rule-based policy disappears (*P* = 0.56); 95% quality then costs $3.86. " +
    "Removing the task feature costs a little everywhere (83.6% at the rules' cost; $3.27 for 95%). The task alone, which amounts to a per-task routing rule, gives 74.4% at $1.34 and needs $3.69 for 95%. " +
    "The signal therefore comes mainly from the request's text statistics. Given its CPU cost (Table 2), an X1 + task router is a reasonable lighter option."),
  tableCaption("Ablation under the same protocol (held-out, mean of 3 seeds), for the three goals. The first row is the final model. *P* is the bootstrap share of resamples in which the variant beats the named reference at equal cost."),
  table(["Features", "Quality", "$ / 1k", "P vs rules", "Quality", "$ / 1k", "P vs SLM r.", "Quality", "$ / 1k", "To LLM"], ablRows,
    [1906, 860, 640, 820, 860, 640, 1000, 860, 640, 800],
    { groupHeader: [{ text: "", span: 1 }, { text: "Same cost as rules", span: 3 }, { text: "Same cost as SLM router", span: 3 }, { text: "Keep 95% quality", span: 3 }], shadeRows: [0] }),
  P("", { after: 40 }),
  H2("7.2  What the router looks at"),
  P(`SHAP values [11] of the shipped model (Figure 3) attribute ${pct(shap.group_share["X1 static"])} of the mean absolute contribution to X1, ${pct(shap.group_share["X2 local encoder"])} to X2 and ${pct(shap.group_share["task"])} to the task, consistent with the ablation. ` +
    "The most important single feature is the mean document length in tokens, followed by the gap between the best and second-best query–document word overlap, the spread of document lengths and the total context length. " +
    "In other words, how much text the model must read and whether one document clearly matches the query are the strongest cues for whether the LLM will help."),
  ...figure(F("docs/figures/shap.png"), 380,
    "Mean absolute SHAP value of the twelve most important features of the shipped model, coloured by feature group."),
  H2("7.3  What did not help"),
  P("Several variants were tested under the same nested, grouped protocol and did not improve on the final design: " +
    "(i) X3, scores from Qwen3-0.6B fine-tuned with LoRA (with 1, 4 and 7 output scores, including three \"risk factors\"); " +
    "(ii) the same three factors supplied as perfect hand-labelled inputs; (iii) kNN features from similar training questions; " +
    "(iv) a yes/no classifier (\"is the LLM better?\") instead of regression on the gain; and (v) training on a judge score instead of the task metric. " +
    "Separately, replacing a remote bge-m3 encoder with the local bge-small encoder caused no loss and removed every network call from the router. " +
    "The common thread is that, on this data, richer or learned request representations did not add information beyond cheap statistics of the retrieved text."),
);

// 8 Limitations
add(
  H1("8  Limitations"),
  bullet("**Small data.** 691 questions, three tasks, and one SLM/LLM pair per dataset. The equal-cost gains are clear under the bootstrap, but the exact operating points will move with more data."),
  bullet("**No transfer between datasets.** Trained on the synthetic data and tested on RAGBench, or the reverse, the gain does not carry over. The router must be retrained for a new type of data; the training script does this in about a minute."),
  bullet("**Offline evaluation.** Decisions are evaluated on stored outputs and costs of both models; a live deployment sees provider price changes and output variance that the table does not."),
  bullet("**Latency on CPU.** Without a GPU, the decision takes about 0.8 s (median), dominated by the encoder; the ablation suggests dropping X2 in that case."),
  bullet("**Metrics.** Quality is measured only with the framework's exact match and ROUGE-L, which reward lexical agreement with references."),
);

// 9 Conclusion
add(
  H1("9  Conclusion"),
  P("Three preliminary studies showed that on general tasks and at frontier scale, routing finds little honest headroom. In RAG the picture is different: the retrieved documents tell a cheap model a great deal about when the SLM suffices. " +
    "A single CatBoost regressor on 29 request features, scoring the expected quality gain per extra dollar, beats both of SLMFlow's policies at equal cost (84.1% vs 75.5% and 100.3% vs 97.1% of always-LLM quality, *P* = 1.00) " +
    "and keeps 95% of always-LLM quality for 37% less money, deciding in about 40 ms on a laptop GPU without any external call. " +
    "In this setting, whether the small model is enough depends on observable properties of the request, chiefly the amount of retrieved text and how clearly one document matches the query, and a cheap trained router can read them. " +
    "Future work is a larger, multi-source dataset to address transfer between datasets, and live evaluation in a running pipeline."),
);

// Back matter
add(
  H1("Acknowledgements"),
  P("We thank Mikhail Proskurin for the SLMFlow framework and its data, on which this work builds, our scientific supervisor, Sergey V. Ivanov, and our scientific consultant, Maxim V. Dunaev, for guidance and code review."),
  H1("Code and Data Availability"),
  P("Code, data, the trained model and tests are available at https://github.com/shahdhammoud/cost-aware-rag-router. " +
    "The repository's 32 tests check, among other things, that retraining from scratch reproduces the shipped thresholds and predictions and that the full held-out evaluation reproduces the numbers of Table 1."),
  H1("References"),
);

const refs = [
  "L. Chen, M. Zaharia, J. Zou. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176, 2023.",
  "P. Aggarwal et al. AutoMix: Automatically Mixing Language Models. arXiv:2310.12963, 2023.",
  "I. Ong et al. RouteLLM: Learning to Route LLMs with Preference Data. arXiv:2406.18665, 2024.",
  "D. Ding et al. Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing. ICLR 2024. arXiv:2404.14618.",
  "Sakana AI. Fugu technical report. arXiv:2606.21228, 2026.",
  "GitHub. Copilot Fusion. GitHub Blog (blog.github.com), 2026.",
  "P. Belcak et al. Small Language Models are the Future of Agentic AI. arXiv:2506.02153, 2025.",
  "R. Friel et al. RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems. arXiv:2407.11005, 2024.",
  "M. Proskurin. itmo_slm_flow (SLMFlow): SLM/LLM routing for RAG pipelines. ITMO University, MSc project, 2026. https://github.com/MikhaelProskurin/itmo_slm_flow",
  "L. Prokhorenkova et al. CatBoost: Unbiased Boosting with Categorical Features. NeurIPS 2018.",
  "S. M. Lundberg, S.-I. Lee. A Unified Approach to Interpreting Model Predictions. NeurIPS 2017.",
  "S. Xiao et al. C-Pack: Packaged Resources to Advance General Chinese Embedding. arXiv:2309.07597, 2023.",
  "S. Robertson, H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 2009.",
  "Sber AI (R&D NLP SberAI). One LLM is good, but CHORUS is better [in Russian]. Habr, 15 Dec 2026. https://habr.com/ru/companies/sberbank/articles/1120294/ (code: https://github.com/ai-forever/CHORUS)",
  "M. Dunaev. When Does a Small Model Pay? A Pre-Registered Study of Escalation, Harness Routing and Delegation for Agentic Small Language Models. Preprint, 2026. https://github.com/Mawwlle/slm-agents",
];
refs.forEach((r, i) => children.push(new Paragraph({
  alignment: AlignmentType.LEFT, spacing: { after: 50, line: 240 }, indent: { left: 454, hanging: 454 },
  children: [new TextRun({ text: `[${i + 1}]`, font: FONT, size: 20 }), new TextRun({ children: [new Tab()], font: FONT, size: 20 }), new TextRun({ text: r, font: FONT, size: 20 })],
  tabStops: [{ type: TabStopType.LEFT, position: 454 }],
})));

// ---------- document ----------
const doc = new Document({
  creator: "Shahd Hammoud",
  title: "Text Statistics Know When a Small Model Is Enough: Cost-Aware SLM/LLM Routing for Retrieval-Augmented Generation",
  styles: {
    default: { document: { run: { font: FONT, size: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "000000" },
        paragraph: { spacing: { before: 260, after: 110 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true, color: "000000" },
        paragraph: { spacing: { before: 160, after: 70 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote " + OUT); });
