"""Build the 5-minute defence deck by filling in the ITMO "Technological project 2.0" template.

The template's masters, layouts, logo, white background, fonts, title positions and slide numbers are kept; only the
instruction/example content of each slide is replaced. Run from the repo root:

    python presentation/build_deck.py "<path to Технологический проект 2.0.pptx>" presentation/defence_deck.pptx
"""

import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
EMU = 914400  # per inch
ACCENT, DARK, MUTED, LIGHT, BLUE = "7A1FD1", "1A1A1A", "5F5F5F", "F3EEF9", "0072B2"
_id = [1000]


def nid() -> int:
    _id[0] += 1
    return _id[0]


def E(inches: float) -> int:
    return int(round(inches * EMU))


# ---------------------------------------------------------------- XML builders
def run(text, sz=14, b=False, i=False, color=DARK, font=None):
    f = f'<a:latin typeface="{font}"/><a:cs typeface="{font}"/>' if font else ""
    return (f'<a:r><a:rPr lang="en-US" sz="{int(sz * 100)}" b="{int(b)}" i="{int(i)}" dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{f}</a:rPr><a:t>{escape(text)}</a:t></a:r>')


def para(runs, bullet=False, after=4, before=0, align="l", line=100):
    if isinstance(runs, (list, tuple)):
        runs = "".join(runs)
    elif not runs.startswith("<a:r>"):
        runs = run(runs)
    bu = ('<a:buClr><a:srgbClr val="7A1FD1"/></a:buClr><a:buSzPct val="100000"/><a:buFont typeface="Arial"/>'
          '<a:buChar char="•"/>') if bullet else "<a:buNone/>"
    ind = ' marL="228600" indent="-228600"' if bullet else ' marL="0" indent="0"'
    return (f'<a:p><a:pPr{ind} algn="{align}"><a:lnSpc><a:spcPct val="{line * 1000}"/></a:lnSpc>'
            f'<a:spcBef><a:spcPts val="{before * 100}"/></a:spcBef><a:spcAft><a:spcPts val="{after * 100}"/></a:spcAft>'
            f'{bu}</a:pPr>{runs}</a:p>')


def textbox(x, y, w, h, paras, fill=None, anchor="t", inset=0.08, name="Text"):
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
    geom = "roundRect" if fill else "rect"
    adj = '<a:avLst><a:gd name="adj" fmla="val 6000"/></a:avLst>' if fill else "<a:avLst/>"
    ins = E(inset)
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{nid()}" name="{name} {_id[0]}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{geom}">{adj}</a:prstGeom>{fill_xml}<a:ln><a:noFill/></a:ln></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{ins}" tIns="{ins}" rIns="{ins}" bIns="{ins}" anchor="{anchor}">'
            f'<a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>')


def picture(rid, x, y, w, h, name="Picture", descr=""):
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{nid()}" name="{name} {_id[0]}" descr="{escape(descr)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')


def table(x, y, col_w, rows, sz=11, row_h=0.36, header_fill="EFE7FA", bold_col=None, highlight_col=None):
    """rows[0] is the header. Thin grey borders like the template's example table."""
    border = ''.join(f'<a:{s}><a:ln w="9525"><a:solidFill><a:srgbClr val="BFBFBF"/></a:solidFill></a:ln></a:{s}>'
                     .replace(f'<a:{s}><a:ln', f'<a:ln{s[0].upper()}').replace('</a:ln></a:' + s + '>', f'</a:ln{s[0].upper()}>')
                     for s in ("l", "r", "t", "b"))

    def cell(t, hdr, col):
        b = hdr or (bold_col is not None and col == bold_col)
        color = ACCENT if (highlight_col is not None and col == highlight_col and not hdr) else DARK
        fill = f'<a:solidFill><a:srgbClr val="{header_fill}"/></a:solidFill>' if hdr else ""
        return (f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{para(run(t, sz, b=b or color == ACCENT, color=color), after=0)}'
                f'</a:txBody><a:tcPr marL="68580" marR="68580" marT="34290" marB="34290" anchor="ctr">{border}{fill}</a:tcPr></a:tc>')

    grid = "".join(f'<a:gridCol w="{E(w)}"/>' for w in col_w)
    body = "".join(f'<a:tr h="{E(row_h)}">' + "".join(cell(t, r == 0, c) for c, t in enumerate(row)) + "</a:tr>"
                   for r, row in enumerate(rows))
    return (f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{nid()}" name="Table {_id[0]}"/><p:cNvGraphicFramePr>'
            f'<a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(sum(col_w))}" cy="{E(row_h * len(rows))}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl>'
            f'<a:tblPr firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{body}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')


def stat(x, y, w, big, small, sub=""):
    paras = [para(run(big, 30, b=True, color=ACCENT), after=0),
             para(run(small, 12, color=DARK), after=0)]
    if sub:
        paras.append(para(run(sub, 11, color=MUTED), after=0))
    return textbox(x, y, w, 1.25, paras, fill=LIGHT, inset=0.12, name="Stat")


# ---------------------------------------------------------------- slide content
REPO = "github.com/shahdhammoud/cost-aware-rag-router"


def s_title():
    return {
        "top": "[Programme / field of study]",
        "title": "Cost-aware routing between small and large language models in RAG pipelines",
        "people": [("Student:", True), ("[Full name], group [J4xxx]", False), ("", False),
                   ("Supervisor:", True), ("[Full name], [degree, position]", False), ("", False),
                   ("Scientific consultant:", True), ("[Full name], [degree, position]", False)],
        "notes": ("Good afternoon. My project is a trained router that decides, for every request in a RAG pipeline, "
                  "whether a cheap small language model can answer, or whether it is worth paying for a large one."),
    }


def s_task():
    left = [
        para([run("Problem. ", 14, b=True), run("In a RAG pipeline every request is usually sent to a large model (LLM), "
              "even when a small one (SLM) would answer just as well. The LLM costs ~14× more: $4.96 vs $0.36 per "
              "1,000 requests.", 14)], after=8),
        para([run("Why existing solutions are not enough. ", 14, b=True),
              run("In the itmo_slm_flow framework, the rules policy is cheap but keeps only 75.5% of LLM quality; the "
                  "SLM-router policy keeps 97.1% but pays for an extra model call on every request.", 14)], after=8),
        para([run("What to build. ", 14, b=True),
              run("A trained router that decides per request — SLM or LLM — from the query and the retrieved "
                  "documents, and plugs into the existing pipeline.", 14)], after=8),
    ]
    func = [para(run("Functional requirements", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "Route each request (task, query, documents) to SLM or LLM",
            "One router for all 3 tasks: reranking, context compression, QA",
            "Tunable goal: match a budget, or keep 90 / 95 / 99% quality",
            "Drop-in policy for itmo_slm_flow's LMRouter"]]
    nonf = [para(run("Non-functional requirements", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "Decision < 100 ms on GPU; no external API call",
            "Reproducible training and evaluation; pinned dependencies",
            "Automated tests"]]
    succ = [para(run("Success criteria", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "Higher quality than both existing policies at equal cost (held-out, bootstrap P ≥ 0.95)",
            "≥ 95% of LLM quality at a lower cost than always-LLM"]]
    shapes = (textbox(0.46, 1.3, 6.1, 5.4, left)
              + textbox(6.85, 1.3, 6.0, 1.75, func, fill=LIGHT, inset=0.12)
              + textbox(6.85, 3.2, 6.0, 1.35, nonf, fill=LIGHT, inset=0.12)
              + textbox(6.85, 4.7, 6.0, 1.45, succ, fill=LIGHT, inset=0.12))
    notes = ("The problem: a RAG pipeline usually sends every request to the large model, and that is about fourteen "
             "times more expensive than the small one. Mikhail Proskurin's framework itmo_slm_flow already has two "
             "routing policies. The rules policy is cheap but loses a quarter of the quality; the SLM-router policy keeps "
             "quality but makes an extra model call per request. My goal was a trained router with clear requirements: "
             "one model for all three tasks, a tunable goal, no external calls, fast decisions, reproducible and tested. "
             "Success means: better quality than both policies at the same cost, and 95% quality cheaper than always-LLM.")
    return shapes, notes


def s_existing():
    rows = [["Solution", "How it decides", "Extra model call", "Trained", "Gap for this task"],
            ["Rules policy (itmo_slm_flow)", "weighted rules over query features", "no", "no", "75.5% quality at $1.21 / 1k"],
            ["SLM-router policy (itmo_slm_flow)", "a small LLM rates difficulty 1–5", "yes", "no", "pays for its own call (~8 s)"],
            ["FrugalGPT, AutoMix", "cascade: answer small, verify, escalate", "yes", "partly", "pays for both models on escalation"],
            ["RouteLLM, Hybrid LLM", "learned router from preference data", "no", "yes", "general chat; ignores documents and price"],
            ["Sakana Fugu, Copilot Fusion", "router among frontier models", "–", "yes", "needs frontier models and a large budget"],
            ["Sber CHORUS (Dec 2026)", "9B LLM router + panel of LLMs with a judge", "yes (9B)", "yes", "general tasks; GPU and 10k training tasks"],
            ["This work", "CatBoost on query + document statistics; predicts LLM gain per extra $", "no", "yes",
             "needs in-domain labels (691 questions)"]]
    shapes = table(0.46, 1.25, [2.75, 3.6, 1.3, 0.9, 3.85], rows, sz=11, row_h=0.37, bold_col=0)
    stages = [("Stage 1 · Sep–Nov", "Routing among small models", "prompt-only router lost to a simple policy"),
              ("Stage 2 · Nov", "Small agents", "a 9B model alone beat every combination"),
              ("Stage 3 · Nov–Dec", "Open Fugu", "one open 27B ties Fugu on code; headroom ≤ 2 pts"),
              ("Stage 4 · Dec", "Router for RAG", "request + documents carry the signal → win")]
    x = 0.46
    shapes += textbox(0.46, 4.5, 12.4, 0.4, [para(run("How we arrived at this approach (4 stages, 28 Sep – 14 Dec)",
                                                         13, b=True), after=0)])
    for k, (a, b, c) in enumerate(stages):
        last = k == 3
        shapes += textbox(x, 4.95, 2.95, 1.3, [para(run(a, 11, color=MUTED), after=1),
                                                para(run(b, 13, b=True, color=ACCENT if last else DARK), after=2),
                                                para(run(c, 11), after=0)],
                          fill="EFE7FA" if last else "F2F2F2", inset=0.1)
        if not last:
            shapes += textbox(x + 2.95, 5.35, 0.18, 0.4, [para(run("›", 18, b=True, color=MUTED), after=0)], inset=0)
        x += 3.15
    notes = ("Existing solutions fall into four groups. The framework's own two policies; cascades such as FrugalGPT, "
             "which pay for both models when they escalate; learned routers such as RouteLLM, built for general chat "
             "and blind to retrieved documents and prices; and frontier-scale routers such as Sakana's Fugu or "
             "GitHub's Copilot Fusion. The topic is current: on 15 December Sber AI released CHORUS, a 9-billion-parameter "
             "router plus an ensemble of models; it solves a much bigger problem than ours. I did not start here. Over three earlier stages I tried routing among small "
             "models, small agents, and an open version of Fugu. The honest finding was that on general tasks one strong "
             "model is hard to beat, and we had no budget for frontier routing. But in RAG the request itself — the "
             "question and the retrieved documents — tells a lot about when a small model is enough. That is the approach.")
    return shapes, notes


def s_arch():
    shapes = picture("rIdA", 0.46, 1.15, 8.6, 3.28, "Architecture", "Router architecture")
    own = [para(run("Own development", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "Python package ragroute: features (X1, BM25, local encoder X2), policy, training, nested evaluation, CLI",
            "Labelled data: both models run on all 691 questions (234 new synthetic + all RAGBench TechQA)",
            "Integration: PR #1 merged, PR #2 open in itmo_slm_flow",
            "32 automated tests, analysis scripts, report"]]
    dec = [para(run("Key decisions", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "Target = LLM quality gain per extra dollar (regression, not yes/no)",
            "One model for all tasks; goal set only by the threshold τ",
            "Local encoder → no network calls in the router",
            "Grouped splits: duplicates never leak across folds"]]
    rep = [para(run("Run and reproduce", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 11, font="Courier New"), after=1) for t in [
            "pip install -e \".[dev]\"", "pytest -m \"not slow\"", "python scripts/train.py --evaluate", "ragroute --examples 4"]] + [
        para(run("Artifacts", 14, b=True, color=ACCENT), before=8, after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "models/: trained CatBoost + thresholds (JSON)", "data/: 691 labelled questions (parquet)",
            "pinned dependencies (pyproject.toml)"]]
    shapes += textbox(9.25, 1.2, 3.6, 3.25, rep, fill=LIGHT, inset=0.14)
    shapes += textbox(0.46, 4.6, 6.15, 1.95, own, fill=LIGHT, inset=0.12)
    shapes += textbox(6.75, 4.6, 6.1, 1.95, dec, fill=LIGHT, inset=0.12)
    notes = ("The architecture is deliberately small. For each request we compute twenty-one text statistics — lengths, "
             "word overlap, BM25 over the request's own documents — plus seven similarity features from a small local "
             "encoder, and the task name. One CatBoost model predicts how much quality the large model would add per "
             "extra dollar. If that score is above a threshold, the request goes to the large model. The threshold is the "
             "only thing that changes between goals. Everything here is my own work: the data labelling, the package, "
             "training and evaluation, the integration pull requests and the tests. It installs with one command and "
             "the evaluation reproduces the reported numbers.")
    return shapes, notes


def s_tests():
    rows = [["Metric (691 held-out questions)", "Rules policy", "SLM-router policy", "This router"],
            ["Quality at $1.21 / 1k (rules' cost)", "75.5%", "–", "84.1%"],
            ["Quality at $4.67 / 1k (SLM-router cost)", "–", "97.1%", "100.3%"],
            ["Cost to keep 95% quality, $ / 1k", "always LLM: 4.96", "", "3.13 (−37%)"],
            ["Decision time, median", "385 ms (CPU)", "8.3 s (API call)", "40 ms GPU / 0.79 s CPU"],
            ["Extra model calls per request", "0", "1", "0"]]
    shapes = table(0.46, 1.2, [2.9, 1.45, 1.6, 1.85], rows, sz=11, row_h=0.42, highlight_col=3)
    shapes += picture("rIdP", 8.45, 1.1, 4.45, 2.89, "Pareto", "Quality vs cost")
    tests = [para(run("Testing", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "32 pytest tests: units, features, policy, evaluation, CLI, integration",
            "All 691 per-request decisions = offline model; evaluation reproduces the quality and cost numbers",
            "Retraining from scratch reproduces the shipped model",
            "Inside itmo_slm_flow's LMRouter: 20/20 routes match; clean install from pinned versions passes"]]
    proto = [para(run("Protocol and conditions", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "3 seeds × grouped 5-fold; τ chosen on inner folds only; test fold scored once",
            "Group bootstrap (B = 4000): P(ours better) = 1.00 against both policies",
            "Quality = framework's own metrics (exact match, ROUGE-L); cost = real API prices",
            "Hardware: i7-12650H, RTX 4060 Laptop 8 GB; one request at a time"]]
    shapes += textbox(0.46, 4.15, 6.15, 2.4, tests, fill=LIGHT, inset=0.12)
    shapes += textbox(6.75, 4.15, 6.1, 2.4, proto, fill=LIGHT, inset=0.12)
    notes = ("Here are the results, all on held-out data. At exactly the rules policy's cost, the router keeps 84.1% of "
             "large-model quality instead of 75.5%. At the SLM-router's cost it reaches 100.3% instead of 97.1% — above "
             "100% because on 80 questions the small model is actually better, and the router keeps them there. To keep "
             "95% quality it costs $3.13 instead of $4.96 per thousand requests: 37% less. The decision takes about 40 "
             "milliseconds on a GPU and needs no extra call. Thresholds are chosen only on inner folds, splits are grouped "
             "so duplicates cannot leak, and in every bootstrap resample we beat both policies. Thirty-two tests check "
             "the components, reproduce these numbers, and run the router inside the real framework.")
    return shapes, notes


def s_proto():
    shapes = picture("rIdC", 0.46, 1.2, 7.0, 3.58, "CLI demo", "Terminal output of the ragroute CLI")
    shapes += textbox(0.46, 4.9, 7.0, 0.6, [para(run("ragroute CLI on stored questions: decision, score vs threshold, "
                                                         "latency, and the stored quality of both models.", 11,
                                                         i=True, color=MUTED), after=0)])
    works = [para(run("Works today", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "pip-installable package with a CLI (ragroute) and a Python API: policy.route(task, query, docs)",
            "Drop-in policy for itmo_slm_flow (PR #2)",
            "Retraining on new data: scripts/train.py, about 1 minute"]]
    scen = [para(run("Scenarios", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "3 RAG tasks: reranking, context compression, QA",
            "5 goals: match rules cost, match SLM-router cost, keep 90 / 95 / 99%"]]
    lim = [para(run("Limitations", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "Trained on 691 questions; does not transfer between datasets: retrain for new data",
            "CPU-only decision ≈ 0.8 s (encoder); 40 ms on GPU",
            "Tested on one hardware configuration"]]
    shapes += textbox(7.6, 1.2, 5.25, 1.75, works, fill=LIGHT, inset=0.12)
    shapes += textbox(7.6, 3.1, 5.25, 1.2, scen, fill=LIGHT, inset=0.12)
    shapes += textbox(7.6, 4.45, 5.25, 1.75, lim, fill=LIGHT, inset=0.12)
    notes = ("This is the working prototype. The package installs with pip and has a command-line tool and a Python API: "
             "give it the task, the question and the documents, and it returns the route, the score and the latency. "
             "Here it routes four stored questions on the GPU in a few tens of milliseconds. The same class works as a "
             "policy inside itmo_slm_flow, and it is submitted as a pull request. Limitations: the data is small, the "
             "router does not transfer between datasets so it must be retrained for a new domain — which takes about a "
             "minute — and on CPU the encoder makes a decision take about 0.8 seconds.")
    return shapes, notes


def s_results():
    shapes = (stat(0.46, 1.2, 4.0, "84.1% vs 75.5%", "quality at the rules policy's cost")
              + stat(4.66, 1.2, 4.0, "100.3% vs 97.1%", "quality at the SLM-router policy's cost")
              + stat(8.86, 1.2, 4.0, "−37% cost", "for 95% of LLM quality ($3.13 vs $4.96 / 1k)"))
    done = [para(run("Developed and tested", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "A trained, cost-aware SLM/LLM router for RAG: package, CLI, integration with itmo_slm_flow",
            "All requirements met: beats both policies at equal cost (P = 1.00); 95% quality at −37% cost; "
            "40 ms on GPU; no API calls; reproducible; 32 tests",
            "Labelled dataset of 691 questions with both models' quality and cost"]]
    links = [para(run("Links", 14, b=True, color=ACCENT), after=4)] + [
        para([run(a, 12, b=True), run(b, 12)], after=3) for a, b in [
            ("Repository (README, run instructions, tests): ", REPO),
            ("Technical report: ", "docs/REPORT.md   ·   Article: docs/ARTICLE.md"),
            ("Paper: ", "paper/paper.pdf"),
            ("Pull request: ", "github.com/MikhaelProskurin/itmo_slm_flow/pull/2")]]
    nxt = [para([run("Next step: ", 14, b=True, color=ACCENT),
                 run("more labelled data across domains, so that one router transfers to new RAG data without retraining.", 13)],
                after=0)]
    shapes += textbox(0.46, 2.7, 6.15, 2.0, done, fill=LIGHT, inset=0.12)
    shapes += textbox(6.75, 2.7, 6.1, 2.0, links, fill=LIGHT, inset=0.12)
    shapes += textbox(0.46, 4.95, 12.4, 0.75, nxt, fill="EFE7FA", inset=0.14, anchor="ctr")
    notes = ("To sum up: I built and tested a trained, cost-aware router for RAG pipelines. It beats both existing "
             "policies at the same cost, keeps 95% of large-model quality for 37% less money, decides in about 40 "
             "milliseconds without any external call, and is reproducible and covered by tests. The repository, the "
             "technical report, an article, a paper and the pull request are linked here. The next step is more data "
             "across domains, so that one router transfers to new data without retraining. Thank you.")
    return shapes, notes


def s_extra():
    shapes = picture("rIdS", 0.46, 1.2, 5.6, 3.68, "SHAP", "Feature importance")
    rows = [["Features (same protocol)", "@ rules cost", "@ SLM-router cost", "95%: $ / 1k"],
            ["X1 + X2 + task (final)", "84.1%", "100.3%", "3.13"],
            ["X1 + task", "83.9%", "100.2%", "3.13"],
            ["X1 + X2 (no task)", "83.6%", "100.1%", "3.27"],
            ["X2 + task", "75.8%", "99.2%", "3.86"],
            ["task only", "74.4%", "98.2%", "3.69"]]
    shapes += table(6.35, 1.2, [2.6, 1.15, 1.55, 1.2], rows, sz=11, row_h=0.4)
    notes_box = [para(run("What the analysis shows", 14, b=True, color=ACCENT), after=4)] + [
        para(run(t, 12), bullet=True, after=2) for t in [
            "Simple text statistics (X1) carry most of the signal: 84% of SHAP; X1 + task alone ≈ the final model",
            "The encoder (X2) adds little quality but most of the CPU latency → an X1-only variant suits CPU deployment",
            "Tried and did not help: Qwen3-0.6B + LoRA scores, hand-labelled risk factors, kNN features, "
            "a yes/no classifier, judge-score target"]]
    shapes += textbox(6.35, 3.85, 6.5, 2.1, notes_box, fill=LIGHT, inset=0.12)
    notes = ("Backup slide: component analysis. SHAP and an ablation with the same protocol show that simple text "
             "statistics carry most of the signal; the encoder adds little quality but most of the CPU time. Several "
             "heavier ideas, including a fine-tuned Qwen model, did not help under the strict protocol.")
    return shapes, notes


# ---------------------------------------------------------------- assembly
def set_title(xml, text):
    return re.sub(r'(<p:ph type="title"/>.*?<a:p>.*?<a:t>)[^<]*(</a:t></a:r>)', lambda m: m.group(1) + escape(text) + m.group(2),
                  xml, count=1, flags=re.S)


def replace_body(xml, shapes):
    """Drop every shape except the title and slide-number placeholders, then append ours."""
    tree_start = xml.index("<p:spTree>")
    tree_end = xml.index("</p:spTree>")
    tree = xml[tree_start:tree_end]
    head_end = tree.index("</p:grpSpPr>") + len("</p:grpSpPr>")
    kept = [m.group(0) for m in re.finditer(r"<p:sp>.*?</p:sp>", tree, re.S)
            if '<p:ph type="title"/>' in m.group(0) or 'type="sldNum"' in m.group(0)]
    return xml[:tree_start] + tree[:head_end] + "".join(kept) + shapes + xml[tree_end:]


def set_notes(un: Path, notes_file: str, text: str):
    p = un / "ppt/notesSlides" / notes_file
    x = p.read_text(encoding="utf-8")
    m = re.search(r'(<p:sp>(?:(?!</p:sp>).)*?<p:ph type="body"[^>]*/>.*?<p:txBody>.*?<a:lstStyle/>)(.*?)(</p:txBody>)', x, re.S)
    if not m:
        m = re.search(r'(<p:sp>(?:(?!</p:sp>).)*?<p:ph[^>]*idx="1"[^>]*/>.*?<p:txBody>.*?(?:<a:lstStyle/>)?)(.*?)(</p:txBody>)', x, re.S)
    p.write_text(x[:m.start(2)] + para(run(text, 12)) + x[m.end(2):], encoding="utf-8")


def add_image_rel(un: Path, slide: str, rid: str, src: Path):
    media = un / "ppt/media" / ("rr_" + src.name)
    shutil.copy(src, media)
    rels = un / "ppt/slides/_rels" / f"{slide}.rels"
    x = rels.read_text(encoding="utf-8")
    x = x.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/'
                                      f'2006/relationships/image" Target="../media/{media.name}"/></Relationships>')
    rels.write_text(x, encoding="utf-8")


def main(template: str, out: str):
    tmp = Path(tempfile.mkdtemp())
    un = tmp / "un"
    zipfile.ZipFile(template).extractall(un)
    ct = un / "[Content_Types].xml"
    c = ct.read_text(encoding="utf-8")
    if 'Extension="png"' not in c:
        c = c.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
        ct.write_text(c, encoding="utf-8")

    # 1. remove the instruction slide (first entry of the slide list); keep everything else in template order
    pres = un / "ppt/presentation.xml"
    px = pres.read_text(encoding="utf-8")
    px = re.sub(r'<p:sldId id="256" r:id="rId6"/>', "", px, count=1)
    pres.write_text(px, encoding="utf-8")

    sl = lambda n: un / "ppt/slides" / f"slide{n}.xml"

    # 2. title slide (template slide 2)
    t = s_title()
    x = sl(2).read_text(encoding="utf-8")
    x = x.replace("Направление подготовки", escape(t["top"]))
    people = "".join(para(run(a, 16, b=b, color="FFFFFF"), after=0) for a, b in t["people"])
    x = re.sub(r'(<p:ph idx="4294967295" type="subTitle"/>.*?<a:lstStyle/>).*?(</p:txBody>)',
               lambda m: m.group(1) + people + m.group(2), x, count=1, flags=re.S)
    x = re.sub(r'(<p:ph idx="4294967295" type="ctrTitle"/>.*?<a:lstStyle/>).*?(</p:txBody>)',
               lambda m: m.group(1) + para(run(t["title"], 34, b=True, color="FFFFFF"), align="ctr", line=95) + m.group(2),
               x, count=1, flags=re.S)
    sl(2).write_text(x, encoding="utf-8")
    set_notes(un, "notesSlide2.xml", t["notes"])

    # 3. content slides: (template slide, English title, builder, images)
    A = ROOT / "presentation/assets"
    F = ROOT / "docs/figures"
    plan = [(3, "Technological task and solution requirements", s_task, {}),
            (4, "Existing solutions and proposed approach", s_existing, {}),
            (5, "Architecture and own development", s_arch, {"rIdA": A / "architecture.png"}),
            (6, "Testing of functionality and efficiency", s_tests, {"rIdP": F / "pareto.png"}),
            (7, "Working prototype and practical applicability", s_proto, {"rIdC": A / "cli_demo.png"}),
            (8, "Development results", s_results, {}),
            (10, "Additional slides", s_extra, {"rIdS": F / "shap.png"})]
    for n, title, build, images in plan:
        shapes, notes = build()
        x = sl(n).read_text(encoding="utf-8")
        x = replace_body(set_title(x, title), shapes)
        # drop the template's animations (their targets were removed)
        x = re.sub(r"<p:timing>.*?</p:timing>", "", x, flags=re.S)
        # template quirk: slide 4 has a static "3" before the slide-number field
        x = x.replace('<a:r><a:rPr lang="ru-RU"/><a:t>3</a:t></a:r><a:fld', '<a:fld')
        sl(n).write_text(x, encoding="utf-8")
        for rid, src in images.items():
            add_image_rel(un, f"slide{n}.xml", rid, src)
        notes_file = re.search(r'notesSlides/(notesSlide\d+\.xml)', (un / f"ppt/slides/_rels/slide{n}.xml.rels").read_text()).group(1)
        set_notes(un, notes_file, notes)

    # 4. final slide: translate the layout's "thank you" text
    lay = un / "ppt/slideLayouts/slideLayout3.xml"
    lay.write_text(lay.read_text(encoding="utf-8").replace("<a:t>Спасибо</a:t>", "<a:t>Thank you</a:t>")
                   .replace("<a:t>за внимание!</a:t>", "<a:t>for your attention!</a:t>"), encoding="utf-8")
    nf = re.search(r'notesSlides/(notesSlide\d+\.xml)', (un / "ppt/slides/_rels/slide9.xml.rels").read_text()).group(1)
    set_notes(un, nf, "Thank you. I am happy to answer questions.")

    out_p = Path(out).resolve()
    out_p.unlink(missing_ok=True)
    with zipfile.ZipFile(out_p, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(un.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(un).as_posix())
    print("wrote", out_p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
