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
    bu = ('<a:buClr><a:srgbClr val="1A1A1A"/></a:buClr><a:buSzPct val="100000"/><a:buFont typeface="Arial"/>'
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
# Reviewer feedback (Dec 2026): large type, minimum text, monochrome, read top to bottom, no stat call-outs,
# tables with methods in rows and metrics in columns.
REPO = "github.com/shahdhammoud/cost-aware-rag-router"
GREY = "F2F2F2"


def box(x, y, w, h, paras, border=DARK, fill="FFFFFF", anchor="ctr", inset=0.1):
    """Rectangle with a thin dark outline (diagram node)."""
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{nid()}" name="Box {_id[0]}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            f'<a:ln w="19050"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{E(inset)}" tIns="{E(inset)}" rIns="{E(inset)}" bIns="{E(inset)}" '
            f'anchor="{anchor}"><a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>')


def arrow(x1, y1, x2, y2):
    flip = ' flipV="1"' if y2 < y1 else ""
    return (f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{nid()}" name="Arrow {_id[0]}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr><a:xfrm{flip}><a:off x="{E(min(x1, x2))}" y="{E(min(y1, y2))}"/>'
            f'<a:ext cx="{E(abs(x2 - x1))}" cy="{E(abs(y2 - y1))}"/></a:xfrm>'
            f'<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom>'
            f'<a:ln w="22225"><a:solidFill><a:srgbClr val="{DARK}"/></a:solidFill><a:tailEnd type="triangle" w="med" len="med"/></a:ln>'
            f'</p:spPr></p:cxnSp>')


def mtable(x, y, col_w, rows, sz=18, row_h=0.6, head_h=None, bold_row=None):
    """Monochrome table: grey header, thin borders, first column left-aligned, numbers centred."""
    def border(side):
        return (f'<a:ln{side} w="9525"><a:solidFill><a:srgbClr val="A6A6A6"/></a:solidFill></a:ln{side}>')
    borders = "".join(border(s) for s in "LRTB")

    def cell(t, r, c):
        hdr = r == 0
        b = hdr or r == bold_row
        fill = f'<a:solidFill><a:srgbClr val="{GREY}"/></a:solidFill>' if hdr else ""
        size = sz - 2 if hdr else sz
        return (f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>'
                f'{para(run(t, size, b=b), after=0, align="l" if c == 0 else "ctr")}</a:txBody>'
                f'<a:tcPr marL="91440" marR="91440" marT="45720" marB="45720" anchor="ctr">{borders}{fill}</a:tcPr></a:tc>')

    grid = "".join(f'<a:gridCol w="{E(w)}"/>' for w in col_w)
    hh = head_h or row_h
    body = "".join(f'<a:tr h="{E(hh if r == 0 else row_h)}">' + "".join(cell(t, r, c) for c, t in enumerate(row)) + "</a:tr>"
                   for r, row in enumerate(rows))
    total_h = hh + row_h * (len(rows) - 1)
    return (f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{nid()}" name="Table {_id[0]}"/><p:cNvGraphicFramePr>'
            f'<a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(sum(col_w))}" cy="{E(total_h)}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl>'
            f'<a:tblPr firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{body}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')


def bullets(items, sz=22, after=10):
    return [para(run(t, sz), bullet=True, after=after) for t in items]


def heading(t, sz=24, before=0):
    return para(run(t, sz, b=True), after=6, before=before)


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
    paras = [heading("Problem")] + bullets([
        "Large language models are the industry standard in RAG: they answer well, but every request is expensive",
        "Small models are cheap and often good enough",
        "Research on routing to small models exists, but it targets general tasks and ignores the retrieved documents",
    ]) + [heading("Task", before=8),
          para(run("For each RAG request, decide: small model or large model — and cut cost without losing quality", 22),
               after=10),
          heading("Requirements and success criteria", before=8)] + bullets([
        "One router for all RAG tasks",
        "No extra model call; decision in milliseconds",
        "Success: better quality than existing policies at the same cost",
    ], after=6)
    shapes = textbox(0.46, 1.3, 12.4, 5.6, paras)
    notes = ("Large language models are the industry standard in RAG pipelines. They answer well, but every request is "
             "expensive. Small models are cheap and are often good enough. There is research on routing requests to "
             "small models, but it targets general tasks and does not look at the retrieved documents. So the task is: "
             "for each RAG request, decide whether the small model is enough, and cut cost without losing quality. "
             "The requirements: one router for all RAG tasks, no extra model call and a decision in milliseconds, and "
             "better quality than existing policies at the same cost.")
    return shapes, notes


def s_existing():
    rows = [["Method", "No extra model call", "Trained on data", "Uses the documents", "Optimises cost"],
            ["Hand-written rules", "yes", "no", "yes", "no"],
            ["Small LLM rates difficulty", "no", "no", "yes", "no"],
            ["Cascades (FrugalGPT, AutoMix)", "no", "yes", "no", "yes"],
            ["Learned routers (RouteLLM, Hybrid LLM)", "yes", "yes", "no", "yes"],
            ["Sber CHORUS (Dec 2026)", "no", "yes", "no", "yes"],
            ["Our router", "yes", "yes", "yes", "yes"]]
    shapes = mtable(0.46, 1.3, [4.8, 1.9, 1.9, 1.9, 1.9], rows, sz=18, row_h=0.55, head_h=0.75, bold_row=6)
    shapes += textbox(0.46, 5.55, 12.4, 1.1, [
        para([run("Proposed: ", 20, b=True),
              run("a small trained model on cheap statistics of the query and the retrieved documents", 20)], after=8),
        para(run("Path: routing among small models → small agents → open Fugu → router for RAG  (Sep – Dec)", 16,
                 color=MUTED), after=0)])
    notes = ("Existing solutions fall into a few groups. Hand-written rules are cheap but not trained. Asking a small LLM "
             "to rate difficulty costs an extra model call on every request. Cascades such as FrugalGPT answer with the "
             "small model first and escalate, so hard requests pay twice. Learned routers such as RouteLLM and Hybrid LLM "
             "are trained and cost-aware, but they look only at the query, not at the retrieved documents. Sber's CHORUS, "
             "released this month, uses a 9-billion-parameter router: it shows the topic is current, and it solves a much "
             "bigger problem than ours. Our router is the only one that ticks all four boxes. I arrived here through three "
             "earlier stages: routing among small models, small agents, and an open version of Sakana's Fugu. On general "
             "tasks one strong model was hard to beat; in RAG, the request itself tells us when a small model is enough.")
    return shapes, notes


def s_arch():
    y, h = 1.6, 2.5
    mid = y + h / 2
    shapes = ""
    nodes = [(0.46, 2.2, "RAG request", "query, documents, task"),
             (3.06, 2.7, "Cheap features", "text statistics, BM25, local encoder"),
             (6.16, 2.5, "CatBoost", "predicts the large model's gain per extra $"),
             (9.06, 1.75, "Score ≥ threshold?", "")]
    for x, w, t, sub in nodes:
        ps = [para(run(t, 20, b=True), align="ctr", after=4)]
        if sub:
            ps.append(para(run(sub, 18), align="ctr", after=0))
        shapes += box(x, y, w, h, ps)
    for (x, w, *_), (nx, *_) in zip(nodes, nodes[1:]):
        shapes += arrow(x + w, mid, nx, mid)
    ox, ow, oh = 11.3, 1.6, 1.0
    shapes += box(ox, y - 0.05, ow, oh, [para(run("LLM", 22, b=True), align="ctr", after=0)])
    shapes += box(ox, y + h - oh + 0.05, ow, oh, [para(run("SLM", 22, b=True), align="ctr", after=0)])
    shapes += arrow(10.81, mid, ox, y - 0.05 + oh / 2)
    shapes += arrow(10.81, mid, ox, y + h + 0.05 - oh / 2)
    shapes += textbox(10.85, y - 0.12, 0.5, 0.4, [para(run("yes", 14, color=MUTED), after=0)], inset=0)
    shapes += textbox(10.85, y + h - 0.25, 0.5, 0.4, [para(run("no", 14, color=MUTED), after=0)], inset=0)
    own = [para([run("Own development: ", 20, b=True),
                 run("data for 691 questions, Python package, training, evaluation, tests, integration", 20)],
                bullet=True, after=8),
           para([run("Key decision: ", 20, b=True),
                 run("predict the large model's gain per extra $, so one threshold sets the budget", 20)],
                bullet=True, after=8),
           para([run("Reproducible: ", 20, b=True),
                 run("pip install with pinned versions; one script retrains and re-evaluates", 20)],
                bullet=True, after=0)]
    shapes += textbox(0.46, 4.55, 12.4, 2.3, own)
    notes = ("The architecture is deliberately small. For each request we compute cheap features: text statistics such "
             "as lengths and word overlap, BM25 over the request's own documents, and similarities from a small local "
             "encoder. One CatBoost model predicts how much quality the large model would add per extra dollar. If that "
             "score is above a threshold, the request goes to the large model; otherwise the small one answers. The "
             "threshold is the only thing that changes between goals. My own work: I ran both models on 691 questions to "
             "get the labels, wrote the package, the training and evaluation, the tests, and integrated the router into "
             "the existing framework. The key decision was to predict the gain per extra dollar, so a single threshold "
             "sets the budget. Everything installs with pinned versions, and one script retrains and re-evaluates.")
    return shapes, notes


def s_tests():
    rows = [["Method", "Quality at rules' cost", "Quality at SLM-router cost", "$ / 1k for 95% quality", "Decision time"],
            ["Rules policy", "75.5%", "—", "—", "385 ms"],
            ["SLM-router policy", "—", "97.1%", "—", "8.3 s"],
            ["Always LLM", "—", "—", "4.96", "—"],
            ["Our router", "84.1%", "100.3%", "3.13", "40 ms"]]
    shapes = mtable(0.46, 1.3, [3.2, 2.3, 2.3, 2.3, 2.3], rows, sz=22, row_h=0.7, head_h=0.9, bold_row=4)
    shapes += textbox(0.46, 5.2, 12.4, 1.7, [
        para(run("691 held-out questions; quality = % of always-LLM quality; both wins confirmed by bootstrap", 18,
                 color=MUTED), after=4),
        para(run("Time: one request at a time; Intel i7-12650H CPU, NVIDIA RTX 4060 Laptop GPU", 18, color=MUTED), after=10),
        para([run("Testing: ", 20, b=True),
              run("32 automated tests; inside itmo_slm_flow, 20 of 20 routes match", 20)], after=0)])
    notes = ("These are the results on held-out data. At the rules policy's cost, our router keeps 84.1% of the large "
             "model's quality instead of 75.5%. At the SLM-router's cost it reaches 100.3% instead of 97.1%. It can be "
             "slightly above 100% because on some questions the small model is actually better, and the router keeps "
             "them there. To keep 95% quality it costs $3.13 per thousand requests instead of $4.96 for always using the "
             "large model, 37% less. The decision takes about 40 milliseconds on a GPU. Both wins hold in every bootstrap "
             "resample. Thirty-two automated tests check the components, reproduce these numbers, and run the router "
             "inside the real framework. Times were measured one request at a time on a laptop with an i7 CPU and an RTX 4060 GPU.")
    return shapes, notes


def s_proto():
    code = [para(run('router.route("question_answering", query, documents)', 22, font="Courier New"), after=6),
            para(run('→ "slm"', 22, b=True, font="Courier New"), after=0)]
    shapes = box(0.46, 1.4, 12.4, 1.3, code, border="BFBFBF", fill=GREY, anchor="ctr", inset=0.2)
    shapes += textbox(0.46, 3.0, 12.4, 3.8, bullets([
        "Installs with pip; command-line tool and Python API",
        "Drop-in routing policy for itmo_slm_flow (pull request)",
        "Scenarios: 3 RAG tasks; goal = a budget or 90 / 95 / 99% quality",
        "Retraining on new data takes about a minute",
        "Limitation: must be retrained for each new domain",
    ]))
    notes = ("The prototype works today. It installs with pip and has a command-line tool and a Python API: one call "
             "with the task, the question and the documents returns the route. The same class plugs into itmo_slm_flow as "
             "a routing policy, submitted as a pull request. Retraining on new data takes about a minute. The main "
             "limitation: the router does not transfer between datasets, so it must be retrained for each new domain.")
    return shapes, notes


def s_results():
    paras = bullets([
        "A trained router for RAG that picks a small or a large model for each request",
        "All requirements met — at the same cost: higher quality than both existing policies",
        "Keeps 95% of large-model quality for 37% less money",
        "Decides in 40 ms, with no extra model call",
        "Open source: code, tests, data, report and paper",
    ], after=10) + [para([run("Code, README, tests: ", 20, b=True), run(REPO, 20)], after=4, before=4),
                    para([run("Technical report: ", 20, b=True), run("docs/REPORT.pdf in the repository", 20)], after=16),
                    para([run("Next step: ", 22, b=True), run("more data from other domains", 22)], after=0)]
    shapes = textbox(0.46, 1.35, 12.4, 5.5, paras)
    notes = ("To sum up: I built and tested a trained router for RAG pipelines that picks a small or a large model for "
             "each request. At the same cost it gives higher quality than both existing policies, it keeps 95% of the "
             "large model's quality for 37% less money, and it decides in about 40 milliseconds without any extra model "
             "call. Code, tests, data, a report and a paper are open in the repository. The next step is more data from "
             "other domains. Thank you.")
    return shapes, notes


def s_extra():
    rows = [["Features", "Quality at rules' cost", "Quality at SLM-router cost", "$ / 1k for 95%"],
            ["Text stats + encoder + task (final)", "84.1%", "100.3%", "3.13"],
            ["Text stats + task", "83.9%", "100.2%", "3.13"],
            ["Encoder + task", "75.8%", "99.2%", "3.86"],
            ["Task only", "74.4%", "98.2%", "3.69"]]
    shapes = mtable(0.46, 1.3, [4.9, 2.5, 2.5, 2.5], rows, sz=20, row_h=0.65, head_h=0.9, bold_row=1)
    shapes += textbox(0.46, 5.1, 12.4, 1.7, bullets([
        "Simple text statistics carry most of the signal",
        "Tried and did not help: fine-tuned Qwen3-0.6B + LoRA, kNN features, a yes/no classifier",
    ], sz=20, after=8))
    notes = ("Backup: component analysis with the same protocol. Simple text statistics carry most of the signal; the "
             "encoder adds little. Heavier ideas, including a fine-tuned Qwen model, did not help.")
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
            (5, "Architecture and own development", s_arch, {}),
            (6, "Testing of functionality and efficiency", s_tests, {}),
            (7, "Working prototype and practical applicability", s_proto, {}),
            (8, "Development results", s_results, {}),
            (10, "Additional slides", s_extra, {})]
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
