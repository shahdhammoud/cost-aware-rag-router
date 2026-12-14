"""Command-line demo: route one RAG request (or a few stored examples) and print the decision and its latency.

Examples:
    ragroute --task question_answering --query "How do I reset the admin password?" \
             --doc "To reset the password, run ..." --doc "The admin console ..."
    ragroute --examples 5                 # route 5 stored questions and compare with the stored outcome
    ragroute --examples 5 --goal match_rules_cost --device cpu
"""

import argparse
import json
import sys
from pathlib import Path

from ragroute.policy import DEFAULT_ARTIFACTS_DIR, BoostingRoutingPolicy

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "oracle_routing.parquet"


def _policy(args: argparse.Namespace) -> BoostingRoutingPolicy:
    from ragroute.extractor import BoostingFeatureExtractor
    from ragroute.types import BoostingRouterConfig

    cfg = BoostingRouterConfig.model_validate_json((Path(args.models) / "boosting_router.json").read_text())
    extractor = BoostingFeatureExtractor(**{**cfg.encoder.model_dump(), "device": args.device})
    kwargs = {"threshold": args.threshold} if args.threshold is not None else {"goal": args.goal}
    return BoostingRoutingPolicy.from_dir(args.models, extractor=extractor, **kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ragroute", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["reranking", "context_compression", "question_answering"])
    ap.add_argument("--query")
    ap.add_argument("--doc", action="append", default=[], help="a retrieved document (repeat for several)")
    ap.add_argument("--examples", type=int, default=0, help="route N stored questions from the dataset instead")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--models", default=str(DEFAULT_ARTIFACTS_DIR))
    ap.add_argument("--goal", default="quality_95",
                    help="quality_90 | quality_95 | quality_99 | match_rules_cost | match_slm_router_cost")
    ap.add_argument("--threshold", type=float, help="explicit threshold (overrides --goal)")
    ap.add_argument("--device", choices=["cpu", "cuda"], help="encoder device (default: CUDA if available)")
    ap.add_argument("--json", action="store_true", help="print JSON lines instead of text")
    args = ap.parse_args(argv)

    if not args.examples and not (args.task and args.query):
        ap.error("give --task and --query (and --doc ...), or --examples N")

    policy = _policy(args)
    policy.route("question_answering", "warm-up", ["warm-up document"])   # load the encoder once

    if args.examples:
        import pandas as pd

        df = pd.read_parquet(args.data).sample(args.examples, random_state=0)
        requests = [(r.task, r.query, list(r.documents), r) for r in df.itertuples()]
    else:
        requests = [(args.task, args.query, args.doc, None)]

    for task, query, docs, row in requests:
        d = policy.route(task, query, docs)
        out = {"task": task, "route": d.route, "score": round(d.score, 2), "threshold": round(d.threshold, 2),
               "features_ms": round(d.features_ms, 1), "model_ms": round(d.model_ms, 1), "device": policy.extractor.device}
        if row is not None:
            out["stored_metric_slm"] = round(float(row.metric_slm), 3)
            out["stored_metric_llm"] = round(float(row.metric_llm), 3)
        if args.json:
            print(json.dumps(out))
        else:
            head = query if len(query) <= 70 else query[:67] + "..."
            print(f"[{task}] {head}")
            line = (f"  -> {d.route.upper()}  score {d.score:.1f} vs threshold {d.threshold:.1f}  "
                    f"({d.features_ms:.0f} ms features + {d.model_ms:.0f} ms model, {policy.extractor.device})")
            if row is not None:
                line += f"\n     stored quality: SLM {row.metric_slm:.2f}, LLM {row.metric_llm:.2f}"
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
