"""Train the router, choose thresholds, and (optionally) run the held-out evaluation.

Usage:
    python scripts/train.py                        # train on all rows, pick thresholds, save to models/
    python scripts/train.py --evaluate             # also run the held-out evaluation and print the results
    python scripts/train.py --evaluate --no-save   # evaluation only, keep the shipped model untouched
    python scripts/train.py --recompute-features   # recompute X1 + X2 from the documents first

The protocol is described in ``src/ragroute/training.py`` and ``docs/REPORT.md``.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragroute.training import Data, evaluate, fit_and_save, recompute_features, references  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/oracle_routing.parquet"))
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--evaluate", action="store_true", help="run the held-out evaluation")
    ap.add_argument("--no-save", action="store_true", help="do not train/save the final model")
    ap.add_argument("--recompute-features", action="store_true", help="recompute X1 + X2 from the documents")
    ap.add_argument("--json", help="write the evaluation summary to this JSON file")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if args.recompute_features:
        df = recompute_features(df)
    data = Data(df)
    print(f"{data.n} rows, {len(np.unique(data.groups))} groups, tasks {data.task.value_counts().to_dict()}")
    pd.set_option("display.width", 200)

    if args.evaluate:
        refs = references(data)
        print("\nReference policies (same rows):")
        print(refs.round(4).to_string(index=False))
        res = evaluate(data, args.seeds, args.bootstrap)
        summary = res.drop(columns="seed").groupby("goal", sort=False).mean()
        print(f"\nBoostingRoutingPolicy, held-out, mean over {args.seeds} seeds:")
        print(summary.round(4).to_string())
        if args.json:
            Path(args.json).write_text(json.dumps({"references": refs.to_dict(orient="records"),
                                                   "router": summary.reset_index().to_dict(orient="records"),
                                                   "per_seed": res.to_dict(orient="records")}, indent=1))

    if not args.no_save:
        config = fit_and_save(data, Path(args.out), args.seeds)
        print("\nThresholds (out-of-fold):")
        print(pd.DataFrame(config["out_of_fold_at_threshold"]).T
              .assign(threshold=pd.Series(config["thresholds"])).to_string())
        print(f"\nSaved {args.out}/boosting_router.cbm and boosting_router.json")


if __name__ == "__main__":
    main()
