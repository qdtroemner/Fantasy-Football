"""Run the mock-draft simulation on the walk-forward predictions.

  .venv/bin/python -m draft.run_sim [seeds] [market: adp|ecr]
"""
import sys

import pandas as pd

from draft.sim import evaluate_parallel, report
from fantasy.data import CACHE_DIR

if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    market = sys.argv[2] if len(sys.argv) > 2 else "adp"
    d = pd.read_parquet(CACHE_DIR / "draft" / "preds.parquet")
    d["pred_ens"] = d[["pred_full", "pred_resid"]].mean(axis=1)
    preds = ["pred_stats", "pred_full", "pred_resid", "pred_ens"]
    if len(sys.argv) > 3:
        strategies = ["market"] + sys.argv[3].split(",")
    else:
        strategies = ["market"] + [f"{k}:{c}" for c in preds for k in ["win2", "win3", "win5", "resort"]]
    seasons = range(2014, 2027) if market == "adp" else range(2021, 2027)
    res = evaluate_parallel(d, strategies, seasons, seeds=seeds, market=market)
    res.to_parquet(CACHE_DIR / "draft" / f"sim_results_{market}.parquet")
    print(report(res))
