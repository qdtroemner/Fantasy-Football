"""Is the win2 edge positional (the model likes RBs more than the market does) or player picking?
  within : the model's view with its average tilt per position (that season) removed -> player picking only
  tilt   : the market's view plus the model's average tilt per position -> positional lean only
  .venv/bin/python -m draft.tilt_test [pred column]"""
import sys

import pandas as pd

from draft.sim import evaluate_parallel
from fantasy.data import CACHE_DIR

if __name__ == "__main__":
    col = sys.argv[1] if len(sys.argv) > 1 else "pred_resid"
    src = sys.argv[2] if len(sys.argv) > 2 else "preds"
    d = pd.read_parquet(CACHE_DIR / "draft" / f"{src}.parquet")
    top = d["adp"].notna() & (d["adp"] <= 150)
    tilt = (d[col] - d["pred_mkt"]).where(top).groupby([d["season"], d["position"]]).transform("mean")
    d["pred_within"] = d[col] - tilt.fillna(0)
    d["pred_tilt"] = d["pred_mkt"] + tilt.fillna(0)
    strategies = ["market", f"win2:{col}", "win2:pred_within", "win2:pred_tilt"]
    res = evaluate_parallel(d, strategies, range(2014, 2027), seeds=40)
    ctrl = res[res["strategy"] == "market"].set_index(["season", "slot", "seed"])["pts_vs_avg"]
    per = {st: (r.set_index(["season", "slot", "seed"])["pts_vs_avg"] - ctrl).groupby(level="season").mean()
           for st, r in res.groupby("strategy")}
    t = pd.DataFrame(per).T
    t["choose"] = t[list(range(2014, 2022))].mean(axis=1)
    t["confirm"] = t[[2022, 2023, 2024, 2025]].mean(axis=1)
    t["pos_seasons"] = (t[list(range(2014, 2026))] > 0).sum(axis=1)
    print(t.round(1).to_string())
