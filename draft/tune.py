"""Variants of the residual model (market + trees on what the market missed), compared on close pairs and in the
mock-draft simulation (win2 strategy).  .venv/bin/python -m draft.tune
"""
import numpy as np
import pandas as pd

from draft import model as M
from draft.sim import evaluate_parallel
from fantasy.data import CACHE_DIR


def variants(d):
    sf = M.stat_features(d)
    drafted = d["adp"].notna()
    v = {}
    v["r_base"] = M.tree_preds(d, sf + M.MKT, base="pred_mkt", min_season=2013)
    v["r_drafted"] = M.tree_preds(d, sf + M.MKT, base="pred_mkt", min_season=2013,
                                  weight=pd.Series(np.where(drafted, 1.0, 0.0), index=d.index) + 1e-6)
    v["r_shallow"] = M.tree_preds(d, sf + M.MKT, base="pred_mkt", min_season=2013, max_leaf_nodes=7,
                                  min_samples_leaf=60, max_iter=200)
    v["r_slow"] = M.tree_preds(d, sf + M.MKT, base="pred_mkt", min_season=2013, learning_rate=0.02, max_iter=400,
                               l2_regularization=5.0)
    v["r_bag10"] = M.tree_preds(d, sf + M.MKT, base="pred_mkt", min_season=2013, n=10)
    v["r_ppg"] = None
    # per game: residual on points per game for players who played, times the market's games
    played = d["y_g"] > 0
    ppg_mkt = d["pred_mkt"] / 15.0
    d["_ppg_res_target"] = (d["y_ppg"] - ppg_mkt).where(played)
    out = pd.Series(np.nan, index=d.index)
    for s in range(M.FIRST_EVAL, 2027):
        tr = (d["season"] < s) & (d["season"] >= 2013) & played & d["_ppg_res_target"].notna()
        te = d["season"] == s
        b = M.Bag().fit(d.loc[tr, sf + M.MKT], d.loc[tr, "_ppg_res_target"], d.loc[tr, "y_g"])
        out[te] = d.loc[te, "pred_mkt"] + 15.0 * b.predict(d.loc[te, sf + M.MKT])
    v["r_ppg"] = out
    for k in ("r_base", "r_slow"):
        v[f"{k}_half"] = d["pred_mkt"] + 0.5 * (v[k] - d["pred_mkt"])
    return v


if __name__ == "__main__":
    d = pd.read_parquet(CACHE_DIR / "draft" / "preds.parquet")
    for k, s in variants(d).items():
        d[f"pred_{k}"] = s
    d = d.drop(columns=["_ppg_res_target"])
    d.to_parquet(CACHE_DIR / "draft" / "preds_tune.parquet")
    cols = ["pred_resid"] + [c for c in d.columns if c.startswith("pred_r_")]
    print(M.table(d, cols, M.GROUPS))
    res = evaluate_parallel(d, ["market"] + [f"win2:{c}" for c in cols], range(2014, 2027), seeds=40)
    ctrl = res[res["strategy"] == "market"].set_index(["season", "slot", "seed"])["pts_vs_avg"]
    per = {st: (r.set_index(["season", "slot", "seed"])["pts_vs_avg"] - ctrl).groupby(level="season").mean()
           for st, r in res.groupby("strategy")}
    t = pd.DataFrame(per).T
    t["choose"] = t[list(range(2014, 2022))].mean(axis=1)
    t["confirm"] = t[[2022, 2023, 2024, 2025]].mean(axis=1)
    t["pos_seasons"] = (t[list(range(2014, 2026))] > 0).sum(axis=1)
    print(t.round(1).to_string())
