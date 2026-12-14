"""Train for the order, not the points: a pairwise ranking objective.

Every model so far minimizes squared error in points; start/sit only cares whether two players at the same
position and week are ordered right. XGBoost's rank:pairwise learns exactly that order: within each position-week
group it samples pairs of players and penalizes ordering them wrong. Label = points; inputs = E's (the baseline
included, since a ranker has no offset). One ranker per group (Skill, K, DST), on the GPU.

Its scores only compare players in the same position and week (fine for start/sit, meaningless for FLEX or for a
points figure), so it's graded on start/sit only, and also averaged with E's trees by rank within each
position-week (each player's percentile in the group under both models, averaged).

Settings are chosen on 2019-2021 and checked on 2022-2023 (a small grid: pairs per player, tree size, rounds).

Run from the project root (background):  .venv/bin/python -m experiments.ranking_test
"""
import itertools

import numpy as np
import pandas as pd
import xgboost as xgb

from . import benchmark, grade, harness as H, results

GRID = {"lambdarank_num_pair_per_sample": [4, 16], "max_leaves": [15, 63], "n_estimators": [300, 800],
        "min_child_weight": [1, 50]}
BASE = dict(objective="rank:pairwise", lambdarank_pair_method="mean", learning_rate=0.05, tree_method="hist",
            grow_policy="lossguide", max_depth=0, device="cuda", enable_categorical=True, random_state=0)


def walk(u, rows, params):
    out = pd.Series(np.nan, index=rows.index)
    for s in H.TEST:
        tr_all = u[u["season"] < s]
        te_all = rows[rows["season"] == s]
        for group, pos in H.GROUPS.items():
            tr = tr_all[tr_all["position"].isin(pos)].sort_values(["season", "week", "position"])
            te = te_all[te_all["position"].isin(pos)]
            cols = [c for c in H.E_FEATURES if c in tr and tr[c].notna().any() and (c != "position" or len(pos) > 1)]
            qid = tr.groupby(["season", "week", "position"], observed=True).ngroup().to_numpy()
            p = params if group == "Skill" else params | {"max_leaves": min(params["max_leaves"], 8),
                                                          "n_estimators": min(params["n_estimators"], 300)}
            m = xgb.XGBRanker(**(BASE | p)).fit(tr[cols], tr["y"], qid=qid)
            out[te.index] = m.predict(te[cols])
    return out


def pct_in_group(rows, s):
    return s.groupby([rows["season"], rows["week"], rows["position"]], observed=True).rank(pct=True)


def main():
    u = H.usable(H.load_feat())
    rows = H.graded_rows(u)
    trees = pd.read_parquet(benchmark.OUT / "step4_preds.parquet")["E trees"].reindex(rows.index)
    found = []
    for vals in itertools.product(*GRID.values()):
        params = dict(zip(GRID, vals))
        p = walk(u, rows, params)
        sc = H.score(rows, {"r": p, "E trees": trees}, ref="E trees")
        found.append({**params, "select 19-21": sc.loc["r", "select 19-21"], "confirm 22-23": sc.loc["r", "confirm 22-23"],
                      "all": sc.loc["r", "Start/sit %"], "pred": p})
        print(params, round(sc.loc["r", "select 19-21"], 3), round(sc.loc["r", "confirm 22-23"], 3), flush=True)
    found.sort(key=lambda d: -d["select 19-21"])
    best = found[0]
    print("\nbest on 2019-21:", {k: v for k, v in best.items() if k != "pred"})
    ranker = best["pred"]
    preds = {"E trees": trees, "ranker": ranker,
             "rank average (trees + ranker)": 0.5 * pct_in_group(rows, trees) + 0.5 * pct_in_group(rows, ranker),
             "ESPN": rows["espn_proj"]}
    pd.set_option("display.width", 240)
    print("\n== All close pairs, 2019-2023 (diff vs E trees) ==")
    print(H.score(rows, preds, ref="E trees").drop(columns=["MAE"]).round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    for name in ("ranker", "rank average (trees + ranker)"):
        results.log(f"ranking-{name.split(' ')[0]}", {
            "learner": "XGBoost rank:pairwise per group, label = points, groups = position-week, GPU",
            "settings": {k: v for k, v in best.items() if k in GRID}, "chosen": "best of 16 on 2019-21",
            "blend": "mean of within-group percentile ranks" if "average" in name else None,
            "incumbent": "E trees", "note": "scores order players within a position-week only; MAE not meaningful"},
            H.long_metrics(rows, preds[name], name="Model").drop(columns=["MAE"], errors="ignore"))
    pd.DataFrame({k: v for k, v in preds.items()}).to_parquet(benchmark.OUT / "ranking_preds.parquet")


if __name__ == "__main__":
    main()
