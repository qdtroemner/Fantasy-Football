"""Training windows: does the model gain from seeing only (or mostly) the games right before each test week?

The standard walk-forward fits one model per test season on every earlier season. Here each test *week* gets its own
models, fitted only on games before that week, then thrown away. One change per arm, all E3's bagged trees (5
seeds, max_features 0.6) with E's inputs, graded on the same 2019-2023 rows and every close pair:

  per-season    one model per season, trained on all earlier seasons             (the standard, incumbent)
  expanding     one model per week, trained on every game before that week       (adds the season's earlier weeks;
                                                                                    how the app retrains)
  rolling 3     one model per week, trained on the 3 seasons of games before it  (drops older games)
  weighted      expanding, with each game weighted 0.5 ** (seasons before the test week), counted in fractions of a
                season: recent games count most, old ones still count a little

Week 1 of a season has no earlier weeks, so there "expanding" equals "per-season".
Results are also split by week of the season (1-6, 7-12, 13-18): if in-season data helps, it should help most late.

Run from the project root (background):  .venv/bin/python -m experiments.window_test
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from fantasy import model
from fantasy.bag import BAG, BAG_MAX_FEATURES
from . import benchmark, grade, harness as H, results

ARMS = ["per-season", "expanding", "rolling 3", "weighted"]
HALF_LIFE = 1.0  # seasons
WEEKS_PER_SEASON = 18.0
_G = {}


def fit_bag(X, y, group, w=None):
    p = model.HGB_PARAMS | model.GROUP_PARAMS[group] | {"loss": "squared_error"}
    return [HistGradientBoostingRegressor(**(p | {"random_state": k, "max_features": BAG_MAX_FEATURES})).fit(
        X, y, sample_weight=w) for k in range(BAG)]


def _task(args):
    arm, s, w = args
    u, rows = _G["u"], _G["rows"]
    t = u["season"] * 100 + u["week"]
    t0 = s * 100 + (w if w is not None else 0)
    if arm == "per-season":
        train = u[u["season"] < s]
        te = rows[rows["season"] == s]
    else:
        keep = t < t0
        if arm == "rolling 3":
            keep &= t >= (s - 3) * 100 + w
        train = u[keep]
        te = rows[(rows["season"] == s) & (rows["week"] == w)]
    train = train[train["base"].notna()]
    out = pd.Series(np.nan, index=te.index)
    for group, pos in H.GROUPS.items():
        tr, tm = train[train["position"].isin(pos)], te["position"].isin(pos)
        if not tm.any():
            continue
        cols = [c for c in H.E_FEATURES if c in tr and tr[c].notna().any() and (c != "position" or len(pos) > 1)]
        wt = None
        if arm == "weighted":
            age = (s - tr["season"]) + (w - tr["week"]) / WEEKS_PER_SEASON
            wt = (0.5 ** (age / HALF_LIFE)).to_numpy()
        ms = fit_bag(tr[cols], tr["y"] - tr["base"], group, wt)
        X = te.loc[tm, cols]
        out[tm[tm].index] = te.loc[tm, "base"] + np.mean([m.predict(X) for m in ms], axis=0)
    return arm, out


def main(workers: int = 18):
    from multiprocessing import get_context
    u = H.usable(H.load_feat())
    rows = H.graded_rows(u)
    _G.update(u=u, rows=rows)
    tasks = [("per-season", s, None) for s in H.TEST]
    for s in H.TEST:
        weeks = sorted(rows.loc[rows["season"] == s, "week"].unique())
        tasks += [(arm, s, int(w)) for arm in ARMS[1:] for w in weeks]
    print(f"{len(tasks)} fits of 3 groups x {BAG} trees", flush=True)
    t = time.time()
    parts = {a: [] for a in ARMS}
    with get_context("fork").Pool(workers) as pool:
        for k, (arm, p) in enumerate(pool.imap_unordered(_task, tasks), 1):
            parts[arm].append(p)
            if k % 50 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} ({time.time() - t:.0f}s)", flush=True)
    preds = {a: pd.concat(parts[a]).reindex(rows.index) for a in ARMS}
    preds["ESPN"] = rows["espn_proj"]

    pd.set_option("display.width", 240)
    print("\n== All close pairs, 2019-2023 (diff vs per-season) ==")
    print(H.score(rows, preds, ref="per-season").round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    print("\n== By week of the season (diff vs per-season, SE) ==")
    out = []
    for label, lo, hi in (("weeks 1-6", 1, 6), ("weeks 7-12", 7, 12), ("weeks 13-18", 13, 18)):
        part = rows[rows["week"].between(lo, hi)]
        df = part.assign(base=part["pair_base"], **{n: p.reindex(part.index) for n, p in preds.items()})
        g = grade.grade(df, {n: n for n in preds}, cap=H.ALL_PAIRS)
        r = {"weeks": label, **{n: round(g[n]["Start/sit %"], 3) for n in preds}}
        for a in ARMS[1:]:
            d, se = grade.diff_se(g, a, "per-season")
            r[f"{a} diff"] = f"{d:+.3f} ({se:.3f})"
        out.append(r)
    print(pd.DataFrame(out).set_index("weeks").to_string())

    for a in ARMS[1:]:
        results.log(f"window-{a.replace(' ', '')}", {
            "learner": "bagged HGB x5 (E3 trees)", "features": "variant E", "refit": "every test week",
            "window": {"expanding": "every game before the test week",
                       "rolling 3": "the 3 seasons of games before the test week",
                       "weighted": f"every game before, weight 0.5 ** (seasons before), half-life {HALF_LIFE} season"}[a],
            "incumbent": "per-season walk-forward (all earlier seasons)"}, H.long_metrics(rows, preds[a], name="Model"))
    pd.DataFrame(preds).to_parquet(benchmark.OUT / "window_preds.parquet")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
