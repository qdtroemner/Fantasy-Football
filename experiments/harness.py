"""Shared plumbing for step 3: cached feature table, walk-forward fitting with any learner, and scoring.

Conventions (same as step 2, variant E):
  - Test seasons 2019-2023 (tuning only; 2024-2026 stay held out). Train on 2012..S-1.
  - Graded rows: played, has a baseline, has an ESPN projection. Pairs are chosen by the *default* baseline
    (`pair_base`), so experiments that change the baseline are still graded on identical pairs.
  - Tuning objective: start/sit % over every close pair (no 400-per-week cap; less sampling noise), pooled over
    the test seasons. A change is only kept if it beats the incumbent by more than 2 paired SEs and doesn't
    lose in most seasons.
"""
import time

import numpy as np
import pandas as pd

from fantasy import espn_proj, model
from . import benchmark, grade, step2

TEST = [2019, 2020, 2021, 2022, 2023]
SELECT, CONFIRM = [2019, 2020, 2021], [2022, 2023]  # choose settings on SELECT, check the choice on CONFIRM
FEAT_CACHE = benchmark.OUT / "feat_E.parquet"
E_FEATURES = step2.VARIANTS["E"]["features"]
GROUPS = model.GROUPS
ALL_PAIRS = 10 ** 9


def build_feat(log_snaps=None, shrink: float | None = None) -> pd.DataFrame:
    """Feature table with ESPN columns. `shrink` overrides model.SHRINK_GAMES for this build."""
    old = model.SHRINK_GAMES
    if shrink is not None:
        model.SHRINK_GAMES = shrink
        model._asof.__defaults__ = (shrink,)
    try:
        feat, _ = benchmark.features(model.current_season())
    finally:
        model.SHRINK_GAMES = old
        model._asof.__defaults__ = (old,)
    return step2.add_espn(feat, espn_proj.load(range(2018, model.current_season() + 1)))


def load_feat(refresh: bool = False) -> pd.DataFrame:
    if refresh or not FEAT_CACHE.exists():
        f = build_feat()
        FEAT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        f.assign(position=f["position"].astype(str)).to_parquet(FEAT_CACHE)
    f = pd.read_parquet(FEAT_CACHE)
    f["position"] = pd.Categorical(f["position"], categories=model.POSITIONS)
    return f


def usable(feat: pd.DataFrame) -> pd.DataFrame:
    u = model.trainable(feat).copy()
    u["pair_base"] = u["base"]
    return u


def graded_rows(u: pd.DataFrame, test=TEST) -> pd.DataFrame:
    return u[u["season"].isin(test) & u["espn_proj"].notna()]


# ---------------------------------------------------------------- learners
# A learner is fit(X, y, group) -> object with .predict(X); X keeps `position` as a pandas categorical.

def hgb(params: dict | None = None):
    def fit(X, y, group):
        p = model.HGB_PARAMS | model.GROUP_PARAMS[group] | {"loss": "squared_error"} | (params or {}).get(group, {})
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(**p).fit(X, y)
    return fit


XGB_DEFAULT = dict(n_estimators=300, learning_rate=0.05, max_depth=0, max_leaves=31, grow_policy="lossguide",
                   min_child_weight=200, reg_lambda=1.0, subsample=1.0, colsample_bytree=1.0, max_bin=256)
XGB_SMALL = dict(max_leaves=8, min_child_weight=50, n_estimators=200)


def xgb(params: dict | None = None, device: str = "cuda"):
    """XGBoost with the HGB settings translated (squared error: min_child_weight = min rows per leaf)."""
    import xgboost as xg

    def fit(X, y, group):
        p = XGB_DEFAULT | ({} if group == "Skill" else XGB_SMALL) | (params or {}).get(group, {})
        return xg.XGBRegressor(tree_method="hist", device=device, enable_categorical=True, random_state=0,
                               **p).fit(X, y)
    return fit


# ---------------------------------------------------------------- walk-forward

def walk_forward(u: pd.DataFrame, learner, features=E_FEATURES, groups=None, offset: str = "base", first: int = 2012,
                 test=TEST, verbose: bool = False) -> pd.Series:
    """Predictions (offset + learned residual) for graded rows of the given groups (default: all)."""
    rows = graded_rows(u, test)
    out = pd.Series(np.nan, index=rows.index)
    for s in test:
        train = u[(u["season"] < s) & (u["season"] >= first) & u[offset].notna()]
        te = rows[rows["season"] == s]
        for group in groups or GROUPS:
            pos = GROUPS[group]
            tr, tm = train[train["position"].isin(pos)], te["position"].isin(pos)
            cols = [c for c in features if c in tr and tr[c].notna().any() and (c != "position" or len(pos) > 1)]
            t = time.time()
            m = learner(tr[cols], tr["y"] - tr[offset], group)
            out[tm[tm].index] = te.loc[tm, offset] + m.predict(te.loc[tm, cols])
            if verbose:
                print(f"  {s} {group}: {len(tr):,} rows, {time.time() - t:.1f}s", flush=True)
    return out


def score(rows: pd.DataFrame, preds: dict[str, pd.Series], ref: str | None = None, cap: int = ALL_PAIRS) -> pd.DataFrame:
    """Start/sit (all close pairs), MAE, rank corr per predictor; difference vs `ref` with SE; by season."""
    df = rows.assign(base=rows["pair_base"], **{n: p.reindex(rows.index) for n, p in preds.items()})
    cols = {n: n for n in preds}
    g = grade.grade(df, cols, cap=cap)
    out = []
    for n in cols:
        r = {"predictor": n, "Start/sit %": g[n]["Start/sit %"], "MAE": g[n]["MAE"], "Rank corr": g[n]["Rank corr"]}
        if ref and n != ref:
            r["diff"], r["SE"] = grade.diff_se(g, n, ref)
        for s, part in df.groupby("season"):
            r[f"ss {s}"] = grade.grade(part, {n: n}, cap=cap)[n]["Start/sit %"]
        for label, yrs in (("select 19-21", SELECT), ("confirm 22-23", CONFIRM)):
            r[label] = grade.grade(df[df["season"].isin(yrs)], {n: n}, cap=cap)[n]["Start/sit %"]
        out.append(r)
    return pd.DataFrame(out).set_index("predictor")


def by_position(rows: pd.DataFrame, preds: dict[str, pd.Series], cap: int = ALL_PAIRS) -> pd.DataFrame:
    df = rows.assign(base=rows["pair_base"], **{n: p.reindex(rows.index) for n, p in preds.items()})
    res = {}
    for pos, part in df.groupby(df["position"].astype(str)):
        g = grade.grade(part, {n: n for n in preds}, cap=cap)
        res[pos] = {n: g[n]["Start/sit %"] for n in preds}
    return pd.DataFrame(res).T


def long_metrics(rows: pd.DataFrame, pred: pd.Series, name: str = "Model", cap: int = grade.CAP) -> pd.DataFrame:
    """Results-file rows (per season x position, plus pooled) for one predictor next to ESPN, Vegas, baseline."""
    df = rows.assign(base=rows["pair_base"], Model=pred.reindex(rows.index))
    cols = {"Baseline": "base", "ESPN": "espn_proj", name: "Model"}
    parts = [grade.table(p, cols, [(name, "ESPN")]).assign(test_season=s, train_seasons=f"2012-{s - 1}")
             for s, p in df.groupby("season")]
    parts.append(grade.table(df, cols, [(name, "ESPN")]).assign(test_season="2019-2023", train_seasons="walk-forward"))
    allp = grade.grade(df, cols, cap=ALL_PAIRS)
    parts.append(pd.DataFrame([{"position": "All", "predictor": n, "Start/sit %": allp[n]["Start/sit %"],
                                "n_pairs": allp[n]["n_pairs"], "test_season": "2019-2023 all pairs",
                                "train_seasons": "walk-forward"} for n in cols]))
    return pd.concat(parts, ignore_index=True)
