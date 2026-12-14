"""Step 3.1: hyperparameter sweep for variant E's trees, per position group and learner (HistGradientBoosting,
LightGBM or CatBoost).

Random search over tree settings for each group (Skill, K, DST) separately; every config is a full walk-forward
over 2019-2023. To avoid picking a lucky config out of hundreds, configs are *selected* on 2019-2021 and the
winner is *confirmed* on 2022-2023 against the incumbent (E's current settings) before it's kept.

The tree fits are small (3 s for a whole walk-forward), so the DGX helps by running ~18 in parallel on the CPU
cores; XGBoost on the GPU was slower here and slightly worse (see results.csv, step3-xgb-check).

Run from the project root (background):
  .venv/bin/python -m experiments.sweep Skill 1200          # HGB (default learner)
  .venv/bin/python -m experiments.sweep K 300
  .venv/bin/python -m experiments.sweep Skill 300 lgbm      # or catb
Writes data/experiments/sweep_{group}.parquet (HGB) or sweep_{learner}_{group}.parquet and appends to
experiments/results.csv. Each learner's incumbent is its own default (harness.LGB_DEFAULT, CB_DEFAULT: E's HGB
settings translated).
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from . import grade, harness as H, results

SELECT, CONFIRM = [2019, 2020, 2021], [2022, 2023]
SPACE = {
    "Skill": dict(learning_rate=[0.02, 0.03, 0.05, 0.08, 0.12], max_iter=[100, 200, 300, 500, 800, 1200],
                  max_leaf_nodes=[7, 15, 31, 63, 127], min_samples_leaf=[25, 50, 100, 200, 400, 800, 1600],
                  l2_regularization=[0, 0.3, 1, 3, 10, 30], max_features=[1.0, 0.8, 0.6, 0.4],
                  early_stopping=[True, False], max_depth=[None, 4, 6, 8]),
    "small": dict(learning_rate=[0.02, 0.05, 0.1], max_iter=[50, 100, 200, 400], max_leaf_nodes=[3, 5, 8, 15],
                  min_samples_leaf=[20, 50, 100, 200, 400], l2_regularization=[0, 1, 10], max_features=[1.0, 0.7, 0.5],
                  early_stopping=[True, False], max_depth=[None, 3, 5]),
    "lgbm_Skill": dict(learning_rate=[0.02, 0.03, 0.05, 0.08, 0.12], n_estimators=[100, 200, 300, 500, 800, 1200],
                       num_leaves=[7, 15, 31, 63, 127], min_child_samples=[25, 50, 100, 200, 400, 800, 1600],
                       reg_lambda=[0, 0.3, 1, 3, 10, 30], colsample_bytree=[1.0, 0.8, 0.6, 0.4],
                       subsample=[1.0, 0.8, 0.6], max_depth=[-1, 4, 6, 8], min_split_gain=[0.0, 0.1, 1.0]),
    "lgbm_small": dict(learning_rate=[0.02, 0.05, 0.1], n_estimators=[50, 100, 200, 400], num_leaves=[3, 5, 8, 15],
                       min_child_samples=[20, 50, 100, 200, 400], reg_lambda=[0, 1, 10],
                       colsample_bytree=[1.0, 0.7, 0.5], subsample=[1.0, 0.8], max_depth=[-1, 3, 5]),
    "catb_Skill": dict(learning_rate=[0.02, 0.03, 0.05, 0.08, 0.12], iterations=[200, 300, 500, 800, 1200],
                       depth=[4, 5, 6, 7, 8], l2_leaf_reg=[1, 3, 10, 30], rsm=[1.0, 0.8, 0.6, 0.4],
                       random_strength=[0.5, 1, 2], bagging_temperature=[0, 0.5, 1],
                       grow_policy=["SymmetricTree", "SymmetricTree", "Depthwise"],
                       min_data_in_leaf=[25, 100, 400, 1600]),
    "catb_small": dict(learning_rate=[0.02, 0.05, 0.1], iterations=[50, 100, 200, 400, 800], depth=[2, 3, 4, 5],
                       l2_leaf_reg=[1, 3, 10, 30], rsm=[1.0, 0.7, 0.5], random_strength=[0.5, 1, 2],
                       bagging_temperature=[0, 1]),
}
INCUMBENT = {"Skill": {}, "K": {}, "DST": {}}  # each learner's defaults (for HGB: model.HGB_PARAMS | GROUP_PARAMS)

_W = {}


def _init(group, learner="hgb"):
    f = H.load_feat()
    u = H.usable(f)
    rows = H.graded_rows(u)
    rows = rows[rows["position"].isin(H.GROUPS[group])].assign(base=lambda d: d["pair_base"]).reset_index()
    i, j, season, pos = [], [], [], []
    for (s, _, p), a, b in grade.pairs(rows, cap=H.ALL_PAIRS):
        i.append(a), j.append(b), season.append(np.full(len(a), s)), pos.append(np.full(len(a), str(p)))
    i, j = np.concatenate(i), np.concatenate(j)
    y = rows["y"].to_numpy()
    _W.update(group=group, learner=learner, u=u, rows=rows, i=i, j=j, truth=np.sign(y[i] - y[j]), season=np.concatenate(season),
              pos=np.concatenate(pos), y=y)


def _score(p: np.ndarray) -> dict:
    w = _W
    s = np.sign(p[w["i"]] - p[w["j"]])
    hit = (s == w["truth"]) + 0.5 * (s == 0)
    out = {"ss": 100 * hit.mean(), "MAE": float(np.mean(np.abs(w["y"] - p)))}
    for yr in H.TEST:
        out[f"ss {yr}"] = 100 * hit[w["season"] == yr].mean()
    for pos in np.unique(w["pos"]):
        out[f"ss {pos}"] = 100 * hit[w["pos"] == pos].mean()
    sel = np.isin(w["season"], SELECT)
    out["ss select"], out["ss confirm"] = 100 * hit[sel].mean(), 100 * hit[~sel].mean()
    return out


def _run(params: dict) -> dict:
    g = _W["group"]
    t = time.time()
    if _W["learner"] == "lgbm" and params.get("subsample", 1.0) < 1:
        params = params | {"subsample_freq": 1}  # LightGBM only row-samples when subsample_freq > 0
    if params.get("grow_policy", "SymmetricTree") == "SymmetricTree":
        params = {k: v for k, v in params.items() if k != "min_data_in_leaf"}  # only used by Depthwise
    pred = H.walk_forward(_W["u"], H.LEARNERS[_W["learner"]]({g: params}), groups=[g])
    p = pred.reindex(_W["rows"]["index"]).to_numpy()
    return {"params": json.dumps(params, sort_keys=True), **_score(p), "secs": time.time() - t}


def sample(group: str, n: int, seed: int = 0, learner: str = "hgb") -> list[dict]:
    space = SPACE[("" if learner == "hgb" else learner + "_") + ("Skill" if group == "Skill" else "small")]
    rng = np.random.default_rng(seed)
    seen, out = set(), [INCUMBENT[group]]
    while len(out) < n + 1:
        c = {k: v[rng.integers(len(v))] for k, v in space.items()}
        c = {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def main(group: str, n: int, learner: str = "hgb", workers: int = 18):
    from multiprocessing import get_context
    configs = sample(group, n, learner=learner)
    tag = "" if learner == "hgb" else f"{learner}_"
    t = time.time()
    rows = []
    with get_context("fork").Pool(workers, initializer=_init, initargs=(group, learner)) as pool:
        for k, r in enumerate(pool.imap_unordered(_run, configs), 1):
            rows.append(r)
            if k % 25 == 0 or k == len(configs):
                print(f"{k}/{len(configs)} configs, {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df["incumbent"] = df["params"] == json.dumps(INCUMBENT[group])
    df.to_parquet(H.benchmark.OUT / f"sweep_{tag}{group}.parquet")

    inc = df[df["incumbent"]].iloc[0]
    df = df.sort_values("ss select", ascending=False)
    pd.set_option("display.width", 250)
    show = ["ss select", "ss confirm", "ss", "MAE", *[f"ss {y}" for y in H.TEST], "params"]
    print("\nIncumbent:\n", inc[show].to_string())
    print("\nTop 10 on 2019-2021:\n", df[show].head(10).round(3).to_string())
    top = df.iloc[0]
    print(f"\nBest on select: {top['ss select'] - inc['ss select']:+.3f} vs incumbent; "
          f"on confirm (2022-2023): {top['ss confirm'] - inc['ss confirm']:+.3f}")
    print(f"Top 10 mean on confirm: {df['ss confirm'].head(10).mean() - inc['ss confirm']:+.3f} vs incumbent")

    long = []
    for _, r in df.iterrows():
        for col in [c for c in r.index if c.startswith("ss ") and c[3:].isdigit()]:
            long.append({"test_season": int(col[3:]), "position": group, "predictor": "Model",
                         "Start/sit %": r[col], "train_seasons": f"2012-{int(col[3:]) - 1}", "config": r["params"]})
        long.append({"test_season": "2019-2023 all pairs", "position": group, "predictor": "Model",
                     "Start/sit %": r["ss"], "MAE": r["MAE"], "train_seasons": "walk-forward", "config": r["params"],
                     **{f"select 2019-21": r["ss select"], "confirm 2022-23": r["ss confirm"]}})
    results.log(f"step3-sweep-{tag.replace('_', '-')}{group}", {"learner": {"hgb": "HGB", "lgbm": "LightGBM",
                                                                           "catb": "CatBoost"}[learner], "base": "variant E features", "n_configs": len(df),
                                         "objective": "start/sit all pairs; select 2019-21, confirm 2022-23"},
                pd.DataFrame(long))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300, sys.argv[3] if len(sys.argv) > 3 else "hgb")
