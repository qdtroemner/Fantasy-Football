"""Step 2 of docs/TRAINING_PLAN.md: ESPN's projection as a model input.

Variants, each one change from another (walk-forward, test seasons 2019-2023; 2018 is the first ESPN season so
it can only be trained on; 2024-2026 stay held out):
  A  current model, trained 2012..S-1                                  (the benchmark model)
  B  current model, trained 2018..S-1                                  vs A: fewer training years
  C  B + ESPN projection (espn_proj, espn_proj - base)                 vs B: the ESPN input
  D  C, but the target is points - ESPN projection (ESPN as baseline)  vs C: the baseline
  E  C, trained 2012..S-1 with ESPN missing before 2018               vs C: more years
  F  C + ESPN's projected stat line (attempts, carries, targets,       vs C: ESPN's volume and TD split
     receptions, TDs)

All are graded on the same rows (played, has a baseline, has an ESPN projection) and the same start/sit pairs,
so differences between variants are paired. Only the mean model is fit (floor/ceiling aren't graded).

Run from the project root:  .venv/bin/python -m experiments.step2
"""
import json

import numpy as np
import pandas as pd

from fantasy import espn_proj, model
from . import benchmark, grade, results

TEST = [2019, 2020, 2021, 2022, 2023]
ESPN = ["espn_proj", "espn_diff"]
# ESPN stat ids (matched against nflverse box scores): 0 pass att, 23 rush att, 58 targets, 53/41 receptions,
# 4 pass TD, 25 rush TD, 43 rec TD
ESPN_STATS = {"espn_att": ["0"], "espn_car": ["23"], "espn_tgt": ["58"], "espn_rec": ["53", "41"],
              "espn_td": ["4", "25", "43"]}
# model inputs before ESPN (and later Sleeper) were added to the model, so the experiments keep their meaning
BASE = [c for c in model.FEATURE_COLS if c not in ESPN + ["sl_proj", "sl_diff"]]
VARIANTS = {
    "A": dict(desc="current model, train 2012+", first=2012, features=BASE, offset="base"),
    "B": dict(desc="current model, train 2018+", first=2018, features=BASE, offset="base"),
    "C": dict(desc="+ESPN proj, train 2018+", first=2018, features=BASE + ESPN, offset="base"),
    "D": dict(desc="+ESPN proj, ESPN as baseline, train 2018+", first=2018, features=BASE + ESPN, offset="espn_proj"),
    "E": dict(desc="+ESPN proj, train 2012+ (ESPN missing pre-2018)", first=2012, features=BASE + ESPN, offset="base"),
    "F": dict(desc="+ESPN proj and projected stat line, train 2018+", first=2018,
              features=BASE + ESPN + list(ESPN_STATS), offset="base"),
}


def add_espn(feat: pd.DataFrame, espn: pd.DataFrame) -> pd.DataFrame:
    e = espn.copy()
    stats = e["proj_stats"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
    for col, keys in ESPN_STATS.items():
        if col == "espn_rec":  # receptions: 53 in projections, 41 in some seasons; take the first present
            e[col] = stats.map(lambda d: next((d[k] for k in keys if k in d), np.nan))
        else:
            e[col] = stats.map(lambda d: sum(d.get(k, 0.0) for k in keys) if any(k in d for k in keys) else np.nan)
    mapped = espn_proj.to_nflverse(e, feat)[["player_id", "season", "week", "espn_proj", *ESPN_STATS]]
    out = feat.merge(mapped, on=["player_id", "season", "week"], how="left")
    out["espn_diff"] = out["espn_proj"] - out["base"]
    return out


def fit(train: pd.DataFrame, features: list[str], offset: str) -> dict:
    models = {}
    train = train[train[offset].notna()]
    for group, positions in model.GROUPS.items():
        part = train[train["position"].isin(positions)]
        cols = [c for c in features if part[c].notna().any() and (c != "position" or len(positions) > 1)]
        models[group] = (cols, model._fit(part[cols], part["y"] - part[offset], group, "squared_error"))
    return models


def predict(models: dict, rows: pd.DataFrame, offset: str) -> pd.Series:
    out = pd.Series(np.nan, index=rows.index)
    for group, positions in model.GROUPS.items():
        mask = rows["position"].isin(positions)
        if mask.any():
            cols, m = models[group]
            out[mask] = rows.loc[mask, offset] + m.predict(rows.loc[mask, cols])
    return out


def main():
    cur = model.current_season()
    feat, _ = benchmark.features(cur)
    feat = add_espn(feat, espn_proj.load(range(2018, cur + 1)))
    usable = model.trainable(feat)
    tests = []
    for s in TEST:
        test = usable[(usable["season"] == s) & usable["espn_proj"].notna()].copy()
        test["vegas"] = model._vegas_baseline(usable[usable["season"] < s], test)
        for v, cfg in VARIANTS.items():
            train = usable[(usable["season"] < s) & (usable["season"] >= cfg["first"])]
            test[v] = predict(fit(train, cfg["features"], cfg["offset"]), test, cfg["offset"])
        tests.append(test)
        print(f"{s}: done ({len(test):,} graded rows)", flush=True)
    graded = pd.concat(tests)

    for v, cfg in VARIANTS.items():
        cols = {"Baseline": "base", "Baseline + Vegas": "vegas", "ESPN": "espn_proj", "Model": v}
        tables = []
        for s, part in graded.groupby("season"):
            t = grade.table(part, cols, [("Model", "ESPN")])
            tables.append(t.assign(test_season=s, train_seasons=f"{cfg['first']}-{s - 1}"))
        tables.append(grade.table(graded, cols, [("Model", "ESPN")])
                      .assign(test_season="2019-2023", train_seasons=f"{cfg['first']}+ walk-forward"))
        results.log(f"step2-{v}", {**{k: cfg[k] for k in ("desc", "first", "offset")},
                                   "features_added": [f for f in cfg["features"] if f not in BASE],
                                   "model": "HGB mean, HGB_PARAMS/GROUP_PARAMS as committed", "ties": "half"},
                    pd.concat(tables, ignore_index=True))

    cols = {"Baseline + Vegas": "vegas", "ESPN": "espn_proj", **{v: v for v in VARIANTS}}
    pd.set_option("display.width", 220)
    print("\n== Start/sit % (same rows and pairs for every column) ==")
    rows = []
    for key, part in [("All", graded)] + [(p, g) for p, g in graded.groupby(graded["position"].astype(str))]:
        g = grade.grade(part, cols)
        rows.append({"position": key, **{n: g[n]["Start/sit %"] for n in cols}})
    print(pd.DataFrame(rows).set_index("position").round(2).to_string())
    rows = []
    for s, part in graded.groupby("season"):
        g = grade.grade(part, cols)
        rows.append({"season": s, **{n: g[n]["Start/sit %"] for n in cols}})
    print(pd.DataFrame(rows).set_index("season").round(2).to_string())

    print("\n== Paired differences, all positions (pct points, SE clustered by position-week) ==")
    g = grade.grade(graded, cols)
    for a, b in [("A", "ESPN"), ("B", "A"), ("C", "B"), ("C", "ESPN"), ("D", "C"), ("E", "C"), ("F", "C"),
                 ("D", "ESPN"), ("E", "ESPN"), ("F", "ESPN")]:
        d, se = grade.diff_se(g, a, b)
        print(f"  {a:>4} - {b:<5} {d:+.2f} (SE {se:.2f})")
    print("\n== MAE ==")
    print(pd.Series({n: float(np.mean(np.abs(graded["y"] - graded[c]))) for n, c in cols.items()}).round(3).to_string())
    graded.assign(position=graded["position"].astype(str))[
        ["player_id", "player", "position", "season", "week", "y", "base", "vegas", "espn_proj", *VARIANTS]
    ].to_parquet(benchmark.OUT / "step2_preds.parquet")


if __name__ == "__main__":
    main()
