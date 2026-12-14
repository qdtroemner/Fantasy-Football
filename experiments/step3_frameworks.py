"""Step 3.5: other tree frameworks. Does LightGBM or CatBoost beat HistGradientBoosting in E3's place?

For each framework (settings from its own sweep, see sweep.py; default = E's HGB settings translated):
  <fw>            one model, seed 0
  <fw> x5         5 seeds, each choosing from a random 60% of inputs at each split (HGB max_features,
                  CatBoost rsm), averaged; E3's tree recipe. Tuned LightGBM already subsamples rows and
                  columns, so its 5 differ by seed only.
  <fw> x5 + GRU   skill players 0.5 x bag + 0.5 x GRU; K/DST the bag. "HGB x5 + GRU" is E3.
Plus a mix of all three frameworks' bags (with and without the GRU): does framework diversity add anything
beyond seed diversity?

Same discipline as the rest of step 3: tuning seasons 2019-2023 only (2024-2026 were used once for the final
test and stay untouched), a change counts only if it beats E3 by more than 2 paired SEs and holds on both
2019-21 and 2022-23.
Run from the project root:  .venv/bin/python -m experiments.step3_frameworks
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import pandas as pd

from . import grade, harness as H, results

# Per-group overrides on top of each learner's defaults; filled in only where a sweep winner held up on 2022-23
# (experiments/sweep_*.log). HGB: none did (step 3.1). CatBoost: skill/DST gains < 0.1, K lost on 2022-23.
# LightGBM: the 2019-21 winner also gained on 2022-23 in every group (Skill +0.28, K +1.56, DST +0.24).
BEST = {"hgb": {}, "catb": {}, "lgbm": {
    "Skill": dict(colsample_bytree=0.4, learning_rate=0.03, max_depth=4, min_child_samples=25, min_split_gain=0.0,
                  n_estimators=300, num_leaves=63, reg_lambda=3, subsample=0.6, subsample_freq=1),
    "K": dict(colsample_bytree=0.5, learning_rate=0.05, max_depth=3, min_child_samples=400, n_estimators=100,
              num_leaves=8, reg_lambda=0, subsample=0.8, subsample_freq=1),
    "DST": dict(colsample_bytree=0.7, learning_rate=0.02, max_depth=-1, min_child_samples=50, n_estimators=100,
                num_leaves=8, reg_lambda=0, subsample=0.8, subsample_freq=1)}}
SUBSAMPLE = {"hgb": "max_features", "lgbm": "feature_fraction_bynode", "catb": "rsm"}
NAMES = {"hgb": "HGB", "lgbm": "LightGBM", "catb": "CatBoost"}
THREADS = {"hgb": {}, "lgbm": {"threads": 8}, "catb": {"threads": 8}}


def learner(fw: str, extra: dict | None = None):
    p = {g: BEST[fw].get(g, {}) | (extra or {}) for g in H.GROUPS}
    return H.LEARNERS[fw](p, **THREADS[fw])


def main():
    u = H.usable(H.load_feat())
    rows = H.graded_rows(u)
    gru = pd.read_parquet(H.benchmark.OUT / "seq_preds.parquet")["GRU"].reindex(rows.index)
    blend = lambda bag: bag.where(gru.isna(), 0.5 * bag + 0.5 * gru)  # GRU covers QB/RB/WR/TE only

    preds = {"ESPN": rows["espn_proj"]}
    bags = {}
    for fw in ["hgb", "lgbm", "catb"]:
        n = NAMES[fw]
        preds[n] = H.walk_forward(u, learner(fw))
        seed_key = "random_seed" if fw == "catb" else "random_state"
        # tuned LightGBM already samples rows and columns per tree, so its bag varies only the seed
        sub = {} if fw == "lgbm" else {SUBSAMPLE[fw]: 0.6}
        bag = [H.walk_forward(u, learner(fw, sub | {seed_key: s})) for s in range(5)]
        bags[fw] = preds[f"{n} x5"] = sum(bag) / 5
        preds[f"{n} x5 + GRU"] = blend(bags[fw])
        print(n, "done", flush=True)
    mix = sum(bags.values()) / 3
    preds["Mix x5 (HGB+LGBM+CB)"] = mix
    preds["Mix x5 + GRU"] = blend(mix)
    preds["E3"] = preds.pop("HGB x5 + GRU")

    pd.set_option("display.width", 280)
    print("All close pairs, vs E3:")
    print(H.score(rows, preds, ref="E3").round(3).to_string())
    print(H.by_position(rows, preds).round(2).to_string())
    df = rows.assign(base=rows["pair_base"], **preds)
    for name in [p for p in preds if p.endswith("+ GRU")]:
        g = grade.grade(df, {name: name, "E3": "E3"}, [(name, "E3")], cap=H.ALL_PAIRS)
        print(f"Head-to-head {name} vs E3:", g["h2h"])
    pd.DataFrame(preds).to_parquet(H.benchmark.OUT / "frameworks_preds.parquet")
    for name in [p for p in preds if p not in ("ESPN", "E3")]:
        results.log(f"step3-frameworks-{name}", {"learner": name, "overrides": BEST,
                                                 "bag": "5 seeds, 60% of inputs per split", "features": "variant E",
                                                 "gru": "0.5 x GRU for QB/RB/WR/TE" if "GRU" in name else None},
                    H.long_metrics(rows, preds[name], name))


if __name__ == "__main__":
    main()
