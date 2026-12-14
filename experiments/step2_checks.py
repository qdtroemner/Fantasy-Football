"""Leakage and robustness checks on step 2's best variant (E: current model + ESPN projection, trained 2012+).

1. ESPN projects 0 for some players who end up playing, and our training rows only contain players who played,
   so the model may profit from knowing who played. Re-grade on rows where ESPN projected more than 0.
2. Start/sit with every close pair (no 400-per-week sample), to remove sampling noise.
3. Training randomness: refit A, C and E with random_state 1 and 2 (early stopping uses a random validation split).
4. Placebo: give E last week's ESPN projection instead of this week's. If E's edge survives on stale ESPN
   numbers, the gain doesn't come from ESPN's timing.

Run from the project root:  .venv/bin/python -m experiments.step2_checks
"""
import numpy as np
import pandas as pd

from fantasy import espn_proj, model
from . import benchmark, grade, results, step2


def main():
    cur = model.current_season()
    preds = pd.read_parquet(benchmark.OUT / "step2_preds.parquet")
    cols = {"Baseline + Vegas": "vegas", "ESPN": "espn_proj", "A": "A", "C": "C", "E": "E"}

    print("== 1. Rows where ESPN projected > 0 ==")
    part = preds[preds["espn_proj"] > 0]
    g = grade.grade(part, cols)
    print(f"rows {len(part):,} of {len(preds):,}; start/sit:",
          {n: round(g[n]["Start/sit %"], 2) for n in cols})
    for a in ("A", "C", "E"):
        print(f"  {a} - ESPN {grade.diff_se(g, a, 'ESPN')[0]:+.2f} (SE {grade.diff_se(g, a, 'ESPN')[1]:.2f})")

    print("\n== 2. Every close pair (no cap) ==")
    g = grade.grade(preds, cols, cap=10 ** 9)
    print(f"pairs {g['ESPN']['n_pairs']:,}:", {n: round(g[n]["Start/sit %"], 2) for n in cols})
    for a in ("A", "C", "E"):
        print(f"  {a} - ESPN {grade.diff_se(g, a, 'ESPN')[0]:+.2f} (SE {grade.diff_se(g, a, 'ESPN')[1]:.2f})")

    print("\n== 3. Seeds and 4. placebo (refits) ==", flush=True)
    feat, _ = benchmark.features(cur)
    feat = step2.add_espn(feat, espn_proj.load(range(2018, cur + 1)))
    # Placebo input: the player's ESPN projection from his previous game (stale by a week)
    feat = feat.sort_values(["player_id", "season", "week"])
    feat["espn_prev"] = feat.groupby(["player_id", "season"])["espn_proj"].shift(1)
    usable = model.trainable(feat)
    runs = {f"{v} seed {r}": (v, r) for v in ("A", "C", "E") for r in (1, 2)}
    tests = []
    for s in step2.TEST:
        test = usable[(usable["season"] == s) & usable["espn_proj"].notna()].copy()
        for name, (v, r) in runs.items():
            cfg = step2.VARIANTS[v]
            model.HGB_PARAMS["random_state"] = r
            train = usable[(usable["season"] < s) & (usable["season"] >= cfg["first"])]
            test[name] = step2.predict(step2.fit(train, cfg["features"], cfg["offset"]), test, cfg["offset"])
        model.HGB_PARAMS["random_state"] = 0
        # Placebo: E's setup with stale ESPN numbers
        tr = usable[usable["season"] < s].assign(espn_proj=lambda d: d["espn_prev"],
                                                  espn_diff=lambda d: d["espn_prev"] - d["base"])
        te = test.assign(espn_proj=test["espn_prev"], espn_diff=test["espn_prev"] - test["base"])
        test["E placebo"] = step2.predict(step2.fit(tr, step2.VARIANTS["E"]["features"], "base"), te, "base")
        tests.append(test)
        print(f"{s} done", flush=True)
    t = pd.concat(tests)
    t = t.merge(preds[["player_id", "season", "week", "vegas", "A", "C", "E"]], on=["player_id", "season", "week"])
    cols = {"ESPN": "espn_proj", "A": "A", "C": "C", "E": "E", **{n: n for n in runs}, "E placebo": "E placebo"}
    g = grade.grade(t, cols)
    out = pd.DataFrame({n: {"Start/sit %": g[n]["Start/sit %"], "- ESPN": grade.diff_se(g, n, "ESPN")[0],
                            "SE": grade.diff_se(g, n, "ESPN")[1],
                            "MAE": float(np.mean(np.abs(t["y"] - t[c])))} for n, c in cols.items()}).T
    print(out.round(3).to_string())
    long = out.reset_index().rename(columns={"index": "predictor"}).assign(
        test_season="2019-2023", train_seasons="walk-forward", position="All")
    results.log("step2-checks", {"what": "seeds 1-2 for A/C/E; E with last week's ESPN projection (placebo)",
                                 "ties": "half"}, long)


if __name__ == "__main__":
    main()
