"""Step 3.1b: the baseline blend weights and the opponent shrinkage (SHRINK_GAMES), on variant E (HGB).

Baseline (model.build_features): recent = a * season avg + (1 - a) * last-3 avg; w = n / (n + k) with n games
played this season; base = w * recent + (1 - w) * last season's avg. Committed: a = 0.5, k = 2.
Shrinkage: opponent and team averages are blended with last season as if it were SHRINK_GAMES games (3).

Start/sit pairs stay chosen by the committed baseline (pair_base), so every variant is graded on the same pairs.
Choose on 2019-2021, confirm on 2022-2023.

Run from the project root:  .venv/bin/python -m experiments.step3_base
"""
import numpy as np
import pandas as pd

from . import harness as H, results


def rebase(u: pd.DataFrame, a: float, k: float) -> pd.DataFrame:
    u = u.copy()
    recent = a * u["p_season_avg"] + (1 - a) * u["p_avg3"]
    w = u["p_season_games"] / (u["p_season_games"] + k)
    blended = np.where(u["p_prev_avg"].notna(), w * recent.fillna(0) + (1 - w) * u["p_prev_avg"], recent)
    u["base"] = np.where(u["p_season_games"] > 0, blended, u["p_prev_avg"].fillna(u["p_avg8"]))
    u["espn_diff"] = u["espn_proj"] - u["base"]
    return u


def main():
    u0 = H.usable(H.load_feat())
    rows = H.graded_rows(u0)
    preds, settings = {"ESPN": rows["espn_proj"]}, {}
    for a in (0.3, 0.5, 0.7, 1.0):
        for k in (1, 2, 4):
            name = f"blend a={a} k={k}"
            preds[name] = H.walk_forward(rebase(u0, a, k), H.hgb())
            settings[name] = {"base_a": a, "base_k": k}
            print(name, flush=True)
    for shrink in (1, 2, 4, 6):
        f = H.build_feat(shrink=shrink)
        u = H.usable(f)
        u["pair_base"] = u0["pair_base"].reindex(u.index)  # same row order: build is deterministic
        assert (u["player_id"].to_numpy() == u0["player_id"].to_numpy()).all()
        name = f"shrink {shrink}"
        preds[name] = H.walk_forward(u, H.hgb())
        settings[name] = {"SHRINK_GAMES": shrink}
        print(name, flush=True)
    ref = "blend a=0.5 k=2"
    pd.set_option("display.width", 250)
    out = H.score(rows, preds, ref=ref)
    print(out.round(3).to_string())
    for name, s in settings.items():
        results.log(f"step3-base-{name}", {"learner": "HGB, E settings", **s}, H.long_metrics(rows, preds[name]))


if __name__ == "__main__":
    main()
