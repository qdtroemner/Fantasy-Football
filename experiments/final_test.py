"""The one-time held-out test (TRAINING_PLAN section 4): E3, frozen as chosen on 2019-2023, on 2024, 2025 and
2026 weeks 1-13 (week 14 was incomplete when the data was cached: Monday night not played).

Nothing here is tuned. Same data cache and ESPN download as the tuning runs (data/experiments/feat_E.parquet,
built 2026-12-13; ESPN 2026 fetched 2026-12-13). Walk-forward: season S is predicted by models trained on
2012..S-1 only.

Graded alongside, on the same rows and pairs: baseline, baseline + Vegas, ESPN, the committed app model
(current HGB with its features, no ESPN), and E (step 2).

Live check: the app's own projections saved before kickoff in 2026 (data/model/snapshots, the committed model)
against ESPN on the same rows.

Run from the project root:  .venv/bin/python -m experiments.final_test
"""
import numpy as np
import pandas as pd

from fantasy import data, model
from . import grade, harness as H, results, seq_model as S

TEST = [2024, 2025, 2026]
LAST_WEEK_2026 = 13


def main():
    data.CURRENT_SEASON_MAX_AGE_S = 10 ** 9  # use the cached 2026 data as is; no re-download mid-test
    u = H.usable(H.load_feat())
    u = u[~((u["season"] == 2026) & (u["week"] > LAST_WEEK_2026))]
    rows = H.graded_rows(u, TEST)
    print(f"graded rows: {len(rows):,}", rows.groupby("season").size().to_dict(), flush=True)

    preds = {"Baseline": rows["base"], "ESPN": rows["espn_proj"]}
    vegas = pd.Series(np.nan, index=rows.index)
    for s in TEST:
        te = rows[rows["season"] == s]
        vegas[te.index] = model._vegas_baseline(u[u["season"] < s], te)
    preds["Baseline + Vegas"] = vegas
    preds["App model"] = H.walk_forward(u, H.hgb(), features=model.FEATURE_COLS, test=TEST)
    preds["E"] = H.walk_forward(u, H.hgb(), test=TEST)
    bag = sum(H.walk_forward(u, H.hgb({g: {"max_features": 0.6, "random_state": k} for g in H.GROUPS}), test=TEST)
              for k in range(5)) / 5
    print("trees done", flush=True)

    f = S.prepare()
    f = f[~((f["season"] == 2026) & (f["week"] > LAST_WEEK_2026))].reset_index(drop=True)
    gru = S.walk_forward(f, S.sequences(f), S.static(f), test=TEST).reindex(rows.index)
    preds["E3"] = bag.where(gru.isna(), 0.5 * bag + 0.5 * gru)
    assert preds["E3"].notna().all()

    df = rows.assign(base=rows["pair_base"], **preds)
    cols = {n: n for n in preds}
    pd.set_option("display.width", 260)
    for cap, label in ((H.ALL_PAIRS, "all close pairs"), (grade.CAP, "400 pairs per position-week")):
        out = {}
        for key, part in [("2024-2026", df)] + [(s, p) for s, p in df.groupby("season")]:
            g = grade.grade(part, cols, cap=cap)
            out[key] = {n: g[n]["Start/sit %"] for n in cols}
        print(f"\n== Start/sit %, {label} ==\n", pd.DataFrame(out).round(2).to_string())
    g = grade.grade(df, cols, [("E3", "ESPN"), ("E", "ESPN"), ("App model", "ESPN")], cap=H.ALL_PAIRS)
    print("\n== Differences vs ESPN, all close pairs (SE clustered by position-week) ==")
    for n in ("E3", "E", "App model", "Baseline + Vegas"):
        d, se = grade.diff_se(g, n, "ESPN")
        print(f"  {n:16s} {d:+.2f} (SE {se:.2f})")
    for s, part in df.groupby("season"):
        gs = grade.grade(part, {"E3": "E3", "ESPN": "ESPN"}, cap=H.ALL_PAIRS)
        print(f"  {s} E3 - ESPN {grade.diff_se(gs, 'E3', 'ESPN')[0]:+.2f} (SE {grade.diff_se(gs, 'E3', 'ESPN')[1]:.2f})")
    print("Head-to-head on disagreements:", {k: (round(v["A right %"], 2), v["n disagreements"]) for k, v in g["h2h"].items()})
    print("\n== By position, all close pairs ==")
    byp = {}
    for pos in ["QB", "RB", "WR", "TE", "K", "DST"]:
        gp = grade.grade(df[df["position"] == pos], cols, cap=H.ALL_PAIRS)
        d, se = grade.diff_se(gp, "E3", "ESPN")
        byp[pos] = {**{n: gp[n]["Start/sit %"] for n in cols}, "E3-ESPN": d, "SE": se}
    print(pd.DataFrame(byp).T.round(2).to_string())
    print("\n== MAE and rank correlation ==")
    print(pd.DataFrame({n: {"MAE": g[n]["MAE"], "Rank corr": g[n]["Rank corr"]} for n in cols}).T.round(3).to_string())

    for n in ("App model", "E", "E3"):
        long = []
        for s, part in df.groupby("season"):
            t = grade.table(part, {"Baseline": "Baseline", "Baseline + Vegas": "Baseline + Vegas", "ESPN": "ESPN", n: n},
                            [(n, "ESPN")])
            long.append(t.assign(test_season=s, train_seasons=f"2012-{s - 1}"))
        t = grade.table(df, {"Baseline": "Baseline", "Baseline + Vegas": "Baseline + Vegas", "ESPN": "ESPN", n: n},
                        [(n, "ESPN")])
        long.append(t.assign(test_season="2024-2026wk13", train_seasons="walk-forward"))
        ga = grade.grade(df, {"ESPN": "ESPN", n: n}, cap=H.ALL_PAIRS)
        long.append(pd.DataFrame([{"position": "All", "predictor": k, "Start/sit %": ga[k]["Start/sit %"],
                                   "n_pairs": ga[k]["n_pairs"], "test_season": "2024-2026wk13 all pairs",
                                   "train_seasons": "walk-forward"} for k in ("ESPN", n)]))
        results.log(f"FINAL-TEST-{n}", {"held_out": "2024, 2025, 2026 weeks 1-13", "once": True,
                                        "recipe": "frozen from step 3" if n == "E3" else "reference"},
                    pd.concat(long, ignore_index=True))
    pd.DataFrame(preds).assign(season=rows["season"], week=rows["week"], position=rows["position"].astype(str),
                               player_id=rows["player_id"], y=rows["y"]).to_parquet(H.benchmark.OUT / "final_test_preds.parquet")
    live(u)


def live(u):
    """2026 weeks with a pre-kickoff snapshot of the app's (committed) model, vs ESPN on the same rows."""
    snaps = [pd.read_parquet(p) for p in sorted((model.MODEL_DIR / "snapshots").glob("PPR_2026_w*.parquet"))]
    s = pd.concat(snaps)
    s = s[(s["source"] == "Before kickoff") & (s["week"] <= LAST_WEEK_2026)][["player_id", "week", "proj"]]
    rows = H.graded_rows(u, [2026]).merge(s.rename(columns={"proj": "snapshot"}), on=["player_id", "week"])
    rows = rows.assign(base=rows["pair_base"])
    g = grade.grade(rows, {"App snapshot": "snapshot", "ESPN": "espn_proj"}, cap=H.ALL_PAIRS)
    d, se = grade.diff_se(g, "App snapshot", "ESPN")
    print(f"\n== Live 2026 (weeks {sorted(rows['week'].unique())}), app's saved pre-kickoff projections vs ESPN ==")
    print(f"rows {len(rows):,}; start/sit app {g['App snapshot']['Start/sit %']:.2f} vs ESPN {g['ESPN']['Start/sit %']:.2f} "
          f"({d:+.2f}, SE {se:.2f}); MAE {g['App snapshot']['MAE']:.3f} vs {g['ESPN']['MAE']:.3f}")


if __name__ == "__main__":
    main()
