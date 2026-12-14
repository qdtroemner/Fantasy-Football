"""Data for the "Beating ESPN Lab" dashboard, taken from experiments/results.csv.

Writes three JSON files ({rows, meta}) to data/experiments/dash/:
  seasons.json   the shipped model (E3) vs ESPN by season: 2019-2023 tuning (walk-forward), 2024-2026 held-out
                 (run once), all positions, start/sit on close pairs capped at 400 per position-week
  positions.json held-out 2024-2026 by position: E3, ESPN and the old app model, same capped pairs
  ideas.json     every experiment graded on all close pairs, 2019-2023 walk-forward, next to ESPN on the same rows
                 (hyperparameter sweeps left out: thousands of configs, summarized in MODEL_GUIDE section 11)

Run from the project root:  .venv/bin/python -m experiments.dashboard_data
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path("data/experiments/dash")
SRC = Path("experiments/results.csv")
CODE = Path(__file__).read_text()

GROUPS = [  # (experiment prefix, group label), first match wins
    ("step3-final-E3", "Shipped model"),
    ("step3-ablation-", "Ablation and bagging"),
    ("step3-base-", "Baseline settings"),
    ("step3-frameworks-", "Other tree libraries"),
    ("step3-pbp-", "Play-by-play features"),
    ("step3-seqtune-", "Sequence model settings"),
    ("step3-seq-", "Sequence model (GRU)"),
    ("xfp-", "Expected points and EPA"),
    ("more-seasons-", "Older seasons (1999+, 2006+)"),
    ("step4-", "Teammates, QB, game script"),
    ("window-", "Training window (refit every week)"),
    ("weather-", "Weather"),
    ("components-", "Predict the parts (stacking)"),
    ("ranking-", "Ranking objective"),
    ("experts-", "Other experts (Sleeper, FantasyPros)"),
    ("e3-sleeper-", "Full model + Sleeper"),
]


# The comparison point inside each group, where it isn't one of the group's own logged rows: (group, idea, model %,
# ESPN %, positions, log it comes from). Copied from the logs' "All close pairs" tables.
REFS = [
    ("Ablation and bagging", "Reference: all inputs (variant E)", None, None, "All", "step3-pbp-E"),
    ("Baseline settings", "Reference: shipped baseline (variant E)", None, None, "All", "step3-pbp-E"),
    ("Sequence model (GRU)", "Reference: trees alone", 66.370, 65.693, "QB/RB/WR/TE", "experiments/seq_model.log"),
    ("Expected points and EPA", "Reference: bagged trees (variant E)", 65.676, 64.846, "All", "experiments/xfp_test.log"),
    ("Teammates, QB, game script", "Reference: bagged trees (variant E)", 65.676, 64.846, "All",
     "experiments/step4_context.log"),
    ("Older seasons (1999+, 2006+)", "Reference: trees, 2012+", 65.693, 64.846, "All", "experiments/more_seasons.log"),
    ("Training window (refit every week)", "Reference: one model per season", 65.676, 64.846, "All",
     "experiments/window_test.log"),
    ("Weather", "Reference: bagged trees (variant E)", 65.676, 64.846, "All", "experiments/weather_test.log"),
    ("Predict the parts (stacking)", "Reference: bagged trees (variant E)", 65.676, 64.846, "All",
     "experiments/component_test.log"),
    ("Ranking objective", "Reference: bagged trees (variant E)", 65.676, 64.846, "All", "experiments/ranking_test.log"),
    ("Other experts (Sleeper, FantasyPros)", "Reference: bagged trees (variant E)", 65.676, 64.846, "All",
     "experiments/experts_test.log"),
    ("Full model + Sleeper", "Reference: E3, rebuilt in the same run", 65.856, 64.846, "All",
     "experiments/e3_sleeper.log"),
    ("Older seasons (1999+, 2006+)", "Reference: GRU, 2012+", 66.516, 65.693, "QB/RB/WR/TE",
     "experiments/more_seasons_gru.log"),
    ("Older seasons (1999+, 2006+)", "Reference: blend, 2012+", 66.677, 65.693, "QB/RB/WR/TE",
     "experiments/more_seasons_gru.log"),
]


# Logged experiments that are their group's comparison point (the model each idea in the group changes one thing in)
REF_EXPS = {"step3-pbp-E": "Reference: trees (variant E)", "step3-frameworks-HGB": "Reference: HGB (shipped library)",
            "step3-seqtune-GRU default": "Reference: GRU, shipped settings",
            "step3-seqtune-blend default": "Reference: blend, shipped settings"}


def label(exp: str, prefix: str) -> str:
    if exp == "step3-final-E3":
        return "E3: bagged trees + GRU"
    if exp in REF_EXPS:
        return REF_EXPS[exp]
    s = exp[len(prefix):]
    if prefix == "step3-base-":  # baseline sweeps: "shrink k" (opponent averages) and "blend a=.. k=.."
        if s.startswith("shrink "):  # shipped: 3
            n = s.split()[1]
            return f"Opponent stats: last season counts as {n} game{'' if n == '1' else 's'}"
        a, k = (x.split("=")[1] for x in s.split()[1:])  # shipped: a=0.5, k=2
        return f"Baseline: {a} season avg vs last 3; last season counts as {k} game{'' if k == '1' else 's'}"
    if prefix == "step3-seqtune-":
        kind, change = s.split(" ", 1)
        return ("Blend: " if kind == "blend" else "GRU alone: ") + change
    s = (s.replace("E without ", "Without ").replace("E trees x5 (bagged)", "Bagged trees (x5)")
          .replace("E+PBP-pl", "+ player play-by-play").replace("E+PBP-tm", "+ team play-by-play")
          .replace("E+PBP", "+ all play-by-play").replace("blend E+", "Trees + "))
    return {"xFP": "+ expected points", "xFP-EPA": "+ expected points and EPA", "QB-fingerprint": "+ QB fingerprint",
            "game-script": "+ game script", "team-context": "+ team context",
            "per-position-models": "Separate QB/RB/WR/TE models", "2006+": "Trees, 2006+", "1999+": "Trees, 1999+",
            "GRU-1999+": "GRU, 1999+", "GRU-2006+": "GRU, 2006+", "blend-1999+": "Blend, 1999+",
            "blend-2006+": "Blend, 2006+", "expanding": "Every game before the week",
            "rolling3": "Last 3 seasons before the week", "weighted": "Every game before, recent weighted more",
            "no-weather": "Temperature and wind removed", "game-weather": "Play-by-play game weather (incl. rain/snow)",
            "player-weather": "+ player and QB bad-weather history", "comp_pts-alone": "Parts combined by scoring, alone",
            "team-points": "+ predicted team points", "components": "+ all component predictions", "ranker": "Pairwise ranker alone",
            "rank": "Ranker averaged with trees", "Sleeper": "+ Sleeper projection", "FantasyPros": "+ FantasyPros rank",
            "both": "+ Sleeper and FantasyPros", "Sleeper-alone": "Sleeper projection alone (no model)",
            "ESPN-+-Sleeper-average": "ESPN and Sleeper averaged (no model)",
            "E3-plus-Sleeper": "E3 + Sleeper (trees and GRU)", "Sleeper-in-trees-only": "Sleeper in the trees only",
            "Sleeper-in-GRU-only": "Sleeper in the GRU only"}.get(s, s)


def meta(desc: str) -> list[dict]:
    return [{"label": "dashboard_data.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": "experiments/results.csv"}, {"label": "Rows", "value": desc}]


def main():
    r = pd.read_csv(SRC, low_memory=False)
    r["test_season"] = r["test_season"].astype(str)
    OUT.mkdir(parents=True, exist_ok=True)

    # seasons
    rows = []
    for exp, phase, seasons in (("step3-final-E3", "Tuning (walk-forward)", ["2019", "2020", "2021", "2022", "2023"]),
                                ("FINAL-TEST-E3", "Held-out test (run once)", ["2024", "2025", "2026"])):
        part = r[(r["experiment"] == exp) & (r["position"] == "All") & r["test_season"].isin(seasons)]
        w = part.pivot_table(index="test_season", columns="predictor", values="Start/sit %", aggfunc="first")
        n = part[part["predictor"] == "ESPN"].set_index("test_season")["n_pairs"]
        for s in seasons:
            rows.append({"season": s, "phase": phase, "model": round(float(w.loc[s, "E3"]), 2),
                         "espn": round(float(w.loc[s, "ESPN"]), 2), "diff": round(float(w.loc[s, "E3"] - w.loc[s, "ESPN"]), 2),
                         "pairs": int(n[s])})
    (OUT / "seasons.json").write_text(json.dumps({"rows": rows, "meta": meta(
        "Start/sit % on close pairs (baselines within 3 pts), capped at 400 pairs per position-week; "
        "ties count half. 2026 is weeks 1-13.")}, indent=1))

    # positions (held-out)
    e3 = r[(r["experiment"] == "FINAL-TEST-E3") & (r["test_season"] == "2024-2026wk13")]
    old = r[(r["experiment"] == "FINAL-TEST-App model") & (r["test_season"] == "2024-2026wk13")
            & (r["predictor"] == "App model")].set_index("position")["Start/sit %"]
    rows = []
    for pos in ["All", "QB", "RB", "WR", "TE", "K", "DST"]:
        p = e3[e3["position"] == pos].set_index("predictor")
        rows.append({"position": pos, "model": round(float(p.loc["E3", "Start/sit %"]), 2),
                     "espn": round(float(p.loc["ESPN", "Start/sit %"]), 2),
                     "old_model": round(float(old[pos]), 2),
                     "diff": round(float(p.loc["E3", "Start/sit %"] - p.loc["ESPN", "Start/sit %"]), 2),
                     "model_mae": round(float(p.loc["E3", "MAE"]), 3), "espn_mae": round(float(p.loc["ESPN", "MAE"]), 3),
                     "pairs": int(p.loc["ESPN", "n_pairs"])})
    allp = r[(r["experiment"] == "FINAL-TEST-E3") & (r["test_season"] == "2024-2026wk13 all pairs")].set_index("predictor")
    rows.append({"position": "All (every close pair)", "model": round(float(allp.loc["E3", "Start/sit %"]), 2),
                 "espn": round(float(allp.loc["ESPN", "Start/sit %"]), 2), "old_model": None,
                 "diff": round(float(allp.loc["E3", "Start/sit %"] - allp.loc["ESPN", "Start/sit %"]), 2),
                 "model_mae": None, "espn_mae": None, "pairs": int(allp.loc["ESPN", "n_pairs"])})
    (OUT / "positions.json").write_text(json.dumps({"rows": rows, "meta": meta(
        "Held-out test, 2024, 2025 and 2026 weeks 1-13, run once. Capped pairs (400 per position-week) except the "
        "last row, which counts every close pair.")}, indent=1))

    # ideas
    a = r[r["test_season"].str.contains("2019-2023 all pairs") & (r["position"] == "All")]
    rows = []
    for exp, part in a.groupby("experiment", sort=False):
        grp = next(((p, g) for p, g in GROUPS if exp.startswith(p)), None)
        if grp is None:
            continue
        p = part.set_index("predictor")["Start/sit %"]
        model = [x for x in p.index if x not in ("Baseline", "ESPN")][0]
        skill = exp.startswith(("step3-seq", "more-seasons-GRU", "more-seasons-blend"))
        rows.append({"id": exp, "group": grp[1], "idea": label(exp, grp[0]), "model": round(float(p[model]), 2),
                     "espn": round(float(p["ESPN"]), 2), "vs_espn": round(float(p[model] - p["ESPN"]), 2),
                     "positions": "QB/RB/WR/TE" if skill else "All", "shipped": exp == "step3-final-E3",
                     "reference": exp in REF_EXPS, "source": "experiments/results.csv",
                     "pairs": int(part.loc[part["predictor"] == "ESPN", "n_pairs"].iloc[0])})
    by_id = {d["id"]: d for d in rows}
    for grp, idea, model, espn, pos, src in REFS:
        if model is None:  # same rows as a logged experiment
            d = by_id[src]
            model, espn, pairs, src = d["model"], d["espn"], d["pairs"], "experiments/results.csv (" + src + ")"
        else:
            pairs = None
        rows.append({"id": "ref: " + grp + ": " + idea, "group": grp, "idea": idea, "model": round(model, 2),
                     "espn": round(espn, 2), "vs_espn": round(model - espn, 2), "positions": pos, "shipped": False,
                     "reference": True, "source": src, "pairs": pairs})
    order = [g for _, g in GROUPS]
    rows.sort(key=lambda d: (order.index(d["group"]), not d["reference"], -d["vs_espn"]))
    (OUT / "ideas.json").write_text(json.dumps({"rows": rows, "meta": meta(
        "Each experiment's model vs ESPN on the same rows: all close pairs, test seasons 2019-2023, walk-forward "
        "(train on seasons before each test season). Sequence-model rows cover QB/RB/WR/TE only.")}, indent=1))
    print({f.name: len(json.loads(f.read_text())["rows"]) for f in OUT.glob("*.json")})


if __name__ == "__main__":
    main()
