"""Step 1 of docs/TRAINING_PLAN.md: grade baseline, baseline + Vegas, our model and ESPN on the same rows.

Also runs the plan's three checks on ESPN's data (is it pre-kickoff, byes/inactives, coverage).

Seasons: the walk-forward grade covers the tuning seasons 2018-2023 only. 2024-2026 stay held out for the single
final test (TRAINING_PLAN section 4); the ESPN data checks below do look at 2026, but only at ESPN's numbers.

"Our model" here is the model as of commit 544fba6 (single trees, no ESPN input). fantasy.model has since changed
(ESPN input, bagged trees, sequence model), so a re-run grades the new model instead.

Run from the project root (about 10 minutes):
  .venv/bin/python -m experiments.benchmark
"""
import json
import sys

import numpy as np
import pandas as pd

from fantasy import data, espn_proj, model, roles
from . import grade, results

TUNE_SEASONS = [2018, 2019, 2020, 2021, 2022, 2023]
PREDICTORS = {"Baseline": "base", "Baseline + Vegas": "vegas", "Model": "proj", "ESPN": "espn_proj"}
H2H = [("Model", "ESPN"), ("Baseline + Vegas", "ESPN")]
OUT = model.MODEL_DIR.parent / "experiments"


def features(cur: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same as model.history_features('PPR'), but also returns snap counts (for the revision check)."""
    log, snaps, injuries = model.load_history(cur)
    role = roles.role_features(log, snaps, injuries)
    feat = model.build_features(log, data.SCORING["PPR"], model._schedule_extra(sorted(log["season"].unique()), cur),
                                role)
    return feat, snaps


def say(*a):
    print(*a, flush=True)


def checks(feat: pd.DataFrame, espn: pd.DataFrame, snaps: pd.DataFrame) -> dict:
    """The three caveats from TRAINING_PLAN section 3, plus a mapping check."""
    rep = {}
    mapped = espn_proj.to_nflverse(espn, feat)
    played = model.trainable(feat)
    played = played[played["season"] >= 2018]
    j = played.merge(mapped[["player_id", "season", "week", "espn_proj", "espn_actual", "proj_stats"]],
                     on=["player_id", "season", "week"], how="left")

    # 0. Mapping and scoring: ESPN's own actual should equal our PPR points
    both = j.dropna(subset=["espn_actual"])
    d = (both["espn_actual"] - both["y"]).abs()
    by_pos = both.assign(ok=d < 0.15).groupby(both["position"].astype(str), observed=True)["ok"].mean().round(3)
    rep["mapping"] = {"rows with ESPN actual": len(both), "share within 0.15 pts of our PPR": round(float((d < 0.15).mean()), 4),
                      "by position": by_pos.to_dict(), "corr": round(float(np.corrcoef(both["espn_actual"], both["y"])[0, 1]), 4)}
    say("\n== Mapping check (ESPN actual vs our PPR points) ==\n", json.dumps(rep["mapping"], indent=1))

    # 3. Coverage: played rows with / without an ESPN projection
    cov = j.groupby("season").agg(played=("y", "size"), espn_proj=("espn_proj", lambda s: int(s.notna().sum())),
                                  espn_zero=("espn_proj", lambda s: int((s == 0).sum())))
    cov["missing"] = cov["played"] - cov["espn_proj"]
    cov["missing %"] = (100 * cov["missing"] / cov["played"]).round(1)
    miss = j[j["espn_proj"].isna()]
    cov_pos = (miss.groupby(miss["position"].astype(str))["y"].agg(["size", "mean"]).round(2)
               .rename(columns={"size": "missing rows", "mean": "their avg pts"}))
    rep["coverage"] = cov.reset_index().to_dict("records")
    say("\n== Coverage (played rows with a baseline, 2018+) ==\n", cov.to_string(), "\n", cov_pos.to_string())

    # 2. Byes and inactives
    keys = set(zip(played["player_id"], played["season"], played["week"]))
    m = mapped[mapped["season"] >= 2018]
    sat = m[[k not in keys for k in zip(m["player_id"], m["season"], m["week"])]]
    zero_played = j[(j["espn_proj"] == 0)]
    rep["inactives"] = {
        "ESPN rows for players with no game row (bye, inactive, or no baseline)": len(sat),
        "  of those projected > 0": int((sat["espn_proj"] > 0).sum()),
        "  their mean ESPN projection": round(float(sat.loc[sat["espn_proj"] > 0, "espn_proj"].mean()), 2),
        "played but ESPN projected exactly 0": len(zero_played),
        "  their mean actual pts": round(float(zero_played["y"].mean()), 2),
    }
    say("\n== Byes and inactives ==\n", json.dumps(rep["inactives"], indent=1))
    say("Played but ESPN projected 0, by season and position:\n",
        zero_played.groupby(["season", zero_played["position"].astype(str)]).size().unstack(fill_value=0).to_string())

    # 1a. Is it what ESPN showed before kickoff? Players who left early (in-game injury): a projection made
    # before kickoff can't know, so ESPN's projection relative to the player's own baseline should look like
    # everyone else's. If ESPN revised projections after the game, it would be much lower for them.
    sn = snaps[["player_id", "game_id", "snap"]]
    k = j.merge(sn, on=["player_id", "game_id"], how="inner")
    k = k[(k["p_snap3"] >= 0.7) & (k["espn_proj"] > 0) & (k["base"] > 5)]
    k["group"] = np.select([k["snap"] < 0.30, k["snap"] >= 0.6], ["Left early (<30% snaps)", "Normal (60%+ snaps)"], "")
    k = k[k["group"] != ""]
    k["espn / base"] = k["espn_proj"] / k["base"]
    k["actual / base"] = k["y"] / k["base"]
    rev = k.groupby("group")[["espn / base", "actual / base"]].median().round(3)
    rev["rows"] = k.groupby("group").size()
    rep["revision_check"] = rev.reset_index().to_dict("records")
    say("\n== Pre-kickoff check: regular starters (70%+ snaps over last 3), median ratio to own baseline ==\n",
        rev.to_string())
    by_season = k.pivot_table(index="season", columns="group", values="espn / base", aggfunc="median").round(3)
    say(by_season.to_string())

    # 1b. Projection detail per week: a change in how many stat lines a projection has can mark numbers that
    # were generated differently (e.g. regenerated later)
    nstats = m.dropna(subset=["proj_stats"]).assign(n=lambda d: d["proj_stats"].map(lambda s: len(json.loads(s))))
    nstats = nstats[nstats["espn_proj"] > 0]
    detail = nstats.pivot_table(index="week", columns="season", values="n", aggfunc="median")
    say("\n== Median stat lines per ESPN projection (week x season) ==\n", detail.to_string())

    # 1c. 2026: players our own pre-kickoff snapshots marked Out/Doubtful/IR, and what ESPN stored for them
    snap_dir = model.MODEL_DIR / "snapshots"
    snaps26 = [pd.read_parquet(p) for p in sorted(snap_dir.glob("PPR_2026_w*.parquet"))]
    if snaps26:
        s = pd.concat(snaps26)
        s = s.merge(m[["player_id", "season", "week", "espn_proj"]].query("season == 2026"), on=["player_id", "week"],
                    how="left")
        s["played"] = [k in keys for k in zip(s["player_id"], [2026] * len(s), s["week"])]
        tab = s.assign(status=s["status"].fillna("(none)")).groupby(["status", "played"]).agg(
            rows=("espn_proj", "size"), espn_zero=("espn_proj", lambda x: int((x == 0).sum())),
            espn_mean=("espn_proj", "mean"), ours_mean=("proj", "mean")).round(2)
        rep["snapshot_2026"] = tab.reset_index().to_dict("records")
        say("\n== 2026 weeks with our pre-kickoff snapshots: ESPN's stored projection by our status ==\n", tab.to_string())
        sat_ours = s[~s["played"] & s["status"].isna() & (s["espn_proj"].notna())]
        say(f"Players our snapshot expected to play who then didn't: {len(sat_ours)}; "
            f"ESPN stored 0 for {(sat_ours['espn_proj'] == 0).sum()} of them")
    return rep


def walk_forward(feat: pd.DataFrame, seasons) -> pd.DataFrame:
    usable = model.trainable(feat)
    preds = []
    for s in seasons:
        train, test = usable[usable["season"] < s], usable[usable["season"] == s].copy()
        models = model.fit_models(train)
        test = test.join(model.predict(models, test))
        test["vegas"] = model._vegas_baseline(train, test)
        preds.append(test)
        say(f"trained for {s} on {train['season'].min()}-{train['season'].max()} ({len(train):,} rows)")
    return pd.concat(preds)


def main():
    cur = model.current_season()
    feat, snaps = features(cur)
    espn = espn_proj.load(range(2018, cur + 1))
    rep = checks(feat, espn, snaps)

    preds = walk_forward(feat, TUNE_SEASONS)
    preds = espn_proj.attach(preds, espn)
    n_all = len(preds)
    graded = preds.dropna(subset=["espn_proj"]).copy()
    say(f"\nGraded rows: {len(graded):,} of {n_all:,} walk-forward rows ({n_all - len(graded):,} dropped: no ESPN projection)")

    tables = []
    for s, part in graded.groupby("season"):
        t = grade.table(part, PREDICTORS, H2H, by=("position",))
        t.insert(0, "test_season", s)
        t.insert(1, "train_seasons", f"{model.FIRST_SEASON}-{s - 1}")
        tables.append(t)
    long = pd.concat(tables, ignore_index=True)
    pooled = grade.table(graded, PREDICTORS, H2H, by=("position",)).assign(test_season="2018-2023",
                                                                         train_seasons="walk-forward")
    long = pd.concat([long, pooled], ignore_index=True)
    results.log("benchmark", {"model": "current (HGB, FEATURES as committed)", "scoring": "PPR",
                                 "rows": "played, has baseline, has ESPN projection", "close": grade.CLOSE,
                                 "pair_cap": grade.CAP, "ties": "half"}, long.rename(columns={"predictor": "predictor"}))

    # Significance of Model vs ESPN, pooled
    g = grade.grade(graded, PREDICTORS)
    for a in ("Model", "Baseline + Vegas", "Baseline"):
        dlt, se = grade.diff_se(g, a, "ESPN")
        say(f"{a} - ESPN start/sit: {dlt:+.2f} pts (SE {se:.2f})")

    # Pre-kickoff check, part 2: our model is pre-kickoff by construction. If it also projects regular starters
    # who later left early below their baseline (they were often playing hurt), ESPN's dip is pre-game information.
    k = graded.merge(snaps[["player_id", "game_id", "snap"]], on=["player_id", "game_id"], how="inner")
    k = k[(k["p_snap3"] >= 0.7) & (k["espn_proj"] > 0) & (k["base"] > 5)]
    k["group"] = np.select([k["snap"] < 0.30, k["snap"] >= 0.6], ["Left early (<30% snaps)", "Normal (60%+ snaps)"], "")
    k = k[k["group"] != ""].assign(**{"espn / base": lambda d: d["espn_proj"] / d["base"],
                                      "model / base": lambda d: d["proj"] / d["base"],
                                      "Q or worse on injury report": lambda d: d["inj_status"] >= 1})
    say("\n== Pre-kickoff check vs our model (2018-2023), medians ==\n",
        k.groupby("group")[["espn / base", "model / base", "Q or worse on injury report"]]
        .agg({"espn / base": "median", "model / base": "median", "Q or worse on injury report": "mean"}).round(3)
        .to_string())

    OUT.mkdir(parents=True, exist_ok=True)
    graded.assign(position=graded["position"].astype(str))[
        ["player_id", "player", "position", "team", "opp", "season", "week", "y", "base", "vegas", "proj", "floor",
         "ceiling", "espn_proj", "espn_actual"]].to_parquet(OUT / "benchmark_preds.parquet")
    (OUT / "benchmark_checks.json").write_text(json.dumps(rep, indent=1, default=str))

    pd.set_option("display.width", 200)
    ss = long[~long["predictor"].str.startswith("H2H")]
    say("\n== Start/sit % by season (All positions) ==")
    say(ss[ss["position"] == "All"].pivot(index="test_season", columns="predictor", values="Start/sit %").round(1).to_string())
    say("\n== Start/sit % by position, 2018-2023 pooled ==")
    say(ss[ss["test_season"] == "2018-2023"].pivot(index="position", columns="predictor", values="Start/sit %").round(1).to_string())
    say("\n== MAE / rank corr, pooled ==")
    say(ss[ss["test_season"] == "2018-2023"].pivot(index="position", columns="predictor", values=["MAE", "Rank corr"]).round(3).to_string())
    h = long[long["predictor"].str.startswith("H2H")]
    say("\n== Head-to-head on disagreements (A right %) ==")
    say(h.pivot_table(index=["test_season"], columns=["predictor", "position"], values="Start/sit %").round(1)
        .loc[:, (slice(None), "All")].to_string())


if __name__ == "__main__":
    main()
