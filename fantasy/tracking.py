"""Keep each week's projections and grade them against what actually happened.

Two sources:
  - "Before kickoff": saved whenever next week's projections are computed (app load, Retrain, or
    `python -m fantasy.tracking snapshot`). A game's rows are frozen once it kicks off, so the last projection
    made before kickoff is what gets graded.
  - "Reconstructed": for games with no saved projection, a model trained only on games before that week
    projects it after the fact. Fair on information, except that it knows who was active (it only sees
    players who played), so it's slightly easier than the real thing.

Run from the project root:
  .venv/bin/python -m fantasy.tracking snapshot [scorings...]      # save projections for upcoming games
  .venv/bin/python -m fantasy.tracking reconstruct [scoring]       # fill past weeks of this season
"""

import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import data, model

SNAP_DIR = model.MODEL_DIR / "snapshots"
BEFORE, RECON = "Before kickoff", "Reconstructed"
KEEP = ["player", "position", "team", "opp", "week", "game_id", "venue", "base", "proj", "floor", "ceiling", "status",
        "espn_proj", "sl_proj"]
EASTERN = ZoneInfo("America/New_York")


def _path(scoring: str, season: int, week: int):
    return SNAP_DIR / f"{scoring.replace(' ', '_')}_{season}_w{week:02d}.parquet"


def kickoffs(season: int) -> pd.Series:
    """Kickoff time (US Eastern) per game_id."""
    sch = data.load_schedule(season, season)
    t = pd.to_datetime(sch["gameday"] + " " + sch["gametime"].fillna("13:00"))
    return pd.Series(t.dt.tz_localize(EASTERN).to_numpy(), index=sch["game_id"])


def _merge(old: pd.DataFrame | None, new: pd.DataFrame, replace_games) -> pd.DataFrame:
    """Rows of `new` for games in replace_games win; every other game keeps its old rows."""
    if old is None or old.empty:
        return new
    return pd.concat([old[~old["game_id"].isin(replace_games)], new[new["game_id"].isin(replace_games)]])


def save_snapshot(preds: pd.DataFrame, scoring: str, season: int, now: datetime | None = None) -> int:
    """Store projections for games that haven't kicked off yet. Returns how many games were saved."""
    if preds.empty or "game_id" not in preds.columns:
        return 0
    now = now or datetime.now(EASTERN)
    kick = kickoffs(season)
    future = [g for g in preds["game_id"].unique() if g in kick.index and kick[g] > now]
    if not future:
        return 0
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    rows = preds.reset_index()[["player_id"] + [c for c in KEEP if c in preds.columns]].copy()
    rows["source"], rows["saved"] = BEFORE, now.isoformat(timespec="minutes")
    for week, part in rows.groupby("week"):
        path = _path(scoring, season, int(week))
        old = pd.read_parquet(path) if path.exists() else None
        _merge(old, part, future).to_parquet(path)
    return len(future)


def reconstruct(scoring: str, season: int, weeks: list[int] | None = None, progress=print) -> list[int]:
    """Back-fill projections for played games with no saved snapshot, one model per week trained only on
    earlier games. Returns the weeks it filled. Takes about 30-60 seconds per week."""
    feat = model.history_features(scoring, season)
    usable = model.trainable(feat)
    played = feat[(feat["season"] == season) & feat["y"].notna()]
    done = []
    for week in weeks or sorted(played["week"].unique()):
        path = _path(scoring, season, int(week))
        old = pd.read_parquet(path) if path.exists() else None
        have = set(old.loc[old["source"] == BEFORE, "game_id"]) if old is not None else set()
        test = played[(played["week"] == week) & ~played["game_id"].isin(have) & played["base"].notna()]
        if test.empty:
            continue
        progress(f"Week {week}: training on games before it…")
        train = usable[(usable["season"] < season) | ((usable["season"] == season) & (usable["week"] < week))]
        out = test.join(model.predict(model.fit_models(train, full=feat, target_season=season), test, full=feat))
        out = out.assign(position=out["position"].astype(str), status=np.nan, source=RECON,
                         saved=datetime.now(EASTERN).isoformat(timespec="minutes"))
        rows = out[["player_id"] + KEEP + ["source", "saved"]]
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        _merge(old, rows, set(test["game_id"])).to_parquet(path)
        done.append(int(week))
    return done


def load(scoring: str, season: int) -> pd.DataFrame:
    files = sorted(SNAP_DIR.glob(f"{scoring.replace(' ', '_')}_{season}_w*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def grade(snaps: pd.DataFrame, log: pd.DataFrame, pts_col: str, season: int) -> pd.DataFrame:
    """Projections joined to actual points. A projected player whose game finished without him scores 0
    (that's what you'd have gotten). Only finished games."""
    if snaps.empty:
        return snaps
    sch = data.load_schedule(season, season)
    final = set(sch.loc[sch["result"].notna(), "game_id"])
    g = snaps[snaps["game_id"].isin(final)].copy()
    actual = log.drop_duplicates(["player_id", "game_id"]).set_index(["player_id", "game_id"])[pts_col]
    g["actual"] = actual.reindex(pd.MultiIndex.from_arrays([g["player_id"], g["game_id"]])).fillna(0.0).to_numpy()
    g["miss"] = g["actual"] - g["proj"]
    g["in_range"] = (g["actual"] >= g["floor"]) & (g["actual"] <= g["ceiling"])
    return g.assign(espn_proj=_espn_for(g, log, pts_col, season))


def _espn_for(g: pd.DataFrame, log: pd.DataFrame, pts_col: str, season: int) -> pd.Series:
    """ESPN's projection for each graded row: the one saved with the snapshot, else ESPN's stored projection for
    that week (downloaded later; experiments/ found ESPN doesn't revise these after the games)."""
    from . import espn_proj
    saved = g["espn_proj"] if "espn_proj" in g else pd.Series(np.nan, index=g.index)
    if saved.notna().all():
        return saved
    scoring = next((k for k, v in data.SCORING.items() if v == pts_col), "PPR")
    feat = g.assign(season=season, base=g["base"])
    try:
        cached = espn_proj.model_inputs(feat, scoring, season)["espn_proj"]
    except Exception as e:  # grading still works without ESPN
        print(f"ESPN projections unavailable for grading ({e})")
        return saved
    return saved.fillna(pd.Series(cached.to_numpy(), index=g.index))


def week_summary(graded: pd.DataFrame, min_proj: float = 5.0) -> pd.DataFrame:
    """Per week: average miss for model vs. baseline and ESPN, % inside Low-High, and close-call start/sit
    accuracy, over fantasy-relevant players (projected or baseline at least min_proj). ESPN columns use the
    players ESPN projected."""
    rows = []
    for week, g in graded.groupby("week"):
        g = g[(g["proj"] >= min_proj) | (g["base"] >= min_proj)].rename(columns={"actual": "y"})
        if g.empty:
            continue
        e = g[g["espn_proj"].notna()] if "espn_proj" in g else g.iloc[:0]
        rows.append({"Week": int(week), "Players": len(g),
                     "Model miss": float(np.mean(np.abs(g["y"] - g["proj"]))),
                     "Baseline miss": float(np.mean(np.abs(g["y"] - g["base"]))),
                     "In range %": float(100 * g.loc[g["status"].isna() | (g["proj"] > 0)].pipe(
                         lambda d: ((d["y"] >= d["floor"]) & (d["y"] <= d["ceiling"])).mean())),
                     "ESPN miss": float(np.mean(np.abs(e["y"] - e["espn_proj"]))) if len(e) else np.nan,
                     "Model start/sit %": 100 * model._pair_accuracy(g, "proj"),
                     "ESPN start/sit %": 100 * model._pair_accuracy(e, "espn_proj") if len(e) else np.nan,
                     "Model start/sit % (ESPN rows)": 100 * model._pair_accuracy(e, "proj") if len(e) else np.nan,
                     "Baseline start/sit %": 100 * model._pair_accuracy(g, "base"),
                     "Source": ", ".join(sorted(g["source"].unique()))})
    return pd.DataFrame(rows)


def espn_statuses(season: int) -> pd.DataFrame | None:
    """ESPN live statuses using the league in .streamlit/secrets.toml, or None if it isn't set up or fails."""
    import tomllib
    from pathlib import Path
    from . import espn
    path = Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml"
    try:
        cfg = tomllib.loads(path.read_text())["espn"]
        return espn.player_statuses(str(cfg["league_id"]), season, cfg.get("espn_s2", ""), cfg.get("swid", ""))
    except Exception as e:  # snapshots still work from the NFL injury report alone
        print(f"ESPN statuses unavailable ({e}); using the NFL injury report only")
        return None


def snapshot_all(scorings=("PPR", "Half PPR", "Standard"), season: int | None = None) -> None:
    season = season or model.current_season()
    live = espn_statuses(season)
    for scoring in scorings:
        models, _ = model.load_models(scoring)
        if models is None:
            print(f"{scoring}: no trained model")
            continue
        n = save_snapshot(model.predict_upcoming(models, scoring, season, live), scoring, season)
        print(f"{scoring}: saved projections for {n} games")


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "snapshot"
    if cmd == "snapshot":
        snapshot_all(argv[2:] or ("PPR", "Half PPR", "Standard"))
    elif cmd == "reconstruct":
        scoring = argv[2] if len(argv) > 2 else "PPR"
        print("Filled weeks:", reconstruct(scoring, model.current_season()))
    else:
        raise SystemExit(f"unknown command {cmd!r}; use snapshot or reconstruct")


if __name__ == "__main__":
    main(sys.argv)
