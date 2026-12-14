"""Matchup model: predicts how far a player will beat or miss their own baseline, from who and where they play.

Pipeline (see docs/MODEL_GUIDE.md for the walkthrough):
  1. build_features: one row per player-game with only information known before kickoff
  2. backtest: walk-forward evaluation, training on past seasons and testing on the next one
  3. train_final + predict_upcoming: fit on everything played so far and score next week's games

Run from the project root:
  .venv/bin/python -m fantasy.model backtest   # evaluate (a few minutes)
  .venv/bin/python -m fantasy.model train      # fit final models and save them to data/model/
"""

import json
import sys
from datetime import date

import joblib
import nflreadpy as nfl
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from . import data, espn_proj, roles, seq, sleeper_proj
from .bag import BAG, BAG_MAX_FEATURES, Bag  # noqa: F401 (BAG constants re-exported)
from .data import CACHE_DIR, DST, KICKER

MODEL_DIR = CACHE_DIR / "model"
POSITIONS = ["QB", "RB", "WR", "TE", KICKER, DST]
FIRST_SEASON = 2012
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]
QUANTILES = {"floor": 0.2, "ceiling": 0.8}
SHRINK_GAMES = 3  # opponent averages are blended with last season as if it were this many games

# Inputs the model sees. Grouped so the guide and the app can explain them.
FEATURES = {
    "Player history": ["base", "p_avg3", "p_avg8", "p_std8", "p_season_avg", "p_season_games", "p_prev_avg",
                       "p_trend", "p_tgt_share3", "p_car_share3", "p_career_games"],
    "Role and health": roles.FEATURES,
    "Opponent": ["opp_pos_allow", "opp_def_sacks", "opp_def_ints", "opp_def_pts_allowed", "opp_def_yds_allowed",
                 "opp_off_sacks_taken", "opp_off_ints_thrown", "opp_off_fumbles", "opp_off_pts", "opp_off_yds"],
    "Own team": ["own_off_pts", "own_off_yds"],
    "Game": ["implied_total", "opp_implied_total", "team_spread", "total_line", "home", "dome", "division",
             "rest", "rest_diff", "temp", "wind", "week"],
    "Position": ["position"],
    # ESPN's own projection for the game (2018 on; missing before, which the trees handle). See MODEL_GUIDE 11.
    "ESPN": ["espn_proj", "espn_diff"],
    # Sleeper's projection (2018 on), a second expert: +0.19 start/sit on top of E3. See MODEL_GUIDE 11.
    "Sleeper": ["sl_proj", "sl_diff"],
}
FEATURE_COLS = [f for group in FEATURES.values() for f in group]
# Built and backtested, but not used: no gain over the inputs above (see MODEL_GUIDE.md, section 3c).
# Test one with: python -m fantasy.model backtest --compare "Run/pass"
EXPERIMENTS = {
    "Run/pass": ["own_rush_rate", "own_ypc", "own_ypa", "opp_run_funnel", "opp_ypc_allowed", "opp_ypa_allowed",
                 "exp_rush_rate"],
}
FEATURE_LABELS = {
    "base": "Baseline (blend of season and last-3 avg)", "p_avg3": "Avg pts, last 3 games",
    "p_avg8": "Avg pts, last 8 games", "p_std8": "Std of pts, last 8 games", "p_season_avg": "Season avg so far",
    "p_season_games": "Games played this season", "p_prev_avg": "Last season's avg", "p_trend": "Last 3 minus last 8",
    "p_tgt_share3": "Target share, last 3", "p_car_share3": "Carry share, last 3", "p_career_games": "Career games",
    "opp_pos_allow": "Opp pts allowed to this position (vs. league)", "opp_def_sacks": "Opp defense sacks/g",
    "opp_def_ints": "Opp defense INTs/g", "opp_def_pts_allowed": "Opp defense pts allowed/g",
    "opp_def_yds_allowed": "Opp defense yds allowed/g", "opp_off_sacks_taken": "Opp offense sacks taken/g",
    "opp_off_ints_thrown": "Opp offense INTs thrown/g", "opp_off_fumbles": "Opp offense fumbles lost/g",
    "opp_off_pts": "Opp offense pts/g", "opp_off_yds": "Opp offense yds/g", "own_off_pts": "Own offense pts/g",
    "own_off_yds": "Own offense yds/g", "implied_total": "Vegas implied team total",
    "opp_implied_total": "Vegas implied opp total", "team_spread": "Point spread", "total_line": "Over/under",
    "home": "Home game", "dome": "Indoors", "division": "Division game", "rest": "Days of rest",
    "rest_diff": "Rest advantage (days)", "temp": "Temperature", "wind": "Wind", "week": "Week",
    "position": "Position", **roles.LABELS,
    "own_rush_rate": "Own team's run rate", "own_ypc": "Own yards per carry", "own_ypa": "Own yards per dropback",
    "opp_run_funnel": "Opp run funnel (how much more teams run on them than usual)",
    "opp_ypc_allowed": "Opp yards per carry allowed", "opp_ypa_allowed": "Opp yards per dropback allowed",
    "exp_rush_rate": "Expected run rate this game (own rate + opp funnel)",
    "espn_proj": "ESPN's projection", "espn_diff": "ESPN's projection minus baseline",
    "sl_proj": "Sleeper's projection", "sl_diff": "Sleeper's projection minus baseline",
}
HGB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                  categorical_features="from_dtype", random_state=0)
# Separate models per group: kickers and D/STs score so differently from skill players that a shared model
# mostly ignores them. The small groups get smaller trees so they don't overfit ~7k rows.
GROUPS = {"Skill": ["QB", "RB", "WR", "TE"], "K": [KICKER], "DST": [DST]}
GROUP_PARAMS = {"Skill": {}, "K": dict(max_leaf_nodes=8, min_samples_leaf=50, max_iter=200),
                "DST": dict(max_leaf_nodes=8, min_samples_leaf=50, max_iter=200)}
# The projection averages BAG tree models (bag.py), each with a different seed and seeing a random 60% of the inputs at
# each split; for QB/RB/WR/TE it is then averaged 50/50 with the sequence model (seq.py). MODEL_GUIDE section 11.


# ---------------------------------------------------------------- data

def load_history(current_season: int, last_season: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Regular-season game log for every fantasy position, FIRST_SEASON through last_season, plus snap counts
    and injury reports. The log includes 0-point games for players who were on the field but had no stats."""
    last = current_season if last_season is None else last_season
    seasons = list(range(FIRST_SEASON, last + 1))
    log = data.load_all(seasons, current_season)
    log = log[(log["season_type"] == "REG") & log["position"].isin(POSITIONS)].reset_index(drop=True)
    snaps = roles.load_snaps(seasons, current_season, log)
    log = pd.concat([log, roles.zero_games(log, snaps, current_season)], ignore_index=True)
    return log, snaps, roles.load_injuries(seasons, current_season)


def _schedule_extra(seasons: list[int], current_season: int) -> pd.DataFrame:
    """Rest days, temperature, wind and run/pass tendencies per team-game (not in the game log)."""
    rows = []
    for s in seasons:
        sch = data.load_schedule(s, current_season)
        for side, other in (("home", "away"), ("away", "home")):
            rows.append(pd.DataFrame({"game_id": sch["game_id"], "team": sch[f"{side}_team"],
                                      "rest": sch[f"{side}_rest"], "rest_diff": sch[f"{side}_rest"] - sch[f"{other}_rest"],
                                      "temp": sch["temp"], "wind": sch["wind"]}))
    extra = pd.concat(rows, ignore_index=True)
    return extra.merge(team_style(seasons, current_season), on=["game_id", "team"], how="left")


def upcoming_rows(log: pd.DataFrame, season: int, current_season: int, status: pd.DataFrame | None = None) -> pd.DataFrame:
    """Placeholder rows (no stats yet) for each active player's and D/ST's next regular-season game.

    "Active" = appeared in one of their team's last 3 games, or played for the team earlier this season and is
    back on the active roster (a starter returning from injury). Stats are NaN, so feature code that only looks
    at earlier games treats these exactly like a real game that hasn't been played.
    """
    sch = data.load_schedule(season, current_season)
    todo = sch[sch["result"].isna() & (sch["game_type"] == "REG")]
    if todo.empty:
        return pd.DataFrame()
    week = int(todo["week"].min())
    games = todo[todo["week"] == week]
    # Reuse the same context join as real games by building team-game rows and running add_game_context
    cur = log[log["season"] == season]
    team_games = cur.groupby("team")["week"].apply(lambda w: set(sorted(w.unique())[-3:]))
    last = cur.sort_values("week").groupby("player_id").tail(1)
    recent = cur[cur.apply(lambda r: r["week"] in team_games.get(r["team"], set()), axis=1)]["player_id"].unique()
    back = pd.Series(False, index=last.index)
    if status is not None:
        act = status[status["status"] == "ACT"].set_index("player_id")["team"]
        back = last["player_id"].map(act).eq(last["team"])
    active = last[last["player_id"].isin(recent) | back][["player_id", "player", "position", "headshot_url", "team"]]
    if status is not None:  # a player traded since his last game plays for his new team
        now_on = status[status["status"] == "ACT"].set_index("player_id")["team"]
        active["team"] = active["player_id"].map(now_on).fillna(active["team"])
    sides = pd.concat([games[["game_id", "week", "home_team", "away_team"]].rename(columns={"home_team": "team", "away_team": "opp"}),
                       games[["game_id", "week", "away_team", "home_team"]].rename(columns={"away_team": "team", "home_team": "opp"})])
    rows = active.merge(sides, on="team")
    rows["season"], rows["season_type"] = season, "REG"
    stats = pd.DataFrame(columns=["player_id", "player_display_name"])  # QB names fall back to the schedule
    rows = data.add_game_context(rows, sch, stats)
    return rows


# ---------------------------------------------------------------- features

def team_style(seasons: list[int], current_season: int) -> pd.DataFrame:
    """Run/pass tendencies per team-game, from team box scores, using only earlier games (incl. unplayed games).

    Run rate = carries / (carries + pass attempts + sacks). A defense's *run funnel* is how much more often
    offenses run against it than those same offenses usually do (so a defense that faces run-heavy teams isn't
    mistaken for one that gets run on). Returns one row per (game_id, team) with the offense's own tendencies and
    its opponent's.
    """
    rows = []
    for s in seasons:
        sch = data.load_schedule(s, current_season)
        sch = sch[sch["game_type"] == "REG"]
        team = data._cached("team_stats", s, lambda s=s: nfl.load_team_stats([s], summary_level="week"), s >= current_season)
        team = team[team["season_type"] == "REG"][["game_id", "team", "attempts", "sacks_suffered", "carries",
                                                    "passing_yards", "sack_yards_lost", "rushing_yards"]]
        for side, other in (("home", "away"), ("away", "home")):
            g = sch[["game_id", "season", "week", f"{side}_team", f"{other}_team"]].set_axis(
                ["game_id", "season", "week", "team", "opp"], axis=1)
            rows.append(g.merge(team, on=["game_id", "team"], how="left"))
    tg = pd.concat(rows, ignore_index=True)
    drop = tg["attempts"] + tg["sacks_suffered"]
    plays = tg["carries"] + drop
    tg["rush_rate"] = tg["carries"] / plays.replace(0, np.nan)
    tg["ypc"] = tg["rushing_yards"] / tg["carries"].replace(0, np.nan)
    tg["ypa"] = (tg["passing_yards"] - tg["sack_yards_lost"]) / drop.replace(0, np.nan)
    own = _asof(tg, "team", ["rush_rate", "ypc", "ypa"])
    tg = tg.merge(own[["game_id", "team", "rush_rate", "ypc", "ypa"]].rename(
        columns={"rush_rate": "own_rush_rate", "ypc": "own_ypc", "ypa": "own_ypa"}), on=["game_id", "team"])
    tg["funnel"] = tg["rush_rate"] - tg["own_rush_rate"]  # this game vs. the offense's usual rate
    d = _asof(tg, "opp", ["funnel", "ypc", "ypa"]).rename(
        columns={"funnel": "opp_run_funnel", "ypc": "opp_ypc_allowed", "ypa": "opp_ypa_allowed"})
    tg = tg.merge(d[["game_id", "opp", "opp_run_funnel", "opp_ypc_allowed", "opp_ypa_allowed"]], on=["game_id", "opp"])
    tg["exp_rush_rate"] = tg["own_rush_rate"] + tg["opp_run_funnel"]
    return tg[["game_id", "team", *EXPERIMENTS["Run/pass"]]]


def _shifted(log: pd.DataFrame, by, col: str, fn) -> pd.Series:
    """Apply fn to each group's series shifted by one game, so a row only sees earlier games."""
    return log.groupby(by, sort=False)[col].transform(lambda s: fn(s.shift(1)))


def _asof(frame: pd.DataFrame, key: str, cols: list[str], k: float = SHRINK_GAMES) -> pd.DataFrame:
    """Per (season, key), the mean of each col over earlier games that season, shrunk toward last season.

    shrunk = (n * this_season_mean + k * last_season_mean) / (n + k). Week 1 is all last season;
    by week 9 this season dominates. Teams with no last season (or 2012) shrink toward the league mean.
    """
    frame = frame.sort_values(["season", "week"]).copy()
    g = frame.groupby([key, "season"], sort=False)
    full_season = frame.groupby([key, "season"])[cols].mean()
    league = frame.groupby("season")[cols].mean()
    out = frame[["season", "week", "game_id", key]].copy()
    for c in cols:
        prev = g[c].transform(lambda s: s.shift(1).expanding().mean())
        n = g[c].transform(lambda s: s.shift(1).notna().cumsum())
        prior_idx = pd.MultiIndex.from_arrays([frame[key], frame["season"] - 1])
        prior = full_season[c].reindex(prior_idx).to_numpy()
        prior = np.where(np.isnan(prior), league[c].reindex(frame["season"] - 1).to_numpy(), prior)
        prior = np.where(np.isnan(prior), league[c].reindex(frame["season"]).to_numpy(), prior)
        out[c] = (n * prev.fillna(0) + k * prior) / (n + k)
    return out


def build_features(log: pd.DataFrame, pts_col: str, extra: pd.DataFrame, role: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per player-game: target, baseline and every input in FEATURE_COLS, using only earlier games."""
    df = log.sort_values(["player_id", "season", "week"]).reset_index(drop=True).copy()
    df["y"] = df[pts_col]

    # Player history (all positions, crossing seasons for the rolling windows)
    df["p_avg3"] = _shifted(df, "player_id", "y", lambda s: s.rolling(3, min_periods=1).mean())
    df["p_avg8"] = _shifted(df, "player_id", "y", lambda s: s.rolling(8, min_periods=1).mean())
    df["p_std8"] = _shifted(df, "player_id", "y", lambda s: s.rolling(8, min_periods=3).std(ddof=0))
    df["p_season_avg"] = _shifted(df, ["player_id", "season"], "y", lambda s: s.expanding().mean())
    df["p_season_games"] = _shifted(df, ["player_id", "season"], "y", lambda s: s.notna().cumsum()).fillna(0)
    df["p_career_games"] = _shifted(df, "player_id", "y", lambda s: s.notna().cumsum()).fillna(0)
    season_avg = df.groupby(["player_id", "season"])["y"].mean()
    df["p_prev_avg"] = season_avg.reindex(pd.MultiIndex.from_arrays([df["player_id"], df["season"] - 1])).to_numpy()
    df["p_trend"] = df["p_avg3"] - df["p_avg8"]

    # Usage shares: player's targets/carries over the team's, last 3 games
    team_car = df.groupby(["game_id", "team"])["carries"].transform(lambda s: s.sum(min_count=1))
    df["_tgt_share"] = df["targets"] / df["team_targets"].replace(0, np.nan)
    df["_car_share"] = df["carries"] / team_car.replace(0, np.nan)
    df["p_tgt_share3"] = _shifted(df, "player_id", "_tgt_share", lambda s: s.rolling(3, min_periods=1).mean())
    df["p_car_share3"] = _shifted(df, "player_id", "_car_share", lambda s: s.rolling(3, min_periods=1).mean())

    # Baseline: half season-to-date, half last 3, blended with last season early in the year.
    # This is what the model corrects, and what the app used before the model existed.
    recent = 0.5 * df["p_season_avg"] + 0.5 * df["p_avg3"]
    w = df["p_season_games"] / (df["p_season_games"] + 2)
    blended = np.where(df["p_prev_avg"].notna(), w * recent.fillna(0) + (1 - w) * df["p_prev_avg"], recent)
    df["base"] = np.where(df["p_season_games"] > 0, blended, df["p_prev_avg"].fillna(df["p_avg8"]))

    # Opponent vs. this position: points the defense allows to the position, relative to the league
    allowed = df.groupby(["season", "week", "game_id", "opp", "position"], as_index=False)["y"].sum(min_count=1)
    allowed["key"] = allowed["opp"] + "|" + allowed["position"]
    a = _asof(allowed, "key", ["y"])
    league_pos = allowed.groupby(["season", "position"])["y"].mean()
    a["position"] = a["key"].str.split("|").str[1]
    ref = league_pos.reindex(pd.MultiIndex.from_arrays([a["season"] - 1, a["position"]])).to_numpy()
    ref = np.where(np.isnan(ref), league_pos.reindex(pd.MultiIndex.from_arrays([a["season"], a["position"]])).to_numpy(), ref)
    a["opp_pos_allow"] = a["y"] / ref
    a["opp"] = a["key"].str.split("|").str[0]
    df = df.merge(a[["game_id", "opp", "position", "opp_pos_allow"]], on=["game_id", "opp", "position"], how="left")

    # Team form from D/ST rows: each defense's sacks, INTs, points and yards allowed, and the mirror image
    # for each offense (sacks taken, INTs thrown, points and yards gained)
    dst = df[df["position"] == DST][["season", "week", "game_id", "team", "opp", "sacks", "ints", "fum_rec",
                                     "pts_allowed", "yds_allowed"]].drop_duplicates(["game_id", "team"])
    d = _asof(dst, "team", ["sacks", "ints", "pts_allowed", "yds_allowed"])
    d = d.rename(columns={"team": "opp", "sacks": "opp_def_sacks", "ints": "opp_def_ints",
                          "pts_allowed": "opp_def_pts_allowed", "yds_allowed": "opp_def_yds_allowed"})
    o = _asof(dst, "opp", ["sacks", "ints", "fum_rec", "pts_allowed", "yds_allowed"])  # grouped by the offense
    opp_off = o.rename(columns={"sacks": "opp_off_sacks_taken", "ints": "opp_off_ints_thrown", "fum_rec": "opp_off_fumbles",
                                "pts_allowed": "opp_off_pts", "yds_allowed": "opp_off_yds"})
    own_off = o[["game_id", "opp", "pts_allowed", "yds_allowed"]].rename(
        columns={"opp": "team", "pts_allowed": "own_off_pts", "yds_allowed": "own_off_yds"})
    df = df.merge(d.drop(columns=["season", "week"]), on=["game_id", "opp"], how="left")
    df = df.merge(opp_off.drop(columns=["season", "week"]), on=["game_id", "opp"], how="left")
    df = df.merge(own_off, on=["game_id", "team"], how="left")

    # Role and availability (starter vs. backup, teammates out, injury report); see roles.py
    if role is not None:
        df = df.merge(role, on=["player_id", "game_id"], how="left")
    else:
        df[roles.FEATURES] = np.nan

    # Game context
    df = df.merge(extra, on=["game_id", "team"], how="left")
    df["home"] = df["venue"].map({"Home": 1.0, "Away": 0.0, "Neutral": 0.5})
    df["dome"] = (df["roof_type"] == "Indoors").astype(float)
    df["division"] = (df["division"] == "Division").astype(float)
    df.loc[df["dome"] == 1, ["temp", "wind"]] = [70.0, 0.0]
    df["position"] = pd.Categorical(df["position"], categories=POSITIONS)
    return df


# ---------------------------------------------------------------- training

def _fit(X: pd.DataFrame, y: pd.Series, group: str, loss: str, quantile: float | None = None):
    params = HGB_PARAMS | GROUP_PARAMS[group] | {"loss": loss} | ({"quantile": quantile} if quantile is not None else {})
    if loss == "squared_error":
        return Bag(params).fit(X, y)
    return HistGradientBoostingRegressor(**params).fit(X, y)


def fit_models(train: pd.DataFrame, features: list[str] | None = None, full: pd.DataFrame | None = None,
               target_season: int | None = None, verbose: bool = False) -> dict:
    """Per position group: a mean model for the projection (bagged trees) plus quantile models for floor and
    ceiling, all trained on y - base (how far the player beats or misses their baseline).

    With `full` (the whole feature table the rows come from, needed for each player's game history) and PyTorch
    installed, also fits the QB/RB/WR/TE sequence model, early-stopped on target_season - 1."""
    models = {}
    for group, positions in GROUPS.items():
        part = train[train["position"].isin(positions)]
        # Drop inputs that never apply to this group (e.g. target share for D/STs)
        cols = [c for c in (features or FEATURE_COLS) if c in part and part[c].notna().any()
                and (c != "position" or len(positions) > 1)]
        X, resid = part[cols], part["y"] - part["base"]
        models[group] = {"features": cols, "mean": _fit(X, resid, group, "squared_error")}
        for name, q in QUANTILES.items():
            models[group][name] = _fit(X, resid, group, "quantile", q)
    if full is not None and seq.AVAILABLE:
        target = target_season or int(train["season"].max()) + 1
        models["seq"] = seq.SeqModel(models["Skill"]["features"]).fit(full, train.index, target, verbose=verbose)
    return models


def predict(models: dict, rows: pd.DataFrame, full: pd.DataFrame | None = None) -> pd.DataFrame:
    """Projection, floor and ceiling. QB/RB/WR/TE projections blend in the sequence model when the models have one
    and `full` (the feature table `rows` come from) is given; otherwise trees only."""
    out = pd.DataFrame(index=rows.index, columns=["proj", *QUANTILES], dtype=float)
    for group, positions in GROUPS.items():
        mask = rows["position"].isin(positions)
        if not mask.any():
            continue
        X = rows.loc[mask, models[group]["features"]]
        out.loc[mask, "proj"] = rows.loc[mask, "base"] + models[group]["mean"].predict(X)
        for name in QUANTILES:
            out.loc[mask, name] = rows.loc[mask, "base"] + models[group][name].predict(X)
    out["trees"] = out["proj"]
    if models.get("seq") is not None and full is not None:
        g = models["seq"].predict(full, rows)
        out["gru"] = g
        out["proj"] = out["proj"].where(g.isna(), (1 - seq.WEIGHT) * out["proj"] + seq.WEIGHT * g)
    out["matchup"] = out["proj"] - rows["base"]
    # Quantile models are fit separately, so keep floor <= proj <= ceiling
    out["floor"] = np.minimum(out["floor"], out["proj"])
    out["ceiling"] = np.maximum(out["ceiling"], out["proj"])
    return out


def trainable(feat: pd.DataFrame) -> pd.DataFrame:
    """Rows we can learn from: the game was played and the player has some history to build a baseline."""
    return feat[feat["y"].notna() & feat["base"].notna()]


# ---------------------------------------------------------------- evaluation

def _vegas_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """A simple competitor: per position, linear regression of points on baseline and Vegas implied total."""
    pred = np.full(len(test), np.nan)
    for pos in POSITIONS:
        tr, te = train[train["position"] == pos], test["position"] == pos
        cols = ["base", "implied_total", "opp_implied_total"]
        tr = tr.dropna(subset=cols)
        if tr.empty or not te.any():
            continue
        A = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy()])
        coef, *_ = np.linalg.lstsq(A, tr["y"].to_numpy(), rcond=None)
        B = np.column_stack([np.ones(te.sum()), test.loc[te, cols].fillna(test.loc[te, cols].mean()).to_numpy()])
        pred[te.to_numpy()] = B @ coef
    return pred


def _pair_accuracy(test: pd.DataFrame, col: str, close: float = 3.0, seed: int = 0) -> float:
    """Start/sit accuracy: among pairs at the same position and week whose baselines are within `close`
    points, how often does `col` rank the higher actual scorer first? An exact tie counts as half right (ESPN
    projects many players at exactly 0)."""
    rng = np.random.default_rng(seed)
    hits = total = 0
    for _, g in test.groupby(["week", "position"], observed=True):
        if len(g) < 2:
            continue
        b, y, p = g["base"].to_numpy(), g["y"].to_numpy(), g[col].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        keep = (np.abs(b[i] - b[j]) < close) & (y[i] != y[j])
        i, j = i[keep], j[keep]
        if len(i) > 400:
            pick = rng.choice(len(i), 400, replace=False)
            i, j = i[pick], j[pick]
        s = np.sign(p[i] - p[j])
        hits += np.sum(s == np.sign(y[i] - y[j])) + 0.5 * np.sum(s == 0)
        total += len(i)
    return hits / total if total else np.nan


def _rank_corr(test: pd.DataFrame, col: str) -> float:
    """Average Spearman correlation between predicted and actual points within each position-week."""
    rs = [spearmanr(g[col], g["y"]).statistic for _, g in test.groupby(["week", "position"], observed=True) if len(g) > 5]
    return float(np.nanmean(rs))


def evaluate(test: pd.DataFrame) -> dict:
    """Metrics for baseline, Vegas baseline, ESPN (when the rows have espn_proj) and model on one test set
    (needs columns base, vegas, proj, floor, ceiling)."""
    m = {}
    competitors = [("Baseline", "base"), ("Baseline + Vegas", "vegas")]
    if "espn_proj" in test and test["espn_proj"].notna().all():
        competitors.append(("ESPN", "espn_proj"))
    for name, col in competitors + [("Model", "proj")]:
        m[name] = {"MAE": float(np.mean(np.abs(test["y"] - test[col]))), "Rank corr": _rank_corr(test, col),
                   "Start/sit %": 100 * _pair_accuracy(test, col)}
    m["Model"]["Below floor %"] = float(100 * np.mean(test["y"] < test["floor"]))
    m["Model"]["Above ceiling %"] = float(100 * np.mean(test["y"] > test["ceiling"]))
    return m


def backtest(feat: pd.DataFrame, test_seasons=TEST_SEASONS, verbose: bool = True,
             features: list[str] | None = None, use_seq: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward: for each test season, train on all earlier seasons and predict that season.

    When ESPN projections are in `feat`, every predictor is graded on the rows that have one (about 0.2% have
    none), so ESPN is compared on exactly the same players. Returns (metrics table, per-row predictions).
    """
    rows, preds = [], []
    usable = trainable(feat)
    for s in test_seasons:
        train, test = usable[usable["season"] < s], usable[usable["season"] == s].copy()
        if "espn_proj" in test and test["espn_proj"].notna().any():
            test = test[test["espn_proj"].notna()]
        if test.empty:
            continue
        models = fit_models(train, features, full=feat if use_seq else None, target_season=s)
        test = test.join(predict(models, test, full=feat))
        test["vegas"] = _vegas_baseline(train, test)
        preds.append(test)
        for pos in ["All"] + POSITIONS:
            part = test if pos == "All" else test[test["position"] == pos]
            for model, vals in evaluate(part).items():
                rows.append({"Season": s, "Position": pos, "Model": model, **vals})
        if verbose:
            allm = evaluate(test)
            print(f"{s}: " + " | ".join(f"{n} MAE {v['MAE']:.2f} start/sit {v['Start/sit %']:.1f}"
                                        for n, v in allm.items()), flush=True)
    return pd.DataFrame(rows), pd.concat(preds)


def importance(models: dict, sample: pd.DataFrame, n_repeats: int = 3) -> pd.DataFrame:
    """Permutation importance per group: how much worse each mean model's error gets when one input is shuffled.
    Measured on the first of the bagged trees (the five differ only by seed), which is 5x faster than the bag."""
    from sklearn.inspection import permutation_importance
    cols = {}
    for group, positions in GROUPS.items():
        part = sample[sample["position"].isin(positions)]
        if part.empty:
            continue
        feats = models[group]["features"]
        est = models[group]["mean"]
        est = est.members_[0] if isinstance(est, Bag) else est
        r = permutation_importance(est, part[feats], part["y"] - part["base"],
                                   n_repeats=n_repeats, random_state=0, scoring="neg_mean_absolute_error")
        cols[group] = pd.Series(r.importances_mean, index=feats)
    return pd.DataFrame(cols)


# ---------------------------------------------------------------- final model and weekly scoring

def current_season() -> int:
    today = date.today()
    return today.year if today.month >= 9 else today.year - 1


def _add_game_snap(feat: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Each game's own snap share as `game_snap`. Like y, it's an outcome: never an input for that game, only part
    of the game history the sequence model reads for *later* games."""
    s = snaps.drop_duplicates(["player_id", "game_id"]).set_index(["player_id", "game_id"])["snap"]
    feat = feat.copy()
    feat["game_snap"] = s.reindex(pd.MultiIndex.from_arrays([feat["player_id"], feat["game_id"]])).to_numpy()
    return feat


def history_features(scoring: str, season: int, last_season: int | None = None) -> pd.DataFrame:
    log, snaps, injuries = load_history(season, last_season)
    role = roles.role_features(log, snaps, injuries)
    feat = build_features(log, data.SCORING[scoring], _schedule_extra(sorted(log["season"].unique()), season), role)
    feat = espn_proj.model_inputs(_add_game_snap(feat, snaps), scoring, season)
    return sleeper_proj.model_inputs(feat, scoring, season)


def _slug(scoring: str) -> str:
    return scoring.replace(" ", "_")


def train_final(scoring: str = "PPR", season: int | None = None) -> dict:
    """Fit on every played game through this week and save the models plus metadata."""
    season = season or current_season()
    feat = history_features(scoring, season)
    usable = trainable(feat)
    models = fit_models(usable, full=feat, target_season=season)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    gru = models.pop("seq", None)
    joblib.dump(models, MODEL_DIR / f"models_{_slug(scoring)}.joblib")
    gru_path = MODEL_DIR / f"gru_{_slug(scoring)}.pt"
    if gru is not None:  # saved apart so the trees still load where PyTorch isn't installed
        gru.save(gru_path)
    elif gru_path.exists():
        gru_path.unlink()
    recent = usable[usable["season"] >= season - 1]
    imp = importance(models, recent.sample(min(len(recent), 12000), random_state=0))
    imp.to_parquet(MODEL_DIR / f"importance_{_slug(scoring)}.parquet")
    meta = {"scoring": scoring, "season": season, "rows": int(len(usable)),
            "through_week": int(usable.loc[usable["season"] == season, "week"].max()) if (usable["season"] == season).any() else 0,
            "trained": date.today().isoformat(), "sequence_model": gru is not None,
            "espn_rows": int(usable["espn_proj"].notna().sum()), "sleeper_rows": int(usable["sl_proj"].notna().sum())}
    (MODEL_DIR / f"meta_{_slug(scoring)}.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_models(scoring: str = "PPR") -> tuple[dict | None, dict | None]:
    path = MODEL_DIR / f"models_{_slug(scoring)}.joblib"
    meta = MODEL_DIR / f"meta_{_slug(scoring)}.json"
    if not path.exists():
        return None, None
    models = joblib.load(path)
    gru_path = MODEL_DIR / f"gru_{_slug(scoring)}.pt"
    if seq.AVAILABLE and gru_path.exists():
        models["seq"] = seq.SeqModel.load(gru_path)
    return models, json.loads(meta.read_text()) if meta.exists() else {}


def predict_upcoming(models: dict, scoring: str = "PPR", season: int | None = None,
                     espn_status: pd.DataFrame | None = None) -> pd.DataFrame:
    """Projection, floor, ceiling and matchup effect for every active player's next game.

    `espn_status` (from espn.player_statuses) adds ESPN's live injury statuses, which catch game-day inactives.
    """
    season = season or current_season()
    log, snaps, injuries = load_history(season)
    status = roles.roster_status(season, season)
    future = upcoming_rows(log, season, season, status)
    if future.empty:
        return pd.DataFrame()
    week = int(future["week"].min())
    live = None
    if espn_status is not None and not espn_status.empty:
        from . import espn  # local import: espn imports data, and only this path needs it
        players = log.drop_duplicates("player_id", keep="last").set_index("player_id")[["player", "position"]]
        live = espn.map_ids(espn_status, players)["injury"]
    out_ids, label = roles.upcoming_out(injuries, status, season, week, live)
    both = pd.concat([log, future], ignore_index=True)
    role = roles.role_features(both, snaps, injuries, out_ids, set(future["game_id"]))
    feat = build_features(both, data.SCORING[scoring], _schedule_extra(sorted(both["season"].unique()), season), role)
    # ESPN's projection for the upcoming week is fetched now, so it's their latest pre-kickoff number
    feat = espn_proj.model_inputs(_add_game_snap(feat, snaps), scoring, season, live_week=(season, week))
    feat = sleeper_proj.model_inputs(feat, scoring, season, live_week=(season, week))  # likewise, live
    nxt = feat[feat["y"].isna() & feat["game_id"].isin(future["game_id"]) & feat["base"].notna()]
    out = nxt[["player_id", "player", "position", "team", "opp", "week", "game_id", "venue", "base", "implied_total",
               "opp_pos_allow", "exp_share", "depth", "vac_share", "ret_share", "espn_proj", "sl_proj"]].join(
        predict(models, nxt, full=feat))
    out["position"] = out["position"].astype(str)
    out = out.set_index("player_id")
    # Players who won't play (Out, Doubtful, IR, suspended) project to 0
    out["status"] = label.reindex(out.index)
    gone = out.index.isin(list(out_ids))
    out.loc[gone, ["proj", "floor", "ceiling"]] = 0.0
    out["matchup"] = out["proj"] - out["base"]
    out.attrs["espn_live"] = feat.attrs.get("espn_live")  # True / False (fetch failed) for the upcoming week
    out.attrs["sleeper_live"] = feat.attrs.get("sleeper_live")
    return out


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "backtest"
    season = current_season()
    if cmd == "backtest":
        flag = argv.index("--compare") + 1 if "--compare" in argv else -1
        scoring = next((a for i, a in enumerate(argv[2:], 2) if not a.startswith("--") and i != flag), "PPR")
        feat = history_features(scoring, season, last_season=max(TEST_SEASONS))
        if "--compare" in argv:  # same data with vs. without one feature group, to measure what it adds
            group = argv[argv.index("--compare") + 1] if len(argv) > argv.index("--compare") + 1 else "Role and health"
            if group in EXPERIMENTS:  # unused group: compare the current model against the current model plus it
                print(f"With {group} features:")
                alt, _ = backtest(feat, features=FEATURE_COLS + EXPERIMENTS[group])
            else:
                print(f"Without {group} features:")
                alt, _ = backtest(feat, features=[c for c in FEATURE_COLS if c not in FEATURES[group]])
            print(alt[alt["Position"] == "All"].groupby("Model")[["MAE", "Rank corr", "Start/sit %"]].mean().round(3))
            print(alt.groupby(["Position", "Model"])["Start/sit %"].mean().unstack()["Model"].round(1))
            print("Current model:")
        metrics, preds = backtest(feat)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        metrics.to_parquet(MODEL_DIR / f"backtest_{scoring.replace(' ', '_')}.parquet")
        keep = ["player_id", "player", "position", "team", "opp", "season", "week", "y", "base", "vegas", "proj",
                "floor", "ceiling", "espn_proj", "sl_proj", "trees", "gru"]
        keep = [c for c in keep if c in preds]
        preds[keep].assign(position=preds["position"].astype(str)).to_parquet(
            MODEL_DIR / f"backtest_preds_{scoring.replace(' ', '_')}.parquet")
        print(metrics[metrics["Position"] == "All"].groupby("Model")[["MAE", "Rank corr", "Start/sit %"]].mean().round(3))
    elif cmd == "train":
        for scoring in (argv[2:] or ["PPR", "Half PPR", "Standard"]):
            print(train_final(scoring, season))
    else:
        raise SystemExit(f"unknown command {cmd!r}; use backtest or train")


if __name__ == "__main__":
    main(sys.argv)
