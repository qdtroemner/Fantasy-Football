"""Load NFL weekly player stats + schedules from nflverse and join them into one game-log table."""

from __future__ import annotations

import time
from pathlib import Path

import nflreadpy as nfl
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data"
FANTASY_POSITIONS = ["QB", "RB", "WR", "TE"]
KICKER, DST = "K", "DST"
CURRENT_SEASON_MAX_AGE_S = 6 * 3600  # refresh in-progress season data every 6 hours

SCORING = {
    "PPR": "pts_ppr",
    "Half PPR": "pts_half",
    "Standard": "pts_std",
}
REC_PTS = {"PPR": 1.0, "Half PPR": 0.5, "Standard": 0.0}

STAT_COLS = [
    "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
    "carries", "rushing_yards", "rushing_tds",
    "receptions", "targets", "receiving_yards", "receiving_tds", "target_share", "receiving_air_yards",
    "rushing_fumbles_lost", "receiving_fumbles_lost", "sack_fumbles_lost", "special_teams_tds",
    "passing_2pt_conversions", "rushing_2pt_conversions", "receiving_2pt_conversions",
]
KICK_COLS = [
    "fg_made", "fg_att", "fg_missed", "fg_blocked", "fg_long", "fg_made_list", "fg_missed_list", "fg_blocked_list",
    "fg_made_0_19", "fg_made_20_29", "fg_made_30_39", "fg_made_40_49", "fg_made_50_59", "fg_made_60_",
    "fg_missed_0_19", "fg_missed_20_29", "fg_missed_30_39", "fg_missed_40_49", "fg_missed_50_59", "fg_missed_60_",
    "pat_made", "pat_att", "pat_missed", "gwfg_made", "gwfg_att",
]
DST_COLS = ["sacks", "ints", "fum_rec", "def_td", "st_td", "safeties", "blocks", "pts_allowed", "yds_allowed"]
COORDINATORS_CSV = Path(__file__).resolve().parent / "coordinators.csv"

# ESPN default scoring. Kickers: FG 0-39 = 3, 40-49 = 4, 50+ = 5, any miss = -1, PAT = 1, missed PAT = -1.
# D/ST: sack 1, INT 2, fumble recovery 2, TD 6, safety 2, blocked kick 2, plus the tiers below.
PTS_ALLOWED_TIERS = [(0, 5), (6, 4), (13, 3), (17, 1), (27, 0), (34, -1), (45, -3), (float("inf"), -5)]
YDS_ALLOWED_TIERS = [(99, 5), (199, 3), (299, 2), (349, 0), (399, -1), (449, -3), (499, -5), (549, -6), (float("inf"), -7)]


def _cached(name: str, season: int, loader, is_current: bool) -> pd.DataFrame:
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}_{season}.parquet"
    fresh = path.exists() and (not is_current or time.time() - path.stat().st_mtime < CURRENT_SEASON_MAX_AGE_S)
    if fresh:
        return pd.read_parquet(path)
    df = loader().to_pandas()
    df.to_parquet(path)
    return df


def load_season(season: int, current_season: int) -> pd.DataFrame:
    is_current = season >= current_season
    stats = _cached("stats", season, lambda: nfl.load_player_stats([season], summary_level="week"), is_current)
    sched = _cached("schedule", season, lambda: nfl.load_schedules([season]), is_current)
    team = _cached("team_stats", season, lambda: nfl.load_team_stats([season], summary_level="week"), is_current)
    return pd.concat([build_game_log(stats, sched), build_dst_log(team, sched, stats)], ignore_index=True)


def load_schedule(season: int, current_season: int) -> pd.DataFrame:
    return _cached("schedule", season, lambda: nfl.load_schedules([season]), season >= current_season)


def kicker_points(df: pd.DataFrame) -> pd.Series:
    fg = (3 * (df["fg_made_0_19"] + df["fg_made_20_29"] + df["fg_made_30_39"])
          + 4 * df["fg_made_40_49"] + 5 * (df["fg_made_50_59"] + df["fg_made_60_"]))
    return fg - (df["fg_att"] - df["fg_made"]) + df["pat_made"] - (df["pat_att"] - df["pat_made"])


def _tier_points(values: pd.Series, tiers) -> pd.Series:
    def one(v):
        if pd.isna(v):
            return 0
        return next(pts for upper, pts in tiers if v <= upper)
    return values.map(one)


def dst_points(df: pd.DataFrame) -> pd.Series:
    return (df["sacks"] + 2 * (df["ints"] + df["fum_rec"] + df["safeties"] + df["blocks"])
            + 6 * (df["def_td"] + df["st_td"])
            + _tier_points(df["pts_allowed"], PTS_ALLOWED_TIERS) + _tier_points(df["yds_allowed"], YDS_ALLOWED_TIERS))


def build_game_log(stats: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    # Team targets per game, counted over every position before filtering, for target share
    team_targets = (stats.groupby(["game_id", "team"], as_index=False)[["targets", "receiving_air_yards"]].sum()
                    .rename(columns={"targets": "team_targets", "receiving_air_yards": "team_air_yards"}))
    df = stats[stats["position"].isin(FANTASY_POSITIONS + [KICKER])].copy()
    df = df[["player_id", "player_display_name", "position", "headshot_url", "season", "week",
             "season_type", "game_id", "team", "opponent_team", "fantasy_points", "fantasy_points_ppr",
             *STAT_COLS, *KICK_COLS]]
    df = df.rename(columns={"player_display_name": "player", "opponent_team": "opp"})
    num_kick = [c for c in KICK_COLS if not c.endswith("_list")]
    df[STAT_COLS + num_kick] = df[STAT_COLS + num_kick].fillna(0)
    df["pts_std"] = df["fantasy_points"].fillna(0)
    df["pts_ppr"] = df["fantasy_points_ppr"].fillna(0)
    df["pts_half"] = df["pts_std"] + 0.5 * df["receptions"]
    # nflverse leaves kickers at 0 fantasy points, so score them here (same in every format)
    is_k = df["position"] == KICKER
    for col in ("pts_std", "pts_ppr", "pts_half"):
        df.loc[is_k, col] = kicker_points(df[is_k])
    df = df.drop(columns=["fantasy_points", "fantasy_points_ppr"])
    df = df.merge(team_targets, on=["game_id", "team"], how="left")
    return add_game_context(df, sched, stats)


def build_dst_log(team: pd.DataFrame, sched: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game for team defense / special teams, in the same shape as the player log."""
    opp = team[["game_id", "team", "passing_yards", "sack_yards_lost", "rushing_yards"]].rename(columns={"team": "opponent_team"})
    opp["yds_allowed"] = opp["passing_yards"].fillna(0) - opp["sack_yards_lost"].fillna(0) + opp["rushing_yards"].fillna(0)
    df = team.merge(opp[["game_id", "opponent_team", "yds_allowed"]], on=["game_id", "opponent_team"], how="left")
    df = df.fillna({c: 0 for c in ["def_sacks", "def_interceptions", "fumble_recovery_opp", "def_tds", "special_teams_tds",
                                   "def_safeties", "def_punt_blocks", "def_fg_blocks", "def_pat_blocks"]})
    out = pd.DataFrame({
        "player_id": "DST-" + df["team"], "player": df["team"] + " D/ST", "position": DST, "headshot_url": None,
        "season": df["season"], "week": df["week"], "season_type": df["season_type"], "game_id": df["game_id"],
        "team": df["team"], "opp": df["opponent_team"],
        "sacks": df["def_sacks"], "ints": df["def_interceptions"], "fum_rec": df["fumble_recovery_opp"],
        "def_td": df["def_tds"], "st_td": df["special_teams_tds"], "safeties": df["def_safeties"],
        "blocks": df["def_punt_blocks"] + df["def_fg_blocks"] + df["def_pat_blocks"],
        "yds_allowed": df["yds_allowed"],
    })
    games = sched[["game_id", "home_team", "home_score", "away_score"]]
    out = out.merge(games, on="game_id", how="left")
    out["pts_allowed"] = out["away_score"].where(out["team"] == out["home_team"], out["home_score"])
    out = out.drop(columns=["home_team", "home_score", "away_score"])
    out["pts_std"] = out["pts_ppr"] = out["pts_half"] = dst_points(out)
    return add_game_context(out, sched, stats)


def add_game_context(df: pd.DataFrame, sched: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Join schedule info: venue, betting lines, result, roof, both teams' starting QBs, coordinators."""
    games = sched[["game_id", "gameday", "home_team", "away_team", "home_score", "away_score",
                   "location", "spread_line", "total_line", "div_game", "roof", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"]]
    df = df.merge(games, on="game_id", how="left")

    is_home = df["team"] == df["home_team"]
    # Schedules spell some QB names inconsistently (e.g. with and without "Jr."), so name them by player id
    qb_names = stats.dropna(subset=["player_id"]).drop_duplicates("player_id").set_index("player_id")["player_display_name"]
    qb_id = df["home_qb_id"].where(is_home, df["away_qb_id"])
    df["team_qb"] = (qb_id.map(qb_names)
                     .fillna(df["home_qb_name"].where(is_home, df["away_qb_name"]))
                     .fillna("Unknown"))
    opp_qb_id = df["away_qb_id"].where(is_home, df["home_qb_id"])
    df["opp_qb"] = (opp_qb_id.map(qb_names)
                    .fillna(df["away_qb_name"].where(is_home, df["home_qb_name"]))
                    .fillna("Unknown"))
    df["venue"] = is_home.map({True: "Home", False: "Away"})
    df.loc[df["location"] == "Neutral", "venue"] = "Neutral"

    # spread_line is from the home team's perspective (positive = home favored)
    df["team_spread"] = df["spread_line"].where(is_home, -df["spread_line"])
    df["implied_total"] = df["total_line"] / 2 + df["team_spread"] / 2
    df["opp_implied_total"] = df["total_line"] / 2 - df["team_spread"] / 2
    team_score = df["home_score"].where(is_home, df["away_score"])
    opp_score = df["away_score"].where(is_home, df["home_score"])
    df["margin"] = team_score - opp_score
    df["result"] = pd.cut(df["margin"], [-1000, -0.5, 0.5, 1000], labels=["Loss", "Tie", "Win"]).astype(str)
    df["favorite"] = df["team_spread"].map(lambda s: "Favored" if s > 0 else ("Underdog" if s < 0 else "Pick'em"))
    df["division"] = df["div_game"].map({1: "Division", 0: "Non-division"})
    df["roof_type"] = df["roof"].map({"dome": "Indoors", "closed": "Indoors", "open": "Outdoors", "outdoors": "Outdoors"})
    df = df.drop(columns=["home_team", "away_team", "home_score", "away_score", "location", "div_game", "roof",
                          "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"])
    return attach_coordinators(df)


def attach_coordinators(df: pd.DataFrame) -> pd.DataFrame:
    """Label each game with the team's offensive coordinator and play-caller from coordinators.csv.

    Each row applies from its start_week until the team's next row, so mid-season changes carry forward.
    """
    if not COORDINATORS_CSV.exists():
        return df.assign(oc="Unknown", play_caller="Unknown")
    oc = pd.read_csv(COORDINATORS_CSV)
    oc["team"] = oc["team"].replace({"OAK": "LV"})
    oc = oc.rename(columns={"offensive_coordinator": "oc", "start_week": "week"})[["season", "team", "week", "oc", "play_caller"]]
    oc["play_caller"] = oc["play_caller"].fillna(oc["oc"])
    oc[["season", "week"]] = oc[["season", "week"]].astype("int64")
    team = df["team"].replace({"OAK": "LV"})
    merged = pd.merge_asof(
        df.assign(_team=team, _order=range(len(df)), season=df["season"].astype("int64"),
                  week=df["week"].astype("int64")).sort_values("week"),
        oc.rename(columns={"team": "_team"}).sort_values("week"),
        on="week", by=["season", "_team"], direction="backward",
    )
    merged = merged.sort_values("_order").drop(columns=["_team", "_order"]).reset_index(drop=True)
    merged[["oc", "play_caller"]] = merged[["oc", "play_caller"]].fillna("Unknown")
    return merged


def load_all(seasons: list[int], current_season: int) -> pd.DataFrame:
    return pd.concat([load_season(s, current_season) for s in seasons], ignore_index=True)


RAW_STAT_COLS = ["attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
                 "sack_yards_lost", "carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards",
                 "receiving_tds", "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost",
                 "def_sacks", "def_qb_hits", "def_tackles_for_loss", "def_tackles_solo", "def_tackle_assists",
                 "def_interceptions", "def_pass_defended", "def_fumbles_forced", "fumble_recovery_opp", "def_tds",
                 "def_safeties"]


def load_player_stats(seasons: list[int], current_season: int) -> pd.DataFrame:
    """Every player's weekly box score, all positions including defense, for team and player breakdowns."""
    frames = []
    for s in seasons:
        stats = _cached("stats", s, lambda s=s: nfl.load_player_stats([s], summary_level="week"), s >= current_season)
        stats = stats[["player_id", "player_display_name", "position", "season", "week", "season_type", "game_id",
                       "team", "opponent_team", *RAW_STAT_COLS]]
        frames.append(stats.rename(columns={"player_display_name": "player", "opponent_team": "opp"}))
    df = pd.concat(frames, ignore_index=True)
    df[RAW_STAT_COLS] = df[RAW_STAT_COLS].fillna(0)
    df["scrimmage_tds"] = df["rushing_tds"] + df["receiving_tds"]
    df["fumbles_lost"] = df["sack_fumbles_lost"] + df["rushing_fumbles_lost"] + df["receiving_fumbles_lost"]
    df["tackles"] = df["def_tackles_solo"] + df["def_tackle_assists"]
    return df


def team_scores(seasons: list[int], current_season: int) -> pd.DataFrame:
    """Points scored and allowed per team-game, from schedules (played games only)."""
    rows = []
    for s in seasons:
        sched = load_schedule(s, current_season).dropna(subset=["home_score"])
        for side, other in (("home", "away"), ("away", "home")):
            rows.append(pd.DataFrame({"game_id": sched["game_id"], "season": sched["season"], "week": sched["week"],
                                      "team": sched[f"{side}_team"], "pts_for": sched[f"{side}_score"],
                                      "pts_against": sched[f"{other}_score"]}))
    return pd.concat(rows, ignore_index=True)
