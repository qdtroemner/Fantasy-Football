"""Step 3.2: play-by-play features, all as-of (only games before the one being predicted).

Player (rolling sums over the player's previous 8 games, as a share of his team's in those same games):
  pbp_rz_tgt_share, pbp_rz_car_share     targets / carries inside the opponent's 20
  pbp_i10_share                          targets + carries inside the 10
  pbp_ay_share3, pbp_adot8               air-yard share (last 3) and average depth of target (last 8)
Team (season-to-date, shrunk toward last season like the other opponent features, model._asof):
  pbp_own_proe          own pass rate over expected in neutral situations (Q1-3, win prob 20-80%, downs 1-3)
  pbp_own_plays         own offensive plays per game (pace)
  pbp_own_press_allowed own pressure rate allowed (QB hits + sacks per dropback)
  pbp_opp_press         opponent defense's pressure rate
  pbp_press_matchup     opponent pressure rate minus own pressure-allowed rate
  pbp_opp_epa_pass, pbp_opp_epa_rush   EPA per play the opponent defense allows
  pbp_opp_plays         plays the opponent's offense runs (more plays = more opportunities for a D/ST and
                        for the opponent's scoring)
"""
import numpy as np
import pandas as pd

from fantasy import model
from fantasy.data import CACHE_DIR

PLAYER = ["pbp_rz_tgt_share", "pbp_rz_car_share", "pbp_i10_share", "pbp_ay_share3", "pbp_adot8"]
TEAM = ["pbp_own_proe", "pbp_own_plays", "pbp_own_press_allowed", "pbp_opp_press", "pbp_press_matchup",
        "pbp_opp_epa_pass", "pbp_opp_epa_rush", "pbp_opp_plays"]
FEATURES = PLAYER + TEAM
COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "play_type", "pass_attempt", "rush_attempt",
        "qb_dropback", "qb_hit", "sack", "yardline_100", "receiver_player_id", "rusher_player_id", "air_yards",
        "wp", "down", "qtr", "pass_oe", "epa", "two_point_attempt"]


def load(seasons) -> pd.DataFrame:
    frames = [pd.read_parquet(CACHE_DIR / f"pbp_full_{s}.parquet", columns=COLS) for s in seasons]
    p = pd.concat(frames, ignore_index=True)
    p = p[(p["season_type"] == "REG") & p["posteam"].notna() & (p["two_point_attempt"] != 1)]
    return p[p["play_type"].isin(["pass", "run"])]


def player_game(p: pd.DataFrame) -> pd.DataFrame:
    rz, i10 = p["yardline_100"] <= 20, p["yardline_100"] <= 10
    tgt = p[p["receiver_player_id"].notna() & (p["pass_attempt"] == 1)]
    car = p[p["rusher_player_id"].notna() & (p["rush_attempt"] == 1)]
    t = tgt.assign(rz=rz[tgt.index], i10=i10[tgt.index]).groupby(["game_id", "receiver_player_id"]).agg(
        rz_tgt=("rz", "sum"), i10_tgt=("i10", "sum"), ay=("air_yards", "sum"), tgts=("rz", "size"))
    c = car.assign(rz=rz[car.index], i10=i10[car.index]).groupby(["game_id", "rusher_player_id"]).agg(
        rz_car=("rz", "sum"), i10_car=("i10", "sum"))
    t.index.names = c.index.names = ["game_id", "player_id"]
    pg = t.join(c, how="outer").fillna(0).reset_index()
    team = p.assign(rz_t=rz & p["receiver_player_id"].notna() & (p["pass_attempt"] == 1),
                    rz_c=rz & (p["rush_attempt"] == 1),
                    i10_x=i10 & ((p["receiver_player_id"].notna() & (p["pass_attempt"] == 1)) | (p["rush_attempt"] == 1)),
                    ay=p["air_yards"].where(p["receiver_player_id"].notna() & (p["pass_attempt"] == 1), 0).fillna(0))
    tm = team.groupby(["game_id", "posteam"]).agg(team_rz_tgt=("rz_t", "sum"), team_rz_car=("rz_c", "sum"),
                                                 team_i10=("i10_x", "sum"), team_ay=("ay", "sum")).reset_index()
    return pg, tm.rename(columns={"posteam": "team"})


def team_game(p: pd.DataFrame) -> pd.DataFrame:
    neutral = (p["qtr"] <= 3) & p["wp"].between(0.2, 0.8) & (p["down"] <= 3)
    g = p.assign(neutral_oe=p["pass_oe"].where(neutral), press=((p["qb_hit"] == 1) | (p["sack"] == 1)).astype(float)
                 .where(p["qb_dropback"] == 1), epa_pass=p["epa"].where(p["pass_attempt"] == 1),
                 epa_rush=p["epa"].where(p["rush_attempt"] == 1))
    tg = g.groupby(["game_id", "season", "week", "posteam", "defteam"]).agg(
        proe=("neutral_oe", "mean"), plays=("epa", "size"), press=("press", "mean"), epa_pass=("epa_pass", "mean"),
        epa_rush=("epa_rush", "mean")).reset_index()
    return tg.rename(columns={"posteam": "team", "defteam": "opp"})


def build(feat: pd.DataFrame) -> pd.DataFrame:
    """Add FEATURES to the feature table (rows keyed by player_id, game_id, team, opp)."""
    seasons = sorted(feat["season"].unique())
    p = load(seasons)
    pg, tm = player_game(p)
    df = feat.drop(columns=[c for c in FEATURES if c in feat], errors="ignore")
    df = df.merge(pg, on=["game_id", "player_id"], how="left").merge(tm, on=["game_id", "team"], how="left")
    played = df["y"].notna()
    for c in ["rz_tgt", "i10_tgt", "ay", "tgts", "rz_car", "i10_car"]:
        df[c] = df[c].where(~played, df[c].fillna(0))  # played but no plays of that kind = 0, not missing
    df = df.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

    def roll(col, n):
        return model._shifted(df, "player_id", col, lambda s: s.rolling(n, min_periods=1).sum())

    df["pbp_rz_tgt_share"] = roll("rz_tgt", 8) / roll("team_rz_tgt", 8).replace(0, np.nan)
    df["pbp_rz_car_share"] = roll("rz_car", 8) / roll("team_rz_car", 8).replace(0, np.nan)
    df["_i10"] = df["i10_tgt"] + df["i10_car"]
    df["pbp_i10_share"] = roll("_i10", 8) / roll("team_i10", 8).replace(0, np.nan)
    df["pbp_ay_share3"] = roll("ay", 3) / roll("team_ay", 3).replace(0, np.nan)
    df["pbp_adot8"] = roll("ay", 8) / roll("tgts", 8).replace(0, np.nan)
    df = df.drop(columns=["rz_tgt", "i10_tgt", "ay", "tgts", "rz_car", "i10_car", "team_rz_tgt", "team_rz_car",
                          "team_i10", "team_ay", "_i10"])

    # Team level: one row per (game, offense, defense); _asof only uses each team's earlier games
    tg = team_game(p)
    own = model._asof(tg, "team", ["proe", "plays", "press"]).rename(
        columns={"proe": "pbp_own_proe", "plays": "pbp_own_plays", "press": "pbp_own_press_allowed"})
    d = model._asof(tg, "opp", ["press", "epa_pass", "epa_rush"]).rename(
        columns={"press": "pbp_opp_press", "epa_pass": "pbp_opp_epa_pass", "epa_rush": "pbp_opp_epa_rush"})
    opp_off = model._asof(tg, "team", ["plays"]).rename(columns={"team": "opp", "plays": "pbp_opp_plays"})
    df = df.merge(own[["game_id", "team", "pbp_own_proe", "pbp_own_plays", "pbp_own_press_allowed"]],
                  on=["game_id", "team"], how="left")
    df = df.merge(d[["game_id", "opp", "pbp_opp_press", "pbp_opp_epa_pass", "pbp_opp_epa_rush"]],
                  on=["game_id", "opp"], how="left")
    df = df.merge(opp_off[["game_id", "opp", "pbp_opp_plays"]], on=["game_id", "opp"], how="left")
    df["pbp_press_matchup"] = df["pbp_opp_press"] - df["pbp_own_press_allowed"]
    return df
