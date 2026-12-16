"""Preseason player-season table for the draft model: one row per (player, season) with only what was known before
week 1, plus the season's outcome.

Pool: QB/RB/WR/TE on a week-1 roster (active, reserve, PUP, inactive, suspended...), 2012 on. Week-1 rosters are a
few days after most drafts, so final cuts and late trades are slightly ahead of draft day; everything else is from
earlier seasons or the offseason (age, NFL draft slot, team changes, teammates who left or arrived).

Outcome (fantasy season = weeks 1-17): pts (PPR total), games, ppg. The current season is partial (weeks played).

Run from the project root:  .venv/bin/python -m draft.dataset
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fantasy.data import CACHE_DIR

OUT = CACHE_DIR / "draft"
EXTRA = CACHE_DIR / "extra"
POS = ["QB", "RB", "WR", "TE"]
FIRST, LAST = 2012, 2026
FANTASY_WEEKS = 17
POOL_STATUS = {"ACT", "RES", "INA", "PUP", "SUS", "NWT", "RSN", "RSR", "EXE"}
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX", "WSH": "WAS", "LAR": "LA",
            "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "SL": "LA"}


def weekly() -> pd.DataFrame:
    """Regular-season weekly stats, every position (team totals need them all), 1999 on."""
    old = pd.read_parquet(EXTRA / "stats_1999_2011.parquet")
    new = [pd.read_parquet(CACHE_DIR / f"stats_{y}.parquet") for y in range(2012, LAST + 1)]
    cols = list(new[0].columns)
    df = pd.concat([old[[c for c in cols if c in old]], *new], ignore_index=True)
    df = df[df["season_type"] == "REG"].copy()
    df["team"] = df["team"].replace(TEAM_FIX)
    num = df.select_dtypes("number").columns
    df[num] = df[num].fillna(0)
    return df


def team_week(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["season", "week", "team"], as_index=False)
            .agg(tm_att=("attempts", "sum"), tm_car=("carries", "sum"), tm_tgt=("targets", "sum"),
                 tm_air=("receiving_air_yards", "sum"), tm_pts=("fantasy_points_ppr", "sum")))


def season_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per player-season usage and production (all regular-season weeks), one row per player and season."""
    d = df[df["position"].isin(POS)].merge(team_week(df), on=["season", "week", "team"], how="left")
    d["rz"] = 0  # placeholder kept simple; red-zone usage comes from opportunity data below
    d["late"] = d["week"] >= d.groupby("season")["week"].transform("max") - 7
    g = d.groupby(["player_id", "season"])
    out = g.agg(
        position=("position", "last"), team_last=("team", "last"), g=("week", "size"),
        pts=("fantasy_points_ppr", "sum"), att=("attempts", "sum"), pass_yd=("passing_yards", "sum"),
        pass_td=("passing_tds", "sum"), ints=("passing_interceptions", "sum"), pass_epa=("passing_epa", "sum"),
        car=("carries", "sum"), rush_yd=("rushing_yards", "sum"), rush_td=("rushing_tds", "sum"),
        rush_epa=("rushing_epa", "sum"), tgt=("targets", "sum"), rec=("receptions", "sum"),
        rec_yd=("receiving_yards", "sum"), rec_td=("receiving_tds", "sum"), air=("receiving_air_yards", "sum"),
        rec_epa=("receiving_epa", "sum"), yac=("receiving_yards_after_catch", "sum"),
        fd=("rushing_first_downs", "sum"), rec_fd=("receiving_first_downs", "sum"),
        tm_att=("tm_att", "sum"), tm_car=("tm_car", "sum"), tm_tgt=("tm_tgt", "sum"), tm_air=("tm_air", "sum"),
    ).reset_index()
    late = d[d["late"]].groupby(["player_id", "season"]).agg(g_late=("week", "size"), pts_late=("fantasy_points_ppr", "sum"))
    out = out.merge(late.reset_index(), on=["player_id", "season"], how="left").fillna({"g_late": 0, "pts_late": 0})
    gg = out["g"].clip(lower=1)
    out["ppg"] = out["pts"] / gg
    out["ppg_late"] = out["pts_late"] / out["g_late"].clip(lower=1)
    for c in ["att", "car", "tgt", "rec", "pass_yd", "rush_yd", "rec_yd", "air"]:
        out[f"{c}_pg"] = out[c] / gg
    out["tds_pg"] = (out["pass_td"] + out["rush_td"] + out["rec_td"]) / gg
    out["car_share"] = out["car"] / out["tm_car"].replace(0, np.nan)
    out["tgt_share"] = out["tgt"] / out["tm_tgt"].replace(0, np.nan)
    out["air_share"] = out["air"] / out["tm_air"].replace(0, np.nan)
    out["wopr"] = 1.5 * out["tgt_share"].fillna(0) + 0.7 * out["air_share"].fillna(0)
    out["ypc"] = out["rush_yd"] / out["car"].replace(0, np.nan)
    out["ypt"] = out["rec_yd"] / out["tgt"].replace(0, np.nan)
    out["catch_rate"] = out["rec"] / out["tgt"].replace(0, np.nan)
    out["ypa"] = out["pass_yd"] / out["att"].replace(0, np.nan)
    out["epa_play"] = (out["pass_epa"] + out["rush_epa"] + out["rec_epa"]) / (out["att"] + out["car"] + out["tgt"]).replace(0, np.nan)
    out["td_rate"] = (out["rush_td"] + out["rec_td"]) / (out["car"] + out["tgt"]).replace(0, np.nan)
    return out


def opportunity() -> pd.DataFrame:
    """Expected PPR points from usage (ffopportunity), per player-season: xfp per game and points over expected."""
    o = pd.read_parquet(EXTRA / "ff_opportunity.parquet")
    o = o[o["week"] <= 18]
    o["season"] = o["season"].astype(int)
    g = o.groupby(["player_id", "season"]).agg(xfp=("total_fantasy_points_exp", "sum"),
                                               fp=("total_fantasy_points", "sum"), gx=("week", "nunique"))
    g["xfp_pg"] = g["xfp"] / g["gx"]
    g["foe_pg"] = (g["fp"] - g["xfp"]) / g["gx"]
    return g[["xfp_pg", "foe_pg"]].reset_index()


def snaps() -> pd.DataFrame:
    frames = [pd.read_parquet(CACHE_DIR / f"snaps_{y}.parquet") for y in range(2013, LAST + 1)]
    s = pd.concat(frames, ignore_index=True)
    s = s[s["game_type"] == "REG"]
    ids = pd.read_parquet(EXTRA / "players.parquet")[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    s = s.merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    g = s.groupby(["gsis_id", "season"]).agg(snap_pct=("offense_pct", "mean"), snap_g=("week", "nunique"))
    return g.reset_index().rename(columns={"gsis_id": "player_id"})


def outcomes(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["week"] <= FANTASY_WEEKS]
    g = d.groupby(["player_id", "season"]).agg(y_pts=("fantasy_points_ppr", "sum"), y_g=("week", "size"))
    return g.reset_index()


def pool() -> pd.DataFrame:
    rows = []
    for y in range(FIRST, LAST + 1):
        r = pd.read_parquet(CACHE_DIR / f"rosters_weekly_{y}.parquet")
        first = r.groupby("team")["week"].transform("min")  # a team's first roster week (2017 TB/MIA had a week-1 bye)
        r = r.assign(first=first)
        r = r[r["position"].isin(POS)].dropna(subset=["gsis_id"])
        first = r["first"]
        w1 = r[(r["week"] == first) & r["status"].isin(POOL_STATUS)]
        w1 = w1.sort_values("status").drop_duplicates("gsis_id").assign(late_join=0)  # ACT sorts first
        # players who joined a roster by week 10 (suspensions, holdouts, signings): kept only if they had a
        # preseason draft rank (see draft.model.load), since everyone else wasn't draftable in August
        late = r[~r["gsis_id"].isin(w1["gsis_id"]) & (r["week"] <= 10) & r["status"].isin(POOL_STATUS)]
        late = late.sort_values("week").drop_duplicates("gsis_id").assign(late_join=1)
        r = pd.concat([w1, late])
        rows.append(r[["season", "gsis_id", "team", "position", "status", "birth_date", "height", "weight",
                       "years_exp", "rookie_year", "entry_year", "draft_number", "full_name", "late_join"]])
    p = pd.concat(rows, ignore_index=True).rename(columns={"gsis_id": "player_id", "full_name": "player"})
    p["team"] = p["team"].replace(TEAM_FIX)
    return p


def week1_qbs() -> pd.DataFrame:
    """Each team's week-1 starting QB (schedules), as a stand-in for the QB everyone expected in August."""
    rows = []
    for y in range(2000, LAST + 1):
        path = CACHE_DIR / f"schedule_{y}.parquet"
        s = pd.read_parquet(path) if path.exists() else pd.read_parquet(EXTRA / "schedules_1999_2011.parquet").query("season == @y")
        s = s[s["game_type"] == "REG"]
        first = s[s["week"] == s["week"].min()] if len(s) else s
        for side in ("home", "away"):
            rows.append(pd.DataFrame({"season": first["season"], "team": first[f"{side}_team"].replace(TEAM_FIX),
                                      "qb_id": first[f"{side}_qb_id"]}))
    return pd.concat(rows, ignore_index=True).drop_duplicates(["season", "team"])


def build() -> pd.DataFrame:
    wk = weekly()
    ss = season_stats(wk)
    ss = ss.merge(opportunity(), on=["player_id", "season"], how="left").merge(snaps(), on=["player_id", "season"], how="left")
    p = pool()
    p["age"] = (pd.to_datetime(p["season"].astype(str) + "-09-01") - pd.to_datetime(p["birth_date"], errors="coerce")).dt.days / 365.25
    p["exp"] = p["season"] - pd.to_numeric(p["rookie_year"], errors="coerce").fillna(pd.to_numeric(p["entry_year"], errors="coerce")).fillna(p["season"])
    p["rookie"] = (p["exp"] <= 0).astype(int)
    p["height"] = pd.to_numeric(p["height"], errors="coerce")
    p["bmi"] = 703 * pd.to_numeric(p["weight"], errors="coerce") / p["height"] ** 2

    # NFL draft slot (undrafted = 260), from draft picks then the roster's draft_number
    dp = pd.read_parquet(EXTRA / "draft_picks.parquet")[["gsis_id", "pick", "round"]].dropna(subset=["gsis_id"])
    dp = dp.drop_duplicates("gsis_id").rename(columns={"gsis_id": "player_id", "pick": "nfl_pick", "round": "nfl_round"})
    p = p.merge(dp, on="player_id", how="left")
    p["nfl_pick"] = pd.to_numeric(p["nfl_pick"], errors="coerce").fillna(pd.to_numeric(p["draft_number"], errors="coerce")).fillna(260)
    p["nfl_round"] = pd.to_numeric(p["nfl_round"], errors="coerce")
    p["nfl_round"] = p["nfl_round"].fillna(np.ceil(p["nfl_pick"] / 32).clip(upper=8))

    # Previous seasons: S-1 in full, S-2/S-3 headline numbers, career totals
    keep1 = ["g", "pts", "ppg", "ppg_late", "g_late", "att_pg", "car_pg", "tgt_pg", "rec_pg", "pass_yd_pg", "rush_yd_pg",
             "rec_yd_pg", "air_pg", "tds_pg", "car_share", "tgt_share", "air_share", "wopr", "ypc", "ypt", "catch_rate",
             "ypa", "epa_play", "td_rate", "xfp_pg", "foe_pg", "snap_pct", "team_last"]
    for k, cols in ((1, keep1), (2, ["g", "ppg", "xfp_pg", "tgt_share", "car_share", "snap_pct"]), (3, ["g", "ppg"])):
        prev = ss[["player_id", "season", *cols]].copy()
        prev["season"] += k
        p = p.merge(prev.rename(columns={c: f"p{k}_{c}" for c in cols}), on=["player_id", "season"], how="left")
    car = ss[["player_id", "season", "g", "pts"]].sort_values("season")
    car["c_g"] = car.groupby("player_id")["g"].cumsum()
    car["c_pts"] = car.groupby("player_id")["pts"].cumsum()
    car["c_seasons"] = car.groupby("player_id").cumcount() + 1
    car["c_best_ppg"] = (car["pts"] / car["g"].clip(lower=1)).where(car["g"] >= 6).groupby(car["player_id"]).cummax()
    car["season"] += 1
    p = pd.merge_asof(p.sort_values("season"), car[["player_id", "season", "c_g", "c_pts", "c_seasons", "c_best_ppg"]]
                      .sort_values("season"), on="season", by="player_id", direction="backward")
    p["c_ppg"] = p["c_pts"] / p["c_g"]
    p["g_last3"] = p[["p1_g", "p2_g", "p3_g"]].fillna(0).sum(axis=1)
    p["new_team"] = ((p["p1_team_last"].notna()) & (p["p1_team_last"] != p["team"])).astype(int)
    p = p.drop(columns=["p1_team_last"])

    p = p.merge(team_context(wk, ss, p), on=["player_id", "season"], how="left")
    p = p.merge(outcomes(wk), on=["player_id", "season"], how="left").fillna({"y_pts": 0, "y_g": 0})
    p["y_ppg"] = p["y_pts"] / p["y_g"].clip(lower=1)
    return p.drop(columns=["birth_date", "weight", "rookie_year", "entry_year", "draft_number"]).reset_index(drop=True)


def team_context(wk: pd.DataFrame, ss: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Per player-season: his team's previous offense, what teammates left behind, who arrived at his position,
    and his QB."""
    tw = team_week(wk)
    team = tw.groupby(["season", "team"]).agg(t_att=("tm_att", "mean"), t_car=("tm_car", "mean"),
                                              t_tgt=("tm_tgt", "sum"), t_carries=("tm_car", "sum"),
                                              t_pts=("tm_pts", "mean")).reset_index()
    team["season"] += 1
    p = p[["player_id", "season", "team", "position", "nfl_pick", "rookie"]].merge(
        team.rename(columns={"t_att": "tm_p1_att_pg", "t_car": "tm_p1_car_pg", "t_pts": "tm_p1_fpts_pg"}),
        on=["season", "team"], how="left")

    # S-1 usage of every player with the team he finished with (team_last), joined to S's week-1 rosters
    prev = ss[["player_id", "season", "team_last", "tgt", "car", "pts", "position", "ppg", "g"]].copy()
    prev["season"] += 1
    on_roster = p[["player_id", "season", "team"]]
    m = prev.merge(on_roster, on=["player_id", "season"], how="left")
    left = m[m["team"] != m["team_last"]].groupby(["season", "team_last"])[["tgt", "car"]].sum()
    left = left.rename(columns={"tgt": "vac_tgt", "car": "vac_car"}).reset_index().rename(columns={"team_last": "team"})
    p = p.merge(left, on=["season", "team"], how="left")
    p["vac_tgt_share"] = p["vac_tgt"].fillna(0) / p["t_tgt"]
    p["vac_car_share"] = p["vac_car"].fillna(0) / p["t_carries"]

    # Competition at his position on this year's roster: teammates' S-1 points per game and how many top-100 rookies
    mate = p[["player_id", "season", "team", "position", "nfl_pick", "rookie"]].merge(
        prev[["player_id", "season", "ppg", "g"]], on=["player_id", "season"], how="left")
    mate["ppg_q"] = mate["ppg"].where(mate["g"] >= 4, 0).fillna(0)
    grp = mate.groupby(["season", "team", "position"])
    mate["pos_ppg_sum"] = grp["ppg_q"].transform("sum")
    mate["pos_ppg_max"] = grp["ppg_q"].transform("max")
    mate["pos_top_rookies"] = grp["nfl_pick"].transform(lambda s: 0) + (mate["rookie"] * (mate["nfl_pick"] <= 100)).groupby(
        [mate["season"], mate["team"], mate["position"]]).transform("sum")
    mate["mates_ppg_sum"] = mate["pos_ppg_sum"] - mate["ppg_q"]
    # best teammate at the position other than him
    mate["rank_in_room"] = grp["ppg_q"].rank(ascending=False, method="first")
    second = mate[mate["rank_in_room"] == 2].set_index(["season", "team", "position"])["ppg_q"]
    key = pd.MultiIndex.from_frame(mate[["season", "team", "position"]])
    mate["mates_ppg_max"] = np.where(mate["rank_in_room"] == 1, second.reindex(key).fillna(0).to_numpy(), mate["pos_ppg_max"])
    mate["mates_top_rookies"] = mate["pos_top_rookies"] - (mate["rookie"] * (mate["nfl_pick"] <= 100))
    p = p.merge(mate[["player_id", "season", "mates_ppg_sum", "mates_ppg_max", "mates_top_rookies", "rank_in_room"]],
                on=["player_id", "season"], how="left")

    # QB: week-1 starter's previous season, and whether he's new
    qbs = week1_qbs()
    qprev = ss[ss["position"] == "QB"][["player_id", "season", "ppg", "epa_play", "g", "team_last"]].copy()
    qprev["season"] += 1
    q = qbs.merge(qprev.rename(columns={"player_id": "qb_id"}), on=["season", "qb_id"], how="left")
    q = q.rename(columns={"ppg": "qb_p1_ppg", "epa_play": "qb_p1_epa", "g": "qb_p1_g"})
    q["qb_new"] = (q["team_last"] != q["team"]).astype(int)
    q["qb_exp"] = q["qb_p1_g"].notna().astype(int)
    p = p.merge(q[["season", "team", "qb_id", "qb_p1_ppg", "qb_p1_epa", "qb_new", "qb_exp"]], on=["season", "team"], how="left")
    p["is_qb1"] = (p["player_id"] == p["qb_id"]).astype(int)
    keep = ["player_id", "season", "tm_p1_att_pg", "tm_p1_car_pg", "tm_p1_fpts_pg", "vac_tgt_share", "vac_car_share",
            "mates_ppg_sum", "mates_ppg_max", "mates_top_rookies", "rank_in_room", "qb_p1_ppg", "qb_p1_epa", "qb_new",
            "qb_exp", "is_qb1"]
    return p[keep]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df = build()
    df.to_parquet(OUT / "players.parquet")
    print(df.shape)
    print(df.groupby("season").agg(n=("player_id", "size"), pts=("y_pts", "sum")).T)
    print(df.isna().mean().sort_values().tail(15))
