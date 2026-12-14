"""Step 4 features: QB fingerprint, per-player game-script profiles, and team context. All as-of: every value for a
game comes from earlier games only (rolling windows read with merge_asof, exact matches excluded, or model._asof).

QB fingerprint (team-game level: this game's starting QB, from the schedule)
  Traits over the QB's last 16 games, shrunk toward the league (previous season's league rate) as if he had
  K_DB league-average dropbacks more, so a backup with few throws reads as roughly average:
  qb_adot (air yards per attempt), qb_deep (share of attempts 20+ air yards), qb_cpoe, qb_epa (per dropback),
  qb_ypa, qb_td_rate, qb_int_rate, qb_sack_rate, qb_scramble_rate, qb_wr/te/rb_share (where his targets go),
  qb_rush_g and qb_rz_rush_g (designed runs per game, overall and inside the 10), qb_exp (log career dropbacks),
  qb_change (starter differs from the team's previous game).
  Receiver fit: qbfit_pos_share (this QB's target share to the player's position), qbfit_adot_diff (player's
  average target depth minus the QB's), wq_games (games with this QB), wq_share_diff and wq_pts_diff (target share
  and points with this QB, shrunk, minus the player's usual).

Game script (player level, last 16 games)
  sc_share_lead / sc_share_trail / sc_share_close: player's share of the team's targets + carries when the team
  leads by 8+, trails by 8+, or is within 7 (shrunk toward his overall share); sc_tilt = lead - trail;
  sc_tilt_x_spread = tilt x this game's spread (favored > 0); sc_garbage_frac: share of his fantasy points in the
  4th quarter with the margin 17+; sc_2h_frac: share of his opportunities in the second half.

Team context
  Team per game, season to date shrunk toward last season (model._asof): tm_dropbacks, tm_rush_att, tm_pass_yds,
  tm_rush_yds, tm_tds, tm_rz_trips, tm_plays, tm_tgt_top (top player's target share), tm_tgt_hhi (how concentrated
  targets are), tm_car_hhi. Player: tm_top_mate_share3 (biggest teammate target share, last 3 games).
"""
import numpy as np
import pandas as pd

from fantasy import model
from fantasy.data import CACHE_DIR

SEASONS = list(range(2012, 2024))  # tuning seasons only; 2024-2026 not needed
K_DB = 150      # shrinkage for dropback-based rates (dropbacks)
K_G = 4         # shrinkage for per-game rates (games)
K_SC = 40       # shrinkage for game-script shares (team opportunities)
WIN = 16
PBP_COLS = ["game_id", "season", "week", "season_type", "posteam", "qtr", "game_seconds_remaining",
            "score_differential", "qb_dropback", "pass_attempt", "rush_attempt", "sack", "qb_scramble", "interception",
            "air_yards", "cpoe", "epa", "passer_player_id", "rusher_player_id", "receiver_player_id", "yardline_100",
            "pass_touchdown", "rush_touchdown", "yards_gained", "passing_yards", "complete_pass", "fixed_drive",
            "play_type", "two_point_attempt"]

QB = ["qb_adot", "qb_deep", "qb_cpoe", "qb_epa", "qb_ypa", "qb_td_rate", "qb_int_rate", "qb_sack_rate",
      "qb_scramble_rate", "qb_wr_share", "qb_te_share", "qb_rb_share", "qb_rush_g", "qb_rz_rush_g", "qb_exp",
      "qb_change", "qbfit_pos_share", "qbfit_adot_diff", "wq_games", "wq_share_diff", "wq_pts_diff"]
SCRIPT = ["sc_share_lead", "sc_share_trail", "sc_share_close", "sc_tilt", "sc_tilt_x_spread", "sc_garbage_frac",
          "sc_2h_frac"]
TEAM = ["tm_dropbacks", "tm_rush_att", "tm_pass_yds", "tm_rush_yds", "tm_tds", "tm_rz_trips", "tm_plays", "tm_tgt_top",
        "tm_tgt_hhi", "tm_car_hhi", "tm_top_mate_share3"]


def load_pbp() -> pd.DataFrame:
    p = pd.concat([pd.read_parquet(CACHE_DIR / f"pbp_full_{s}.parquet", columns=PBP_COLS) for s in SEASONS],
                  ignore_index=True)
    p = p[(p["season_type"] == "REG") & p["posteam"].notna() & (p["two_point_attempt"] != 1)]
    return p[p["play_type"].isin(["pass", "run"])].copy()


def starters() -> pd.DataFrame:
    """Team-game starting QB (schedule's home/away_qb_id), with the team's previous starter."""
    s = pd.concat([pd.read_parquet(CACHE_DIR / f"schedule_{y}.parquet") for y in SEASONS])
    s = s[s["game_type"] == "REG"]
    home = s[["game_id", "season", "week", "home_team", "home_qb_id"]].set_axis(["game_id", "season", "week", "team", "qb_id"], axis=1)
    away = s[["game_id", "season", "week", "away_team", "away_qb_id"]].set_axis(["game_id", "season", "week", "team", "qb_id"], axis=1)
    tg = pd.concat([home, away])
    tg["team"] = tg["team"].replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})  # the feature table's (current) names
    tg = tg.sort_values(["team", "season", "week"]).reset_index(drop=True)
    prev = tg.groupby("team")["qb_id"].shift(1)
    tg["qb_change"] = ((tg["qb_id"] != prev) & prev.notna()).astype(float)
    return tg


def _asof_roll(src: pd.DataFrame, key: str, sums: list[str], targets: pd.DataFrame, tkey: str, win: int = WIN) -> pd.DataFrame:
    """Rolling sums of `sums` over each key's last `win` games, read strictly before each target row's week."""
    src = src.copy()
    src["t"] = src["season"].astype(int) * 100 + src["week"].astype(int)
    src = src.sort_values([key, "t"])
    roll = src[[key, "t"]].copy()
    for c in sums:
        roll[c] = src.groupby(key)[c].transform(lambda s: s.rolling(win, min_periods=1).sum())
    tg = targets[[tkey, "season", "week"]].copy()
    tg["t"] = tg["season"].astype(int) * 100 + tg["week"].astype(int)
    tg["_i"] = np.arange(len(tg))
    m = pd.merge_asof(tg.sort_values("t"), roll.rename(columns={key: tkey}).sort_values("t"), on="t", by=tkey,
                      allow_exact_matches=False).sort_values("_i")
    return m[sums].fillna(0).set_axis(targets.index)


# ---------------------------------------------------------------- QB fingerprint

def qb_games(p: pd.DataFrame, pos_of: pd.Series) -> pd.DataFrame:
    db = p[p["qb_dropback"] == 1].copy()
    db["qb"] = db["passer_player_id"].fillna(db["rusher_player_id"])
    att = (db["pass_attempt"] == 1) & (db["sack"] != 1) & (db["qb_scramble"] != 1)
    rpos = db["receiver_player_id"].map(pos_of)
    air_ok = att & db["air_yards"].notna()
    g = pd.DataFrame({
        "qb": db["qb"], "game_id": db["game_id"], "season": db["season"], "week": db["week"],
        "db": 1.0, "att": att.astype(float), "air": db["air_yards"].where(air_ok, 0.0), "air_n": air_ok.astype(float),
        "deep": (air_ok & (db["air_yards"] >= 20)).astype(float), "cpoe_s": db["cpoe"].fillna(0.0),
        "cpoe_n": db["cpoe"].notna().astype(float), "epa_s": db["epa"].fillna(0.0), "sk": (db["sack"] == 1).astype(float),
        "scr": (db["qb_scramble"] == 1).astype(float), "ints": (db["interception"] == 1).astype(float),
        "pyds": db["passing_yards"].fillna(0.0).where(att, 0.0), "ptd": (db["pass_touchdown"] == 1).astype(float),
        "t_all": (att & db["receiver_player_id"].notna()).astype(float),
        "t_wr": (att & (rpos == "WR")).astype(float), "t_te": (att & (rpos == "TE")).astype(float),
        "t_rb": (att & (rpos == "RB")).astype(float)})
    g = g.dropna(subset=["qb"]).groupby(["qb", "game_id", "season", "week"], as_index=False).sum()
    # designed QB runs (not scrambles): rusher is a QB on a non-dropback play
    run = p[(p["rush_attempt"] == 1) & (p["qb_dropback"] != 1)]
    run = run[run["rusher_player_id"].map(pos_of) == "QB"]
    r = run.assign(qr=1.0, qrz=(run["yardline_100"] <= 10).astype(float)).groupby(
        ["rusher_player_id", "game_id"], as_index=False)[["qr", "qrz"]].sum().rename(columns={"rusher_player_id": "qb"})
    g = g.merge(r, on=["qb", "game_id"], how="left").fillna({"qr": 0.0, "qrz": 0.0})
    g["games"] = 1.0
    return g


RATES = {  # name: (numerator, denominator, shrinkage)
    "qb_adot": ("air", "air_n", K_DB), "qb_deep": ("deep", "att", K_DB), "qb_cpoe": ("cpoe_s", "cpoe_n", K_DB),
    "qb_epa": ("epa_s", "db", K_DB), "qb_ypa": ("pyds", "att", K_DB), "qb_td_rate": ("ptd", "att", K_DB),
    "qb_int_rate": ("ints", "att", K_DB), "qb_sack_rate": ("sk", "db", K_DB), "qb_scramble_rate": ("scr", "db", K_DB),
    "qb_wr_share": ("t_wr", "t_all", K_DB), "qb_te_share": ("t_te", "t_all", K_DB), "qb_rb_share": ("t_rb", "t_all", K_DB),
    "qb_rush_g": ("qr", "games", K_G), "qb_rz_rush_g": ("qrz", "games", K_G),
}


def qb_fingerprint(p: pd.DataFrame, pos_of: pd.Series) -> pd.DataFrame:
    """Per team-game: the starting QB's as-of traits."""
    g = qb_games(p, pos_of)
    tg = starters()
    sums = sorted({c for n, d, _ in RATES.values() for c in (n, d)})
    s = _asof_roll(g, "qb", sums, tg.rename(columns={"qb_id": "qb"}), "qb")
    # league rate from the previous season (2012 uses its own, it is only ever trained on)
    league = g.groupby("season")[sums].sum()
    lg = league.shift(1).fillna(league).reindex(tg["season"]).set_axis(tg.index)
    out = tg[["game_id", "team", "qb_id", "qb_change"]].copy()
    for name, (n, d, k) in RATES.items():
        rate = lg[n] / lg[d]
        out[name] = (s[n] + k * rate) / (s[d] + k)
    car = g.sort_values(["season", "week"]).assign(cum=lambda d: d.groupby("qb")["db"].cumsum())
    out["qb_exp"] = np.log1p(_asof_roll(car.assign(last=car["cum"]), "qb", ["last"], tg.rename(columns={"qb_id": "qb"}),
                                        "qb", win=1)["last"])
    return out


def qb_fit(rows: pd.DataFrame, qbf: pd.DataFrame) -> pd.DataFrame:
    m = rows[["player_id", "game_id", "team", "season", "week", "position", "_tgt_share", "y", "p_tgt_share3",
              "p_avg8", "pbp_adot8"]].merge(qbf, on=["game_id", "team"], how="left")
    m.index = rows.index
    pos = m["position"].astype(str)
    out = m[[c for c in QB if c in m]].copy()
    out["qbfit_pos_share"] = np.select([pos == "WR", pos == "TE", pos == "RB"],
                                       [m["qb_wr_share"], m["qb_te_share"], m["qb_rb_share"]], np.nan)
    out["qbfit_adot_diff"] = (m["pbp_adot8"] - m["qb_adot"]).where(pos != "QB")
    # history with this QB: earlier games where the same QB started for the player's team
    h = m[["player_id", "qb_id", "season", "week", "_tgt_share", "y"]].copy()
    h = h.sort_values(["season", "week"])
    grp = h.groupby(["player_id", "qb_id"], sort=False)
    n = grp.cumcount()
    sh = grp["_tgt_share"].transform(lambda s: s.shift(1).expanding().mean())
    pts = grp["y"].transform(lambda s: s.shift(1).expanding().mean())
    h["wq_games"], h["sh"], h["pts"] = n, sh, pts
    h = h.reindex(rows.index)
    k = 3.0
    out["wq_games"] = h["wq_games"].where(m["qb_id"].notna())
    out["wq_share_diff"] = (h["wq_games"] * (h["sh"] - m["p_tgt_share3"]) / (h["wq_games"] + k)).where(pos != "QB")
    out["wq_pts_diff"] = h["wq_games"] * (h["pts"] - m["p_avg8"]) / (h["wq_games"] + k)
    return out


# ---------------------------------------------------------------- game script

def script_profiles(p: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    d = p["score_differential"]
    p["state"] = np.select([d >= 8, d <= -8], ["lead", "trail"], "close")
    p["garbage"] = (p["qtr"] >= 4) & (d.abs() >= 17)
    p["h2"] = p["qtr"] >= 3
    tgt = p[(p["pass_attempt"] == 1) & p["receiver_player_id"].notna()]
    car = p[(p["rush_attempt"] == 1) & p["rusher_player_id"].notna()]
    rec_fp = 0.1 * tgt["yards_gained"].fillna(0).where(tgt["complete_pass"] == 1, 0) + tgt["complete_pass"].fillna(0) \
        + 6 * tgt["pass_touchdown"].fillna(0)
    rush_fp = 0.1 * car["yards_gained"].fillna(0) + 6 * car["rush_touchdown"].fillna(0)
    opp = pd.concat([
        tgt[["game_id", "season", "week", "posteam", "state", "garbage", "h2"]].assign(player_id=tgt["receiver_player_id"], fp=rec_fp),
        car[["game_id", "season", "week", "posteam", "state", "garbage", "h2"]].assign(player_id=car["rusher_player_id"], fp=rush_fp)])
    for st in ("lead", "trail", "close"):
        opp[f"o_{st}"] = (opp["state"] == st).astype(float)
    opp["o_all"], opp["o_h2"] = 1.0, opp["h2"].astype(float)
    opp["fp_g"] = opp["fp"].where(opp["garbage"], 0.0)
    oc = ["o_lead", "o_trail", "o_close", "o_all", "o_h2", "fp", "fp_g"]
    pg = opp.groupby(["player_id", "game_id", "season", "week", "posteam"], as_index=False)[oc].sum()
    team = opp.groupby(["game_id", "posteam"])[["o_lead", "o_trail", "o_close", "o_all"]].sum().add_prefix("T")
    pg = pg.join(team, on=["game_id", "posteam"])
    sums = oc + ["To_lead", "To_trail", "To_close", "To_all"]
    s = _asof_roll(pg, "player_id", sums, rows, "player_id")
    out = pd.DataFrame(index=rows.index)
    overall = s["o_all"] / s["To_all"].replace(0, np.nan)
    for st in ("lead", "trail", "close"):
        out[f"sc_share_{st}"] = (s[f"o_{st}"] + K_SC * overall) / (s[f"To_{st}"] + K_SC)
    out["sc_tilt"] = out["sc_share_lead"] - out["sc_share_trail"]
    out["sc_tilt_x_spread"] = out["sc_tilt"] * rows["team_spread"]
    out["sc_garbage_frac"] = s["fp_g"] / s["fp"].where(s["fp"] > 5)
    out["sc_2h_frac"] = s["o_h2"] / s["o_all"].where(s["o_all"] >= 10)
    return out


# ---------------------------------------------------------------- team context

def team_context(p: pd.DataFrame, feat: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    rz = p[p["yardline_100"] <= 20].groupby(["game_id", "posteam"])["fixed_drive"].nunique().rename("tm_rz_trips")
    g = p.assign(
        tm_dropbacks=(p["qb_dropback"] == 1).astype(float),
        tm_rush_att=((p["rush_attempt"] == 1) & (p["qb_dropback"] != 1)).astype(float),
        tm_pass_yds=p["passing_yards"].fillna(0.0), tm_rush_yds=p["yards_gained"].where(p["play_type"] == "run", 0.0).fillna(0.0),
        tm_tds=(p["pass_touchdown"].fillna(0) + p["rush_touchdown"].fillna(0)).astype(float), tm_plays=1.0,
    ).groupby(["game_id", "season", "week", "posteam"], as_index=False)[
        ["tm_dropbacks", "tm_rush_att", "tm_pass_yds", "tm_rush_yds", "tm_tds", "tm_plays"]].sum()
    g = g.join(rz, on=["game_id", "posteam"]).fillna({"tm_rz_trips": 0.0}).rename(columns={"posteam": "team"})
    sk = feat[feat["position"].astype(str).isin(["QB", "RB", "WR", "TE"])]
    sk = sk[sk["season"].isin(SEASONS)]
    conc = sk.groupby(["game_id", "team"]).agg(
        tm_tgt_top=("_tgt_share", "max"), tm_tgt_hhi=("_tgt_share", lambda s: float((s.fillna(0) ** 2).sum())),
        tm_car_hhi=("_car_share", lambda s: float((s.fillna(0) ** 2).sum())))
    g = g.join(conc, on=["game_id", "team"])
    cols = ["tm_dropbacks", "tm_rush_att", "tm_pass_yds", "tm_rush_yds", "tm_tds", "tm_rz_trips", "tm_plays",
            "tm_tgt_top", "tm_tgt_hhi", "tm_car_hhi"]
    a = model._asof(g, "team", cols)
    m = rows[["game_id", "team"]].merge(a[["game_id", "team", *cols]], on=["game_id", "team"], how="left")
    out = m[cols].set_axis(rows.index)
    # biggest teammate's target share in each game (second-biggest if it's the player), last 3 games
    sk = sk[["player_id", "game_id", "team", "season", "week", "_tgt_share"]].copy()
    sh = sk["_tgt_share"].fillna(0)
    top = sh.groupby([sk["game_id"], sk["team"]]).transform("max")
    second = sh.groupby([sk["game_id"], sk["team"]]).transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else 0.0)
    sk["mate"] = np.where(sh >= top, second, top)
    sk = sk.sort_values(["player_id", "season", "week"])
    sk["tm_top_mate_share3"] = sk.groupby("player_id")["mate"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out["tm_top_mate_share3"] = rows[["player_id", "game_id"]].merge(
        sk[["player_id", "game_id", "tm_top_mate_share3"]], on=["player_id", "game_id"], how="left")["tm_top_mate_share3"].to_numpy()
    return out


# ---------------------------------------------------------------- build

def build(feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All step-4 features for the rows of `feat` in SEASONS (NaN elsewhere), indexed like feat; plus the
    team-game QB table (for the starter check). `feat` needs the play-by-play columns (pbp_adot8)."""
    rows = feat[feat["season"].isin(SEASONS)]
    pos_of = feat.assign(position=feat["position"].astype(str)).groupby("player_id")["position"].agg(
        lambda s: s.mode().iloc[0])
    p = load_pbp()
    qbf = qb_fingerprint(p, pos_of)
    out = pd.concat([qb_fit(rows, qbf), script_profiles(p, rows), team_context(p, feat, rows)], axis=1)
    return out.reindex(feat.index), qbf
