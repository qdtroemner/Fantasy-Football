"""Which pre-game datapoints go with fantasy points, and which carry information the model doesn't already have.

Every candidate is something knowable before kickoff: either a fixed fact (age, draft pick, combine) or a
rolling average over the player's *earlier* games (merge_asof on season/week with exact matches excluded),
so no number from the game being predicted leaks in. Rows: played, has a baseline (model.trainable), PPR,
2012-2023 (tuning seasons only; nothing here looks at 2024-2026).

For each candidate and position, correlation with four targets (Spearman for y, Pearson for the residuals; see corr):
  y        fantasy points (PPR): what goes with scoring at all
  y-base   points minus the baseline (season + last-3 blend): what the baseline misses
  y-ESPN   points minus ESPN's projection (2018-2023): what ESPN misses
  y-E3     points minus E3's walk-forward prediction (2019-2023): what the shipped model still misses

The raw correlation is mostly volume (good players score). The residual columns are the useful ones for
deciding whether a source is worth adding: a candidate that correlates with y-E3 is information E3 isn't using.

Run from the project root:  .venv/bin/python -m experiments.correlations
Writes data/experiments/correlations.parquet and experiments/correlations.log (via stdout redirect).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fantasy import model
from fantasy.data import CACHE_DIR
from . import benchmark, harness as H, pbp_features

X = CACHE_DIR / "extra"
LAST = 2023
SKILL = ["QB", "RB", "WR", "TE"]
POS = SKILL + ["K", "DST"]


# ---------------------------------------------------------------- helpers

def _reg_games(first: int = 1999) -> pd.DataFrame:
    frames = []
    for s in range(first, LAST + 1):
        p = CACHE_DIR / f"schedule_{s}.parquet"
        frames.append(pd.read_parquet(p) if p.exists() else pd.read_parquet(X / "schedules_1999_2011.parquet")
                      .query("season == @s"))
    sch = pd.concat(frames, ignore_index=True)
    return sch[sch["game_type"] == "REG"][["game_id", "season", "week", "gameday"]]


def lagged(src: pd.DataFrame, rows: pd.DataFrame, cols: list[str], windows=(8,), prefix: str = "",
           key: str = "player_id") -> pd.DataFrame:
    """For each row, the mean of each col over the player's last `w` source games strictly before that week."""
    src = src.dropna(subset=[key]).copy()
    src["t"] = src["season"].astype(int) * 100 + src["week"].astype(int)
    src = src.sort_values([key, "t"]).drop_duplicates([key, "t"])
    out = rows[[key, "season", "week"]].copy()
    out["t"] = out["season"].astype(int) * 100 + out["week"].astype(int)
    out["_i"] = np.arange(len(out))
    roll = src[[key, "t"]].copy()
    names = []
    for w in windows:
        for c in cols:
            n = f"{prefix}{c}" + (f"_{w}" if len(windows) > 1 else "")
            roll[n] = src.groupby(key)[c].transform(lambda s: s.rolling(w, min_periods=1).mean())
            names.append(n)
    m = pd.merge_asof(out.sort_values("t"), roll.sort_values("t"), on="t", by=key, allow_exact_matches=False)
    return m.sort_values("_i")[names].set_axis(rows.index)


def corr(x: pd.Series, y: pd.Series, rank: bool) -> tuple[float, int]:
    """Spearman (rank) for points; Pearson for residuals, with x clipped to its 1st-99th percentiles.

    Residuals are skewed (many players score a little under, a few score far over), and how skewed depends on
    the projection, so a rank correlation with a residual picks up the skew rather than bias: E3's *mean*
    residual is ~0 at every projection level while its median runs about -1. Pearson matches the mean, which
    is what a squared-error model can correct."""
    ok = x.notna() & y.notna()
    n = int(ok.sum())
    if n < 200 or x[ok].nunique() < 3:
        return np.nan, n
    if rank:
        return float(spearmanr(x[ok], y[ok]).statistic), n
    xv = x[ok].clip(*x[ok].quantile([0.01, 0.99]))
    if xv.std() == 0:
        return np.nan, n
    return float(np.corrcoef(xv, y[ok])[0, 1]), n


# ---------------------------------------------------------------- candidate sources

def from_stats(rows):
    cols = ["passing_air_yards", "passing_yards_after_catch", "passing_first_downs", "passing_epa", "passing_cpoe",
            "pacr", "sacks_suffered", "rushing_first_downs", "rushing_epa", "rushing_10", "receiving_air_yards",
            "receiving_yards_after_catch", "receiving_first_downs", "receiving_epa", "racr", "target_share",
            "air_yards_share", "wopr", "receiving_20", "carries", "targets", "receptions", "rushing_yards",
            "receiving_yards", "attempts", "passing_yards", "tds"]
    st = pd.concat([pd.read_parquet(CACHE_DIR / f"stats_{s}.parquet") for s in range(2012, LAST + 1)])
    st = st[st["season_type"] == "REG"]
    st["tds"] = st[["passing_tds", "rushing_tds", "receiving_tds"]].fillna(0).sum(axis=1)
    return lagged(st, rows, cols, windows=(3, 8), prefix="st_")


def from_opportunity(rows):
    """ffverse expected fantasy points: what a player's opportunities (targets by depth, carries by field
    position, ...) are usually worth, and how far actual points ran above that."""
    o = pd.read_parquet(X / "ff_opportunity.parquet")
    o = o[o["game_id"].isin(_reg_games(2006)["game_id"])]
    o["rz_exp_td"] = o["total_touchdown_exp"]
    cols = ["total_fantasy_points_exp", "total_fantasy_points_diff", "rec_fantasy_points_exp", "rush_fantasy_points_exp",
            "pass_fantasy_points_exp", "total_touchdown_exp", "total_touchdown_diff", "total_yards_gained_exp",
            "total_first_down_exp", "rec_yards_gained_diff", "rush_yards_gained_diff"]
    out = lagged(o, rows, cols, windows=(3, 8), prefix="xfp_")
    out["xfp_base_minus_exp8"] = rows["base"] - out["xfp_total_fantasy_points_exp_8"]
    return out


def from_ngs(rows):
    frames = []
    spec = {"receiving": ["avg_cushion", "avg_separation", "avg_intended_air_yards", "percent_share_of_intended_air_yards",
                          "avg_yac_above_expectation", "catch_percentage"],
            "rushing": ["efficiency", "percent_attempts_gte_eight_defenders", "avg_time_to_los",
                        "rush_yards_over_expected_per_att", "rush_pct_over_expected"],
            "passing": ["avg_time_to_throw", "aggressiveness", "completion_percentage_above_expectation",
                        "avg_air_yards_differential", "avg_intended_air_yards", "avg_air_yards_to_sticks"]}
    for kind, cols in spec.items():
        n = pd.read_parquet(X / f"ngs_{kind}.parquet")
        n = n[(n["season_type"] == "REG") & (n["week"] > 0)].rename(columns={"player_gsis_id": "player_id"})
        frames.append(lagged(n, rows, cols, prefix=f"ngs_{kind[:4]}_"))
    return pd.concat(frames, axis=1)


def _pfr_to_gsis(df):
    ids = pd.read_parquet(X / "ff_playerids_full.parquet")[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    return df.assign(player_id=df["pfr_player_id"].map(ids.set_index("pfr_id")["gsis_id"]))


def from_pfr(rows):
    spec = {"rec": ["receiving_broken_tackles", "receiving_drop_pct", "receiving_rat"],
            "rush": ["rushing_yards_before_contact_avg", "rushing_yards_after_contact_avg", "rushing_broken_tackles"],
            "pass": ["passing_bad_throw_pct", "times_pressured_pct", "times_blitzed", "passing_drop_pct"]}
    frames = []
    for kind, cols in spec.items():
        p = _pfr_to_gsis(pd.read_parquet(X / f"pfr_{kind}.parquet"))
        p = p[p["game_type"] == "REG"]
        frames.append(lagged(p, rows, cols, prefix=f"pfr_{kind}_"))
    return pd.concat(frames, axis=1)


def from_participation(rows):
    """Share of the team's dropbacks the player was on the field for: a stand-in for routes run (2016-2023)."""
    part = pd.read_parquet(X / "participation.parquet", columns=["nflverse_game_id", "play_id", "possession_team",
                                                                 "offense_players"])
    frames = []
    for s in range(2016, LAST + 1):
        p = pd.read_parquet(CACHE_DIR / f"pbp_full_{s}.parquet", columns=["game_id", "play_id", "season", "week",
                                                                       "season_type", "posteam", "qb_dropback", "play_type"])
        frames.append(p[(p["season_type"] == "REG") & (p["qb_dropback"] == 1) & p["play_type"].isin(["pass", "run"])])
    db = pd.concat(frames).merge(part, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "play_id"])
    team_db = db.groupby(["game_id", "posteam"]).size().rename("team_db")
    ex = db[["game_id", "season", "week", "posteam", "offense_players"]].assign(
        player_id=db["offense_players"].str.split(";")).explode("player_id")
    ex = ex[ex["player_id"].fillna("").str.len() > 0]
    pg = ex.groupby(["player_id", "game_id", "season", "week", "posteam"]).size().rename("db_on").reset_index()
    pg = pg.join(team_db, on=["game_id", "posteam"])
    pg["route_share"] = pg["db_on"] / pg["team_db"]
    return lagged(pg, rows, ["route_share"], windows=(3, 8), prefix="part_")


def from_players(rows):
    pl = pd.read_parquet(X / "players.parquet").drop_duplicates("gsis_id").set_index("gsis_id")
    cb = pd.read_parquet(X / "combine.parquet").dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")
    pid = rows["player_id"]
    gameday = pd.to_datetime(rows["gameday"])
    out = pd.DataFrame(index=rows.index)
    out["age"] = (gameday - pd.to_datetime(pid.map(pl["birth_date"]))).dt.days / 365.25
    out["years_exp"] = rows["season"] - pid.map(pl["rookie_season"])
    out["draft_pick"] = pid.map(pl["draft_pick"])
    out["undrafted"] = out["draft_pick"].isna().astype(float).where(pid.isin(pl.index))
    out["height"] = pid.map(pl["height"])
    out["weight"] = pid.map(pl["weight"])
    pfr = pid.map(pl["pfr_id"])
    for c in ["forty", "vertical", "broad_jump", "cone", "shuttle", "bench"]:
        out[f"combine_{c}"] = pfr.map(cb[c])
    return out


def from_depth_charts(rows):
    """Week's published depth chart rank at the player's position (2012-2023). The weekly chart's timing isn't
    documented; `dc_before_game` checks how often its timestamp is before kickoff."""
    dc = pd.read_parquet(X / "depth_charts.parquet", columns=["season", "week", "game_type", "club_code", "gsis_id",
                                                              "depth_team", "position", "formation", "dt"])
    dc = dc[(dc["season"].between(2012, LAST)) & (dc["game_type"] == "REG") & (dc["formation"] == "Offense")]
    dc["depth_team"] = pd.to_numeric(dc["depth_team"], errors="coerce")
    d = dc.groupby(["gsis_id", "season", "week"]).agg(dc_rank=("depth_team", "min"), dt=("dt", "max")).reset_index()
    m = rows[["player_id", "season", "week", "gameday"]].merge(
        d.rename(columns={"gsis_id": "player_id"}), on=["player_id", "season", "week"], how="left")
    m.index = rows.index
    dt = pd.to_datetime(m["dt"], errors="coerce", utc=True).dt.tz_localize(None)
    before = (dt < pd.to_datetime(m["gameday"])).where(dt.notna())
    print(f"depth charts: {m['dc_rank'].notna().mean():.0%} of rows matched; timestamp before game day on "
          f"{before.mean():.0%} of matched rows with a timestamp ({dt.notna().mean():.0%} have one)", flush=True)
    return m[["dc_rank"]]


def from_fantasypros(rows):
    """FantasyPros weekly expert consensus rank (2020-2023), scraped on Fridays: only matched to games in the 4 days
    after the scrape (so Thursday games, already played, are left out)."""
    r = pd.read_parquet(X / "ff_rankings_all.parquet")
    r = r[r["page_type"].isin([f"weekly-{p}" for p in ("qb", "rb", "wr", "te", "k", "dst")])].copy()
    ids = pd.read_parquet(X / "ff_playerids_full.parquet")[["fantasypros_id", "gsis_id"]].dropna()
    ids["fantasypros_id"] = ids["fantasypros_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    r["player_id"] = r["id"].astype(str).map(ids.drop_duplicates("fantasypros_id").set_index("fantasypros_id")["gsis_id"])
    r["scrape"] = pd.to_datetime(r["scrape_date"])
    m = rows[["player_id", "gameday"]].assign(gd=pd.to_datetime(rows["gameday"]), _i=np.arange(len(rows)))
    m = pd.merge_asof(m.sort_values("gd"), r.dropna(subset=["player_id"]).sort_values("scrape")[
        ["player_id", "scrape", "ecr", "sd", "best", "worst"]], left_on="gd", right_on="scrape", by="player_id",
        allow_exact_matches=False, tolerance=pd.Timedelta(days=4)).sort_values("_i")
    out = pd.DataFrame({"fp_ecr": m["ecr"].to_numpy(), "fp_sd": m["sd"].to_numpy(),
                        "fp_range": (m["worst"] - m["best"]).to_numpy()}, index=rows.index)
    return out


SOURCES = {"Box score (rolling, nflverse)": from_stats, "Expected points (ff_opportunity)": from_opportunity,
           "Next Gen Stats": from_ngs, "PFR advanced": from_pfr, "Participation (routes proxy)": from_participation,
           "Player bio / draft / combine": from_players, "Depth charts": from_depth_charts,
           "FantasyPros weekly ECR": from_fantasypros}


# ---------------------------------------------------------------- main

def main():
    feat = H.load_feat()
    pbp = pd.read_parquet(benchmark.OUT / "feat_E_pbp.parquet", columns=pbp_features.FEATURES)
    feat = feat.join(pbp)
    rows = model.trainable(feat)
    rows = rows[rows["season"] <= LAST].copy()
    rows["position"] = rows["position"].astype(str)
    e3 = pd.read_parquet(benchmark.OUT / "step3_final_preds.parquet")["E3"]

    targets = pd.DataFrame({"y": rows["y"], "y-base": rows["y"] - rows["base"],
                            "y-ESPN": rows["y"] - rows["espn_proj"],
                            "y-E3": rows["y"] - e3.reindex(rows.index)}, index=rows.index)

    groups = {"In model": [c for c in model.FEATURE_COLS if c != "position"],
              "Tried, not kept": [c for cols in model.EXPERIMENTS.values() for c in cols] + pbp_features.FEATURES
              + ["espn_att", "espn_car", "espn_tgt", "espn_rec", "espn_td"]}
    cand = {g: rows[cols] for g, cols in groups.items()}
    for name, fn in SOURCES.items():
        cand[name] = fn(rows).apply(pd.to_numeric, errors="coerce")
        print(f"{name}: {cand[name].shape[1]} candidates", flush=True)

    res = []
    for g, df in cand.items():
        for c in df.columns:
            for pos in POS:
                m = rows["position"] == pos
                x = df.loc[m, c]
                if x.notna().sum() < 200:
                    continue
                r = {"source": g, "feature": c, "position": pos, "coverage": float(x.notna().mean())}
                for t in targets:
                    r[t], r[f"n {t}"] = corr(x, targets.loc[m, t], rank=(t == "y"))
                res.append(r)
    res = pd.DataFrame(res)
    res["z E3"] = res["y-E3"] * np.sqrt(res["n y-E3"])  # rough: ignores clustering by player and week
    pd.concat(cand.values(), axis=1).loc[:, lambda d: ~d.columns.duplicated()].to_parquet(
        benchmark.OUT / "correlation_candidates.parquet")
    res.to_parquet(benchmark.OUT / "correlations.parquet")

    pd.set_option("display.width", 250, "display.max_rows", 500)
    for pos in POS:
        p = res[res["position"] == pos].copy()
        p["|y-E3|"] = p["z E3"].abs()
        print(f"\n===== {pos}: strongest with points (y) =====")
        print(p.reindex(p["y"].abs().sort_values(ascending=False).index).head(20)[
            ["source", "feature", "coverage", "y", "y-base", "y-ESPN", "y-E3", "n y-E3"]].round(3).to_string(index=False))
        print(f"\n----- {pos}: strongest with what E3 misses (y-E3, 2019-2023) -----")
        print(p.sort_values("|y-E3|", ascending=False).head(15)[
            ["source", "feature", "coverage", "y", "y-base", "y-ESPN", "y-E3", "n y-E3", "z E3"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
