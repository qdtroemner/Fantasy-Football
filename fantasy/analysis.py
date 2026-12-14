"""Opponent rankings, weekly positional finishes, situational splits and rank-volatility metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

TIERS = [("Tough (1-10)", 1, 10), ("Average (11-22)", 11, 22), ("Soft (23-32)", 23, 32)]
TIER_ORDER = [t[0] for t in TIERS] + ["Unknown"]

# Finishing worse than this weekly rank counts as a "bust" week
BUST_RANK = {"QB": 24, "RB": 36, "WR": 36, "TE": 24, "K": 12, "DST": 12}

SPLITS = {
    "Opponent tier": "opp_tier",
    "Home / Away": "venue",
    "Favored / Underdog": "favorite",
    "Team result": "result",
    "Division game": "division",
    "Indoors / Outdoors": "roof_type",
    "Implied team total": "implied_bucket",
    "Team QB": "team_qb",
    "Offensive coordinator": "oc",
    "Play-caller": "play_caller",
}
# Splits whose values differ from player to player, so they can't be compared across a leaderboard
KICKER_SPLITS = {
    "Opponent tier": "opp_tier",
    "Home / Away": "venue",
    "Indoors / Outdoors": "roof_type",
    "Favored / Underdog": "favorite",
    "Team result": "result",
    "Implied team total": "implied_bucket",
    "Division game": "division",
    "Team QB": "team_qb",
    "Play-caller": "play_caller",
}
# For a D/ST the opponent's offense matters most: "Opponent tier" ranks offenses by D/ST points they give up
DST_SPLITS = {
    "Opponent tier": "opp_tier",
    "Home / Away": "venue",
    "Opp implied total": "opp_implied_bucket",
    "Favored / Underdog": "favorite",
    "Team result": "result",
    "Division game": "division",
    "Indoors / Outdoors": "roof_type",
    "Opposing QB": "opp_qb",
}
PLAYER_SPECIFIC_SPLITS = {"Team QB", "Offensive coordinator", "Play-caller"}


def defense_allowed(log: pd.DataFrame, pts: str) -> pd.DataFrame:
    """Fantasy points each defense allowed to each position, per game."""
    return (log.groupby(["season", "week", "game_id", "opp", "position"], as_index=False)[pts].sum()
               .rename(columns={"opp": "defense", pts: "allowed"}))


def _rank(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    # Rank 1 = fewest points allowed = toughest matchup
    return df.groupby(keys)["allowed_pg"].rank(method="min").astype(int)


def defense_ranks(log: pd.DataFrame, pts: str, as_of_week: bool) -> pd.DataFrame:
    """Defense-vs-position ranks.

    as_of_week=False: one rank per season using the full season (hindsight).
    as_of_week=True: rank going into each week using only earlier games, so it reflects
    what you would have known at the time. Week 1 has no rank.
    """
    allowed = defense_allowed(log, pts)
    if not as_of_week:
        r = allowed.groupby(["season", "defense", "position"], as_index=False).agg(
            allowed_pg=("allowed", "mean"), games=("allowed", "size"))
        r["opp_rank"] = _rank(r, ["season", "position"])
        return r

    frames = []
    for (season, week) in log[["season", "week"]].drop_duplicates().itertuples(index=False):
        prior = allowed[(allowed["season"] == season) & (allowed["week"] < week)]
        if prior.empty:
            continue
        r = prior.groupby(["defense", "position"], as_index=False).agg(allowed_pg=("allowed", "mean"))
        r["season"], r["week"] = season, week
        frames.append(r)
    r = pd.concat(frames, ignore_index=True)
    r["opp_rank"] = _rank(r, ["season", "week", "position"])
    return r


def _tier(rank) -> str:
    if pd.isna(rank):
        return "Unknown"
    for name, lo, hi in TIERS:
        if lo <= rank <= hi:
            return name
    return "Unknown"


def enrich(log: pd.DataFrame, pts: str, as_of_week: bool) -> pd.DataFrame:
    """Add pts, opponent rank/tier, weekly positional finish and implied-total bucket."""
    df = log.copy()
    df["pts"] = df[pts]
    ranks = defense_ranks(log, pts, as_of_week)
    keys = ["season", "week", "defense", "position"] if as_of_week else ["season", "defense", "position"]
    df = df.merge(ranks[keys + ["opp_rank"]].rename(columns={"defense": "opp"}),
                  on=[k if k != "defense" else "opp" for k in keys], how="left")
    df["opp_tier"] = df["opp_rank"].map(_tier)

    df["finish"] = df.groupby(["season", "week", "position"])["pts"].rank(ascending=False, method="min").astype(int)
    df["implied_bucket"] = pd.cut(df["implied_total"], [-np.inf, 20, 24, np.inf],
                                  labels=["Low (<20)", "Mid (20-24)", "High (24+)"]).astype(str)
    df.loc[df["implied_total"].isna(), "implied_bucket"] = "Unknown"
    df["opp_implied_bucket"] = pd.cut(df["opp_implied_total"], [-np.inf, 20, 24, np.inf],
                                      labels=["Low (<20)", "Mid (20-24)", "High (24+)"]).astype(str)
    df.loc[df["opp_implied_total"].isna(), "opp_implied_bucket"] = "Unknown"
    return df.sort_values(["season", "week"]).reset_index(drop=True)


def split_table(plog: pd.DataFrame, splits: dict[str, str] = SPLITS) -> pd.DataFrame:
    """One row per (split, value) for a single player's games."""
    overall = plog["pts"].mean()
    rows = []
    for split_name, col in splits.items():
        for value, g in plog.groupby(col):
            rows.append({
                "Split": split_name, "Value": value, "Games": len(g),
                "Avg pts": g["pts"].mean(), "vs. overall": g["pts"].mean() - overall,
                "Median pts": g["pts"].median(), "Avg finish": g["finish"].mean(),
                "Top-12 %": (g["finish"] <= 12).mean() * 100,
            })
    out = pd.DataFrame(rows)
    order = {v: i for i, v in enumerate(TIER_ORDER)}
    out["_o"] = out["Value"].map(order).fillna(99)
    return out.sort_values(["Split", "_o", "Value"]).drop(columns="_o").reset_index(drop=True)


def _volatility_one(g: pd.DataFrame) -> pd.Series:
    g = g.sort_values(["season", "week"])
    jumps = g.groupby("season")["finish"].diff().abs().dropna()
    pos = g["position"].iloc[-1]
    return pd.Series({
        "Games": len(g),
        "Avg pts": g["pts"].mean(),
        "Pts std": g["pts"].std(ddof=0),
        "Avg finish": g["finish"].mean(),
        "Median finish": g["finish"].median(),
        "Best": g["finish"].min(),
        "Worst": g["finish"].max(),
        "Finish std": g["finish"].std(ddof=0),
        "Avg rank jump": jumps.mean() if len(jumps) else np.nan,
        "Biggest jump": jumps.max() if len(jumps) else np.nan,
        "Top-5 %": (g["finish"] <= 5).mean() * 100,
        "Top-12 %": (g["finish"] <= 12).mean() * 100,
        "Top-24 %": (g["finish"] <= 24).mean() * 100,
        "Bust %": (g["finish"] > BUST_RANK[pos]).mean() * 100,
    })


def player_index(df: pd.DataFrame) -> pd.DataFrame:
    """player_id -> latest name/position/team plus a display label."""
    last = df.sort_values(["season", "week"]).groupby("player_id").tail(1)
    idx = last[["player_id", "player", "position", "team", "headshot_url"]].copy()
    idx["label"] = idx["player"] + " (" + idx["position"] + ", " + idx["team"] + ")"
    return idx.set_index("player_id")


def volatility(df: pd.DataFrame, min_games: int = 1) -> pd.DataFrame:
    out = df.groupby("player_id").apply(_volatility_one, include_groups=False)
    out = out[out["Games"] >= min_games]
    idx = player_index(df)
    out.insert(0, "Player", idx.loc[out.index, "player"])
    out.insert(1, "Pos", idx.loc[out.index, "position"])
    out.insert(2, "Team", idx.loc[out.index, "team"])
    return out


def split_leaderboard(df: pd.DataFrame, col: str, a: str, b: str, min_games_each: int) -> pd.DataFrame:
    """Per player: avg pts when col == a vs col == b, and the difference (a - b)."""
    sub = df[df[col].isin([a, b])]
    agg = sub.groupby(["player_id", col])["pts"].agg(["mean", "size"]).unstack(col)
    agg = agg.dropna()
    agg = agg[(agg[("size", a)] >= min_games_each) & (agg[("size", b)] >= min_games_each)]
    idx = player_index(df)
    total = df.groupby("player_id")["pts"].mean()
    out = pd.DataFrame({
        "Player": idx.loc[agg.index, "player"],
        "Pos": idx.loc[agg.index, "position"],
        "Team": idx.loc[agg.index, "team"],
        "Avg pts (all)": total.loc[agg.index],
        f"{a} avg": agg[("mean", a)],
        f"{a} G": agg[("size", a)].astype(int),
        f"{b} avg": agg[("mean", b)],
        f"{b} G": agg[("size", b)].astype(int),
    }, index=agg.index)
    out["Diff"] = out[f"{a} avg"] - out[f"{b} avg"]
    out["Diff %"] = out["Diff"] / out["Avg pts (all)"].replace(0, np.nan) * 100
    return out.sort_values("Diff", ascending=False)


def score_components(df: pd.DataFrame, rec_pts: float) -> pd.DataFrame:
    """Fantasy points split by source. Columns sum to the game's total for the given points-per-reception."""
    fumbles = df["rushing_fumbles_lost"] + df["receiving_fumbles_lost"] + df["sack_fumbles_lost"]
    two_pt = df["passing_2pt_conversions"] + df["rushing_2pt_conversions"] + df["receiving_2pt_conversions"]
    return pd.DataFrame({
        "Pass yds": df["passing_yards"] * 0.04,
        "Pass TD": df["passing_tds"] * 4,
        "INT": df["passing_interceptions"] * -2,
        "Rush yds": df["rushing_yards"] * 0.1,
        "Rush TD": df["rushing_tds"] * 6,
        "Receptions": df["receptions"] * rec_pts,
        "Rec yds": df["receiving_yards"] * 0.1,
        "Rec TD": df["receiving_tds"] * 6,
        "Fumbles lost": fumbles * -2,
        "2-pt / ST TD": two_pt * 2 + df["special_teams_tds"] * 6,
    }, index=df.index)


# Components grouped into the five stacks of the weekly breakdown chart
COMPONENT_GROUPS = {
    "Passing": ["Pass yds", "Pass TD"],
    "Rushing": ["Rush yds", "Rush TD"],
    "Receiving": ["Receptions", "Rec yds", "Rec TD"],
    "Turnovers": ["INT", "Fumbles lost"],
    "Other": ["2-pt / ST TD"],
}

RANKING_STATS = {
    "QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
           "carries", "rushing_yards", "rushing_tds"],
    "RB": ["carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds"],
    "WR": ["targets", "receptions", "receiving_yards", "receiving_tds", "carries", "rushing_yards"],
    "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
    "FLEX": ["carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds"],
}
STAT_LABELS = {
    "completions": "Cmp", "attempts": "Att", "passing_yards": "Pass yds", "passing_tds": "Pass TD",
    "passing_interceptions": "INT", "carries": "Car", "rushing_yards": "Rush yds", "rushing_tds": "Rush TD",
    "targets": "Tgt", "receptions": "Rec", "receiving_yards": "Rec yds", "receiving_tds": "Rec TD",
}
# Scoring stats stay as totals in per-game mode, like ESPN's player tables
TOTAL_ONLY = {"passing_tds", "passing_interceptions", "rushing_tds", "receiving_tds"}


# Efficiency columns: (label, numerator, denominator, scale, placed after this volume stat's column)
RATES = [
    ("Cmp %", "completions", "attempts", 100, "attempts"),
    ("Y/A", "passing_yards", "attempts", 1, "passing_yards"),
    ("YPC", "rushing_yards", "carries", 1, "rushing_yards"),
    ("Catch %", "receptions", "targets", 100, "receptions"),
    ("Y/Tgt", "receiving_yards", "targets", 1, "receiving_yards"),
    ("Y/Rec", "receiving_yards", "receptions", 1, "receiving_yards"),
]


def rankings(df: pd.DataFrame, slot: str, per_game: bool, min_att: int = 10) -> pd.DataFrame:
    """ESPN-style season table for one position, or FLEX (RB/WR/TE), ranked by total points.

    Includes efficiency rates (yards per carry, per target, ...) next to the volume stats they come from. A rate is
    blank when the player has fewer than `min_att` of its denominator (carries, targets, ...), since a handful of
    attempts says little.
    """
    positions = ["RB", "WR", "TE"] if slot == "FLEX" else [slot]
    sub = df[df["position"].isin(positions)]
    stats = RANKING_STATS[slot]
    g = sub.groupby("player_id")
    out = pd.DataFrame({
        "GP": g.size(),
        "Total pts": g["pts"].sum(),
        "Avg pts": g["pts"].mean(),
        "Last 3 avg": g["pts"].apply(lambda s: s.tail(3).mean()),
        "Avg finish": g["finish"].mean(),
    })
    for col in stats:
        total = g[col].sum()
        out[STAT_LABELS[col] + ("/G" if per_game and col not in TOTAL_ONLY else "")] = (
            total / out["GP"] if per_game and col not in TOTAL_ONLY else total)
    if "targets" in stats:
        out["Tgt share %"] = g["targets"].sum() / g["team_targets"].sum().replace(0, np.nan) * 100
    for label, num, den, scale, after in RATES:
        if num not in stats or den not in stats:
            continue
        n = g[den].sum()
        rate = (g[num].sum() / n.replace(0, np.nan) * scale).where(n >= min_att)
        anchor = STAT_LABELS[after] + ("/G" if per_game and after not in TOTAL_ONLY else "")
        cols = list(out.columns)
        at = cols.index(anchor) + 1
        while at < len(cols) and cols[at] in {r[0] for r in RATES}:  # keep rates after the same stat together
            at += 1
        out.insert(at, label, rate)

    idx = player_index(sub)
    out.insert(0, "Player", idx.loc[out.index, "player"])
    out.insert(1, "Pos", idx.loc[out.index, "position"])
    out.insert(2, "Team", idx.loc[out.index, "team"])
    out = out.sort_values("Total pts", ascending=False)
    out.insert(0, "Rank", range(1, len(out) + 1))
    if slot == "FLEX":
        out.insert(3, "Pos rank", out["Pos"] + out.groupby("Pos").cumcount().add(1).astype(str))
    return out


# ---------------------------------------------------------------- kickers

FG_BUCKETS = {"0-39": ["0_19", "20_29", "30_39"], "40-49": ["40_49"], "50-59": ["50_59"], "60+": ["60_"]}


def fg_by_distance(klog: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, keys in FG_BUCKETS.items():
        made = sum(klog[f"fg_made_{k}"].sum() for k in keys)
        missed = sum(klog[f"fg_missed_{k}"].sum() for k in keys)
        rows.append({"Distance": label, "Made": int(made), "Att": int(made + missed),
                     "FG %": made / (made + missed) * 100 if made + missed else np.nan})
    made, att = klog["fg_made"].sum(), klog["fg_att"].sum()
    rows.append({"Distance": "Total", "Made": int(made), "Att": int(att), "FG %": made / att * 100 if att else np.nan})
    return pd.DataFrame(rows)


def team_kicking(log: pd.DataFrame) -> pd.DataFrame:
    """Per team: kick volume per game for its kickers, and how many kicks opponents attempt against it."""
    k = log[log["position"] == "K"]
    per_game = k.groupby(["team", "game_id"])[["fg_att", "fg_made", "pat_att", "pts"]].sum().reset_index()
    team = per_game.groupby("team").agg(GP=("game_id", "nunique"), fg_att=("fg_att", "mean"),
                                        fg_made=("fg_made", "mean"), pat_att=("pat_att", "mean"), pts=("pts", "mean"))
    team["fg_pct"] = per_game.groupby("team")["fg_made"].sum() / per_game.groupby("team")["fg_att"].sum() * 100
    allowed = k.groupby(["opp", "game_id"])[["fg_att", "pts"]].sum().reset_index().groupby("opp").mean(numeric_only=True)
    team["opp_fg_att"] = allowed["fg_att"]
    team["opp_k_pts"] = allowed["pts"]
    return team.rename(columns={"fg_att": "FG att/G", "fg_made": "FG made/G", "pat_att": "XP att/G", "pts": "K pts/G",
                                "fg_pct": "FG %", "opp_fg_att": "Opp FG att/G vs them", "opp_k_pts": "K pts allowed/G"})


# ---------------------------------------------------------------- D/ST

def dst_table(log: pd.DataFrame) -> pd.DataFrame:
    d = log[log["position"] == "DST"]
    g = d.groupby("team")
    out = pd.DataFrame({
        "GP": g.size(), "Total pts": g["pts"].sum(), "Avg pts": g["pts"].mean(), "Avg finish": g["finish"].mean(),
        "Sacks/G": g["sacks"].mean(), "INT/G": g["ints"].mean(), "FR/G": g["fum_rec"].mean(),
        "TDs": g["def_td"].sum() + g["st_td"].sum(), "Pts allowed/G": g["pts_allowed"].mean(),
        "Yds allowed/G": g["yds_allowed"].mean(), "Top-12 %": g["finish"].apply(lambda s: (s <= 12).mean() * 100),
    })
    return out.sort_values("Total pts", ascending=False)


def dst_components(d: pd.DataFrame) -> pd.DataFrame:
    from .data import PTS_ALLOWED_TIERS, YDS_ALLOWED_TIERS, _tier_points
    return pd.DataFrame({
        "Sacks": d["sacks"],
        "Takeaways": 2 * (d["ints"] + d["fum_rec"]),
        "TDs": 6 * (d["def_td"] + d["st_td"]),
        "Pts allowed": _tier_points(d["pts_allowed"], PTS_ALLOWED_TIERS),
        "Yds allowed": _tier_points(d["yds_allowed"], YDS_ALLOWED_TIERS),
        "Safeties / blocks": 2 * (d["safeties"] + d["blocks"]),
    }, index=d.index)


def next_games(sched: pd.DataFrame) -> pd.DataFrame:
    """Each team's next unplayed game (one row per team), from the team's point of view."""
    todo = sched[sched["result"].isna() & (sched["game_type"] == "REG")].sort_values("week")
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        part = todo[["week", "gameday", f"{side}_team", f"{other}_team", "spread_line", "total_line"]].copy()
        part.columns = ["week", "gameday", "team", "opp", "spread_line", "total_line"]
        part["venue"] = "Home" if side == "home" else "Away"
        sign = 1 if side == "home" else -1
        part["team_spread"] = sign * part["spread_line"]
        part["implied_total"] = part["total_line"] / 2 + part["team_spread"] / 2
        part["opp_implied_total"] = part["total_line"] / 2 - part["team_spread"] / 2
        rows.append(part)
    allg = pd.concat(rows).sort_values("week")
    return allg.groupby("team").head(1).set_index("team")


# ---------------------------------------------------------------- team distribution

def team_distribution(tlog: pd.DataFrame) -> pd.DataFrame:
    """How one team's targets, air yards, carries and fantasy points split across its players.

    "Share" columns divide by the team's totals over every game in `tlog`; "share when active"
    only counts the games that player appeared in, so a player who missed time isn't undersold.
    """
    per_game = tlog.groupby("game_id")[["team_targets", "team_air_yards"]].first()
    team_tgt, team_air = per_game["team_targets"].sum(), per_game["team_air_yards"].sum()
    team_car, team_pts = tlog["carries"].sum(), tlog["pts"].sum()
    g = tlog.groupby("player_id")
    tgt, air = g["targets"].sum(), g["receiving_air_yards"].sum()
    active_tgt = tlog.groupby("player_id")["game_id"].apply(lambda ids: per_game.loc[ids.unique(), "team_targets"].sum())
    out = pd.DataFrame({
        "G": g["game_id"].nunique(),
        "Tgt": tgt,
        "Tgt/G": tgt / g["game_id"].nunique(),
        "Tgt share %": tgt / team_tgt * 100 if team_tgt else np.nan,
        "Share when active %": tgt / active_tgt.replace(0, np.nan) * 100,
        "Air yds share %": air / team_air * 100 if team_air else np.nan,
        "aDOT": air / tgt.replace(0, np.nan),
        "Rec": g["receptions"].sum(),
        "Catch %": g["receptions"].sum() / tgt.replace(0, np.nan) * 100,
        "Rec yds": g["receiving_yards"].sum(),
        "Yds/tgt": g["receiving_yards"].sum() / tgt.replace(0, np.nan),
        "Rec TD": g["receiving_tds"].sum(),
        "Car": g["carries"].sum(),
        "Rush share %": g["carries"].sum() / team_car * 100 if team_car else np.nan,
        "Pts": g["pts"].sum(),
        "Pts/G": g["pts"].mean(),
        "Pts share %": g["pts"].sum() / team_pts * 100 if team_pts else np.nan,
    })
    out = out[(out["Tgt"] > 0) | (out["Car"] > 0)]
    idx = player_index(tlog)
    out.insert(0, "Player", idx.loc[out.index, "player"])
    out.insert(1, "Pos", idx.loc[out.index, "position"])
    return out.sort_values(["Tgt", "Car"], ascending=False)


def weekly_shares(tlog: pd.DataFrame, player_ids: list[str], stat: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per game, each player's % of the team's `stat` ("targets", "carries" or "pts"), plus "Everyone else".

    Returns (shares, raw values). Target totals include every position (e.g. fullbacks); carries and
    points are summed over the QB/RB/WR/TE rows in `tlog`.
    """
    keys = ["season", "week"]
    if stat == "targets":
        team_total = tlog.groupby(keys)["team_targets"].first()
    else:
        team_total = tlog.groupby(keys)[stat].sum()
    raw = tlog.pivot_table(index=keys, columns="player_id", values=stat, aggfunc="sum").fillna(0)
    raw = raw.reindex(columns=player_ids, fill_value=0)
    raw["Everyone else"] = team_total - raw.sum(axis=1)
    shares = raw.div(team_total.where(team_total > 0), axis=0) * 100
    return shares, raw


def share_by_qb(tlog: pd.DataFrame) -> pd.DataFrame:
    """Target share (%) for each player under each starting QB, with that QB's game count in the header."""
    per_game = tlog.groupby("game_id")[["team_targets", "team_qb"]].first()
    qb_targets = per_game.groupby("team_qb")["team_targets"].sum()
    qb_games = per_game.groupby("team_qb").size()
    tg = tlog.pivot_table(index="player_id", columns="team_qb", values="targets", aggfunc="sum").fillna(0)
    shares = tg.div(qb_targets, axis=1) * 100
    shares = shares[tg.sum(axis=1) > 0]
    shares.columns = [f"{qb} ({qb_games[qb]} G)" for qb in shares.columns]
    return shares


# ---------------------------------------------------------------- rising floor

def floor_series(plog: pd.DataFrame, window: int) -> pd.DataFrame:
    """Rolling mean, std and floor (mean − std) of a player's points over their last `window` games."""
    g = plog.sort_values(["season", "week"])
    roll = g["pts"].rolling(window, min_periods=window)
    out = pd.DataFrame({"season": g["season"], "week": g["week"], "mean": roll.mean(), "std": roll.std(ddof=0)})
    out["floor"] = out["mean"] - out["std"]
    return out.dropna(subset=["floor"])


def _floor_trend_one(g: pd.DataFrame, window: int) -> pd.Series:
    s = floor_series(g, window)
    f = s["floor"].to_numpy()
    if len(f) < 3:
        return pd.Series(dtype=float)
    x = np.arange(len(f))
    slope, intercept = np.polyfit(x, f, 1)
    fitted = slope * x + intercept
    ss_tot = ((f - f.mean()) ** 2).sum()
    return pd.Series({
        "Games": len(g),
        "Floor now": f[-1],
        "Floor start": f[0],
        "Change": f[-1] - f[0],
        "Slope / game": slope,
        "Steadiness R²": 1 - ((f - fitted) ** 2).sum() / ss_tot if ss_tot > 0 else np.nan,
        "Weeks up %": (np.diff(f) > 0).mean() * 100,
        "Mean now": s["mean"].iloc[-1],
        "Std now": s["std"].iloc[-1],
    })


def floor_trend(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Rank players by how steadily their rolling floor (mean − std of points) is rising.

    Slope is the least-squares trend of the floor per game; R² says how straight that climb is
    (1 = steady climb every week, near 0 = noisy); Weeks up % counts game-to-game increases.
    Players need at least window + 2 games to get three floor points.
    """
    out = df.groupby("player_id").apply(_floor_trend_one, window=window, include_groups=False)
    if isinstance(out, pd.Series):  # every player had too few games
        out = out.unstack()
    if out.empty:
        return out
    out = out.dropna(subset=["Slope / game"])[
        ["Games", "Floor now", "Floor start", "Change", "Slope / game", "Steadiness R²", "Weeks up %", "Mean now", "Std now"]]
    idx = player_index(df)
    out.insert(0, "Player", idx.loc[out.index, "player"])
    out.insert(1, "Pos", idx.loc[out.index, "position"])
    out.insert(2, "Team", idx.loc[out.index, "team"])
    return out.sort_values("Slope / game", ascending=False)


# Team and player box-score breakdowns: label -> column in data.load_player_stats
OFFENSE_STATS = {"Pass att": "attempts", "Cmp": "completions", "Pass yds": "passing_yards", "Pass TD": "passing_tds",
                 "INT thrown": "passing_interceptions", "Sacked": "sacks_suffered", "Car": "carries",
                 "Rush yds": "rushing_yards", "Rush TD": "rushing_tds", "Tgt": "targets", "Rec": "receptions",
                 "Rec yds": "receiving_yards", "Rec TD": "receiving_tds", "Scrimmage TD": "scrimmage_tds",
                 "Fum lost": "fumbles_lost"}
DEFENSE_STATS = {"Sacks": "def_sacks", "QB hits": "def_qb_hits", "TFL": "def_tackles_for_loss", "Tackles": "tackles",
                 "INT": "def_interceptions", "PD": "def_pass_defended", "FF": "def_fumbles_forced",
                 "FR": "fumble_recovery_opp", "Def TD": "def_tds", "Safeties": "def_safeties"}
SIDE_STATS = {"Offense": OFFENSE_STATS, "Defense": DEFENSE_STATS}


def team_overview(raw: pd.DataFrame, scores: pd.DataFrame, side: str, per_game: bool) -> pd.DataFrame:
    """One row per team: games, points scored/allowed, yards allowed (defense) and the side's box-score stats."""
    stats = SIDE_STATS[side]
    games = raw.groupby("team")["game_id"].nunique()
    totals = raw.groupby("team")[list(stats.values())].sum().rename(columns={v: k for k, v in stats.items()})
    sc = scores[scores["game_id"].isin(raw["game_id"])].groupby("team")[["pts_for", "pts_against"]].sum()
    out = pd.DataFrame({"G": games})
    if side == "Offense":
        out["Pts"] = sc["pts_for"]
    else:
        out["Pts allowed"] = sc["pts_against"]
        offense = raw.groupby("opp")[["passing_yards", "sack_yards_lost", "rushing_yards"]].sum()
        out["Yds allowed"] = offense["passing_yards"] - offense["sack_yards_lost"] + offense["rushing_yards"]
    out = out.join(totals)
    if per_game:
        out[out.columns[1:]] = out[out.columns[1:]].div(out["G"], axis=0)
    return out.rename_axis("Team")


def opponent_adjusted(scores: pd.DataFrame) -> pd.DataFrame:
    """Add opponent-adjusted points to one season's team-game scores.

    For each game, the opponent's *usual* is its average over its other games (leaving this one out, so a team's
    own result doesn't count toward its opponent's average):
      adj_for     = points scored  - what the opponent's defense usually allows   (+ = better than expected)
      adj_against = points allowed - what the opponent's offense usually scores   (- = better than expected)
      sched_for / sched_against = that usual minus the league average: + = an opponent that allows / scores more
    """
    g = scores.copy()
    pair = g[["game_id", "team", "pts_for", "pts_against"]].rename(
        columns={"team": "opp", "pts_for": "o_for", "pts_against": "o_against"})
    g = g.merge(pair, on="game_id")
    g = g[g["team"] != g["opp"]]
    tot = scores.groupby("team").agg(sum_for=("pts_for", "sum"), sum_against=("pts_against", "sum"),
                                     n=("game_id", "nunique"))
    o = tot.reindex(g["opp"])
    n_other = (o["n"].to_numpy() - 1).astype(float)
    n_other[n_other <= 0] = np.nan
    usual_allowed = (o["sum_against"].to_numpy() - g["o_against"].to_numpy()) / n_other
    usual_scored = (o["sum_for"].to_numpy() - g["o_for"].to_numpy()) / n_other
    league = scores["pts_for"].mean()
    g["adj_for"] = g["pts_for"] - usual_allowed
    g["adj_against"] = g["pts_against"] - usual_scored
    g["sched_for"] = usual_allowed - league
    g["sched_against"] = usual_scored - league
    return g.drop(columns=["o_for", "o_against"])


def recent_form(scores: pd.DataFrame, col: str, last: tuple[int, ...] = (2, 3, 4)) -> pd.DataFrame:
    """Per team: points by game (oldest first), average over the last N games for each N, the average over all
    games given, and the trend (least-squares slope, points per game gained each game; needs 3+ games)."""
    rows = {}
    for team, g in scores.sort_values(["season", "week"]).groupby("team"):
        v = g[col].to_numpy(dtype=float)
        row = {"By week": v.tolist(), "Avg": v.mean()}
        for n in last:
            row[f"Last {n}"] = v[-n:].mean() if len(v) >= n else np.nan
        row["Trend"] = np.polyfit(np.arange(len(v)), v, 1)[0] if len(v) >= 3 else np.nan
        rows[team] = row
    out = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Team")
    num = [c for c in out.columns if c != "By week"]
    out[num] = out[num].astype(float)  # the list column makes from_dict produce object dtype
    return out


def player_breakdown(raw: pd.DataFrame, side: str) -> pd.DataFrame:
    """One row per player on a team: games and totals of the side's stats, dropping players with none."""
    stats = SIDE_STATS[side]
    g = raw.sort_values("week").groupby("player_id")
    out = g[list(stats.values())].sum().rename(columns={v: k for k, v in stats.items()})
    out = out[out.ne(0).any(axis=1)]
    last = g[["player", "position"]].last().loc[out.index]
    out.insert(0, "Player", last["player"])
    out.insert(1, "Pos", last["position"])
    out.insert(2, "G", g["game_id"].nunique().loc[out.index])
    return out
