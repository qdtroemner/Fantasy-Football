"""Scouting report: why a player scores what he scores.

Each function answers one question we kept asking by hand when deciding who to start:

  - usage_trend:      is his role (snaps, share of targets and carries) growing, shrinking or steady?
  - boom_bust:        what is different about his big weeks and his bad weeks?
  - game_script:      does he get the ball more when his team is trailing, close or leading?
  - quarter_points:   when in the game do his points come?
  - target_competition: who else on his team is getting the ball, week by week?
  - split_check:      can a split (e.g. vs tough defenses) be trusted, or is it one or two big games?
  - defense_split:    how many rushing and receiving points a defense allows to a position, with ranks
  - injury_history:   his practice and game statuses from the weekly injury report
  - findings:         plain-language bullets that summarize all of the above

Play-by-play comes from nflverse (2016+), cached in data/ like the rest.
"""

from __future__ import annotations

import nflreadpy as nfl
import numpy as np
import pandas as pd

from . import analysis, data

PBP_COLS = ["game_id", "season", "week", "season_type", "qtr", "posteam", "play_type", "pass_attempt", "rush_attempt",
            "complete_pass", "air_yards", "pass_touchdown", "rush_touchdown", "receiver_player_id", "rusher_player_id",
            "passer_player_id", "interception", "score_differential", "two_point_conv_result", "two_point_attempt",
            "receiving_yards", "rushing_yards", "passing_yards", "fumble_lost", "fumbled_1_player_id"]
STATES = ["Trailing by 8+", "Within 7", "Leading by 8+"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4", "OT"]
RECENT = 3  # "recent" = the player's last this-many games


# ---------------------------------------------------------------- loading

def load_pbp(season: int, current_season: int) -> pd.DataFrame:
    """Regular-season plays with only the columns the scouting report needs."""
    pbp = data._cached("pbp", season, lambda: nfl.load_pbp([season]).select(PBP_COLS), season >= current_season)
    return pbp[pbp["season_type"] == "REG"]


def load_injury_reports(season: int, current_season: int) -> pd.DataFrame:
    return data._cached("injuries", season, lambda: nfl.load_injuries([season]), season >= current_season)


# ---------------------------------------------------------------- role

def team_totals(log: pd.DataFrame) -> pd.DataFrame:
    """Team carries per game (all positions), keyed by game_id and team."""
    return log.groupby(["game_id", "team"], as_index=False)["carries"].sum().rename(columns={"carries": "team_carries"})


def usage_trend(plog: pd.DataFrame, team_log: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """One row per game: snap %, targets and target share, carries and carry share, air yards share, points."""
    t = plog.merge(team_totals(team_log), on=["game_id", "team"], how="left")
    t = t.merge(snaps[["player_id", "game_id", "snap"]], on=["player_id", "game_id"], how="left")
    out = pd.DataFrame({
        "season": t["season"], "week": t["week"], "opp": t["opp"], "team_qb": t["team_qb"],
        "snap": t["snap"], "targets": t["targets"], "tgt_share": t["targets"] / t["team_targets"],
        "carries": t["carries"], "carry_share": t["carries"] / t["team_carries"],
        "air_share": t["receiving_air_yards"] / t["team_air_yards"],
        "touches": t["carries"] + t["receptions"], "pts": t["pts"],
    })
    return out.sort_values(["season", "week"]).reset_index(drop=True)


def usage_summary(trend: pd.DataFrame, recent: int = RECENT) -> pd.DataFrame:
    """Earlier games vs the last `recent` games, for each usage measure."""
    if len(trend) <= recent:
        return pd.DataFrame()
    early, late = trend.iloc[:-recent], trend.tail(recent)
    cols = {"snap": "Snap %", "targets": "Targets", "tgt_share": "Target share", "carries": "Carries",
            "carry_share": "Carry share", "touches": "Touches", "pts": "Points"}
    rows = []
    for c, label in cols.items():
        e, l = early[c].mean(), late[c].mean()
        rows.append({"Measure": label, "Earlier": e, f"Last {recent}": l, "Change": l - e})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- big weeks vs bad weeks

BOOM_FACTORS = {
    "snap": "Snap %", "targets": "Targets", "tgt_share": "Target share", "carries": "Carries", "tds": "TDs",
    "team_targets": "Team targets (pass volume)", "opp_rank": "Opponent rank (32 = softest)",
    "implied_total": "Team implied total", "margin": "Final margin",
}


def boom_bust(trend: pd.DataFrame, plog: pd.DataFrame) -> pd.DataFrame:
    """Compare the player's best third of games with his worst third on each factor.

    `Gap` is the difference in standard deviations, so factors measured in different units can be ranked.
    """
    t = trend.copy()
    p = plog.sort_values(["season", "week"]).reset_index(drop=True)
    t["tds"] = (p["rushing_tds"] + p["receiving_tds"] + p["passing_tds"].where(p["position"] == "QB", 0)).values
    for c in ("team_targets", "opp_rank", "implied_total", "margin"):
        t[c] = p[c].values
    if len(t) < 6:
        return pd.DataFrame()
    n = max(2, len(t) // 3)
    order = t["pts"].sort_values()
    bust, boom = t.loc[order.index[:n]], t.loc[order.index[-n:]]
    rows = []
    for c, label in BOOM_FACTORS.items():
        if t[c].notna().sum() < 4 or t[c].fillna(0).abs().sum() == 0:
            continue
        sd = t[c].std()
        gap = (boom[c].mean() - bust[c].mean()) / sd if sd and sd > 0 else 0.0
        rows.append({"Factor": label, "key": c, f"Best {n} games": boom[c].mean(), f"Worst {n} games": bust[c].mean(),
                     "Gap": gap})
    out = pd.DataFrame(rows)
    out.attrs.update(n=n, boom_pts=boom["pts"].mean(), bust_pts=bust["pts"].mean())
    return out.sort_values("Gap", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- play-by-play

def _player_plays(pbp: pd.DataFrame, pid: str) -> pd.DataFrame:
    return pbp[(pbp["receiver_player_id"] == pid) | (pbp["rusher_player_id"] == pid) | (pbp["passer_player_id"] == pid)
               | (pbp["fumbled_1_player_id"] == pid)]


def play_points(plays: pd.DataFrame, pid: str, rec_pts: float) -> pd.Series:
    """Fantasy points each play earned the player (standard scoring plus `rec_pts` per catch)."""
    rec = plays["receiver_player_id"] == pid
    rush = plays["rusher_player_id"] == pid
    pas = plays["passer_player_id"] == pid
    two = plays["two_point_conv_result"] == "success"
    f = lambda c: plays[c].fillna(0)
    pts = (rec * (rec_pts * f("complete_pass") + 0.1 * f("receiving_yards") + 6 * f("pass_touchdown"))
           + rush * (0.1 * f("rushing_yards") + 6 * f("rush_touchdown"))
           + pas * (0.04 * f("passing_yards") + 4 * f("pass_touchdown") - 2 * f("interception"))
           + (rec | rush | pas) * two * 2
           - 2 * ((plays["fumbled_1_player_id"] == pid) & (f("fumble_lost") == 1)))
    return pts.where(~(plays["two_point_attempt"].fillna(0) == 1) | two, 0.0)


def quarter_points(pbp: pd.DataFrame, pid: str, game_ids, rec_pts: float) -> pd.DataFrame:
    """Points per game in each quarter (one row per game), from play-by-play."""
    plays = _player_plays(pbp[pbp["game_id"].isin(game_ids)], pid).copy()
    plays["pts"] = play_points(plays, pid, rec_pts)
    plays["q"] = plays["qtr"].clip(upper=5).map(dict(enumerate(QUARTERS, 1)))
    per = plays.pivot_table(index="game_id", columns="q", values="pts", aggfunc="sum")
    per = per.reindex(index=list(game_ids), columns=QUARTERS).fillna(0.0)
    per["Total"] = per.sum(axis=1)
    return per


def _state(diff: pd.Series) -> pd.Series:
    return pd.cut(diff, [-100, -7.5, 7.5, 100], labels=STATES)


def game_script(pbp: pd.DataFrame, pid: str, team_by_game: pd.Series, rec_pts: float) -> pd.DataFrame:
    """For each game state: share of the team's plays, how pass-heavy the team is, and the player's share of
    targets and carries. `team_by_game` maps game_id -> the player's team that game."""
    plays = pbp[pbp["game_id"].isin(team_by_game.index)]
    plays = plays[plays["posteam"].values == team_by_game.reindex(plays["game_id"]).values]
    plays = plays[plays["play_type"].isin(["pass", "run"])].copy()
    plays["state"] = _state(plays["score_differential"])
    plays["target"] = plays["receiver_player_id"].notna()
    plays["carry"] = plays["rush_attempt"].fillna(0) == 1
    plays["mine_t"] = plays["receiver_player_id"] == pid
    plays["mine_c"] = plays["carry"] & (plays["rusher_player_id"] == pid)
    plays["pts"] = play_points(plays, pid, rec_pts)
    g = plays.groupby("state", observed=False)
    out = pd.DataFrame({
        "Share of team plays": g.size() / len(plays) if len(plays) else np.nan,
        "Team pass rate": g["play_type"].apply(lambda s: (s == "pass").mean()),
        "Target share": g["mine_t"].sum() / g["target"].sum().replace(0, np.nan),
        "Carry share": g["mine_c"].sum() / g["carry"].sum().replace(0, np.nan),
        "Pts per 10 team plays": 10 * g["pts"].sum() / g.size().replace(0, np.nan),
    }).reindex(STATES)
    out.index.name = "Game state"
    return out


def target_competition(team_log: pd.DataFrame, team: str, weeks: int = 6) -> pd.DataFrame:
    """Targets per game for the team's leading pass-catchers over its last `weeks` games."""
    t = team_log[team_log["team"] == team]
    last = sorted(t["week"].unique())[-weeks:]
    t = t[t["week"].isin(last)]
    piv = t.pivot_table(index="player", columns="week", values="targets", aggfunc="sum").fillna(0)
    piv = piv[piv.sum(axis=1) > 0]
    piv = piv.loc[piv.sum(axis=1).sort_values(ascending=False).index].head(7)
    piv.columns = [f"Wk {w}" for w in piv.columns]
    return piv.astype(int)


# ---------------------------------------------------------------- splits

def split_check(plog: pd.DataFrame, col: str, plog_asof: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per split value: games, average, median, average without the best game and a verdict on how far to trust it.

    For the opponent-tier split, `plog_asof` (the same games ranked with only earlier weeks) adds the average a
    split would have shown at the time, which is what matters for predicting the next game.
    """
    overall = plog["pts"].mean()
    rows = []
    for value, g in plog.groupby(col, observed=True):
        pts = g["pts"].sort_values()
        no_best = pts.iloc[:-1].mean() if len(pts) > 1 else np.nan
        row = {"Value": value, "Games": len(pts), "Avg pts": pts.mean(), "Median pts": pts.median(),
               "Avg without best game": no_best}
        if plog_asof is not None:
            a = plog_asof[plog_asof[col] == value]["pts"]
            row["Avg (ranks known at the time)"] = a.mean() if len(a) else np.nan
        reasons = []
        notable = abs(pts.mean() - overall) >= 1.5  # only question splits that would change a decision
        if len(pts) < 5:
            reasons.append(f"only {len(pts)} games")
        if len(pts) > 1 and abs(pts.mean() - pts.median()) >= 3:
            reasons.append("average far from median")
        if notable and len(pts) > 1 and np.sign(pts.mean() - overall) != np.sign(no_best - overall):
            reasons.append("one game flips it")
        asof_avg = row.get("Avg (ranks known at the time)")
        if notable and pd.notna(asof_avg) and np.sign(pts.mean() - overall) != np.sign(asof_avg - overall):
            reasons.append("gone with ranks known at the time")
        row["Trust"] = "Solid" if not reasons else ("Shaky: " + ", ".join(reasons))
        rows.append(row)
    return pd.DataFrame(rows)


SHRINK = 6  # a split from n games keeps n / (n + SHRINK) of its difference from the player's average
SIMILAR_SD = 0.5  # "similar defense" = within this many standard deviations of points allowed
MIN_SIMILAR = 5  # widen the window step by step until at least this many of his games fall inside it
WIDEN = (0.5, 0.75, 1.0, 1.25)  # window widths tried, in SD; past the last one his own games say too little
MIN_LEAGUE = 100  # the league-wide window widens through WIDEN until it holds this many games
BANDS = [(-np.inf, -1.0, "Very tough"), (-1.0, -0.35, "Tough"), (-0.35, 0.35, "Average"),
         (0.35, 1.0, "Soft"), (1.0, np.inf, "Very soft")]


def defense_strength(log: pd.DataFrame) -> pd.DataFrame:
    """Each defense's points allowed per game to each position, as a z-score within its season.

    Points allowed are roughly bell-shaped, so ranks hide how close the middle teams are: ranks 11-22
    can sit within two points of each other while the top and bottom few are far apart. The z-score
    keeps those distances (negative = tougher than average).
    """
    r = analysis.defense_ranks(log, "pts", as_of_week=False)
    r["opp_z"] = r.groupby(["season", "position"])["allowed_pg"].transform(lambda x: (x - x.mean()) / x.std())
    return r.rename(columns={"defense": "opp"})[["season", "opp", "position", "opp_z", "allowed_pg", "opp_rank"]]


def with_strength(plog: pd.DataFrame, strength: pd.DataFrame) -> pd.DataFrame:
    """Add opp_z (opponent's z-score against this player's position that season) to a game log."""
    return plog.drop(columns=["opp_z"], errors="ignore").merge(
        strength[["season", "opp", "position", "opp_z"]], on=["season", "opp", "position"], how="left")


def band(z: float) -> str:
    if pd.isna(z):
        return "Unknown"
    return next(name for lo, hi, name in BANDS if lo <= z < hi)


def similar_defense(plog: pd.DataFrame, z: float) -> tuple[pd.Series, float, bool]:
    """Games against defenses close to strength z: a window centered on this week's opponent, so a
    rank-10 defense is compared with ranks around it instead of being cut off at a tier border.

    The window widens through WIDEN until it holds MIN_SIMILAR games. Returns (mask, width, enough):
    enough is False when even the widest window is short, so callers should lean on the league-wide effect.
    """
    for w in WIDEN:
        mask = (plog["opp_z"] - z).abs() <= w
        if mask.sum() >= MIN_SIMILAR:
            return mask, w, True
    return mask, w, False


def league_matchup_effect(log: pd.DataFrame, position: str, z: float, base: float) -> tuple[float, int]:
    """How much players like him score above or below their own season average against defenses near z.

    "Like him" = same position, 6+ games that season and a season average of at least 60% of his, so
    backups who barely play don't water it down. Returns (average difference, games).
    """
    g = log[log["position"] == position]
    per = g.groupby(["player_id", "season"])["pts"]
    avg, n = per.transform("mean"), per.transform("size")
    pool = g[(n >= 6) & (avg >= 0.6 * base)]
    dev = pool["pts"] - avg[pool.index]
    for w in WIDEN:
        near = (pool["opp_z"] - z).abs() <= w
        if near.sum() >= MIN_LEAGUE:
            break
    return (dev[near].mean() if near.any() else 0.0), int(near.sum())


def situation_match(plog: pd.DataFrame, conditions: dict[str, pd.Series], priors: dict[str, float] | None = None,
                    league_only: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """How this player has scored in situations like his next game, judged on his own history.

    `plog` should hold only games with his current team, since a split reflects how that team plays.
    `conditions` maps a label (e.g. "Home", "Favored", "Similar defense") to a boolean mask over plog.
    Each condition's average becomes a difference from his overall average, shrunk toward zero when it
    rests on few games, and the shrunk differences are added to his average for the estimate.
    Look-alike games match at least two of the conditions.

    `priors` gives a condition a value to shrink toward instead of zero (the league-wide matchup effect),
    so a thin split of his own blends into what usually happens. Conditions in `league_only` use the
    prior alone, for when his own games are too few to say anything.
    """
    priors, league_only = priors or {}, league_only or set()
    if plog.empty:
        return pd.DataFrame(), pd.DataFrame(), {}
    base = plog["pts"].mean()
    rows, adj = [], 0.0
    for label, mask in conditions.items():
        x = plog.loc[mask, "pts"]
        diff = x.mean() - base if len(x) else 0.0
        prior = priors.get(label, 0.0)
        if label in league_only:
            shrunk, source = prior, "League-wide"
        else:
            shrunk = (diff * len(x) + prior * SHRINK) / (len(x) + SHRINK)
            source = "His games + league" if label in priors else "His games"
        adj += shrunk
        rows.append({"Condition": label, "Games": len(x), "Avg pts": x.mean() if len(x) else np.nan,
                     "Median pts": x.median() if len(x) else np.nan, "Difference": diff,
                     "League-wide": priors.get(label, np.nan), "Counted": shrunk, "Based on": source})
    match = sum(m.astype(int) for m in conditions.values())
    alike = plog[match >= min(2, len(conditions))].assign(Matches=match).sort_values(["season", "week"])
    summary = {"games": len(plog), "base": base, "estimate": base + adj, "alike_n": len(alike),
               "alike_avg": alike["pts"].mean(), "alike_median": alike["pts"].median(),
               "alike_10": (alike["pts"] >= 10).mean() if len(alike) else np.nan}
    return pd.DataFrame(rows), alike, summary


def band_table(plog: pd.DataFrame) -> pd.DataFrame:
    """His average against each of the five defense-strength bands."""
    b = plog["opp_z"].map(band)
    order = [name for *_, name in BANDS]
    g = plog.groupby(b)["pts"].agg(Games="size", Avg="mean", Median="median").reindex(order)
    g["Games"] = g["Games"].fillna(0).astype(int)
    return g.rename(columns={"Avg": "Avg pts", "Median": "Median pts"}).rename_axis("Defense")


# ---------------------------------------------------------------- defenses

def defense_split(log: pd.DataFrame, position: str, season: int, thru_week: int | None = None) -> pd.DataFrame:
    """Rushing and receiving fantasy points each defense allows to `position` per game, with ranks
    (1 = allows the fewest = toughest). Points use standard scoring plus the log's reception value."""
    d = log[(log["season"] == season) & (log["position"] == position)]
    if thru_week is not None:
        d = d[d["week"] <= thru_week]
    rec_pts = (d["pts"] - d["pts_std"]).sum() / max(d["receptions"].sum(), 1)
    g = d.groupby(["opp", "game_id"]).agg(car=("carries", "sum"), ryd=("rushing_yards", "sum"),
                                         rtd=("rushing_tds", "sum"), tgt=("targets", "sum"), rec=("receptions", "sum"),
                                         reyd=("receiving_yards", "sum"), retd=("receiving_tds", "sum"),
                                         pts=("pts", "sum")).reset_index()
    g["rush_pts"] = 0.1 * g["ryd"] + 6 * g["rtd"]
    g["rec_pts"] = rec_pts * g["rec"] + 0.1 * g["reyd"] + 6 * g["retd"]
    t = g.groupby("opp").agg(**{"Games": ("game_id", "size"), "Carries": ("car", "mean"), "Rush yds": ("ryd", "mean"),
                                "Rush TDs": ("rtd", "sum"), "Rush pts": ("rush_pts", "mean"), "Targets": ("tgt", "mean"),
                                "Catches": ("rec", "mean"), "Rec yds": ("reyd", "mean"), "Rec TDs": ("retd", "sum"),
                                "Rec pts": ("rec_pts", "mean"), "Total pts": ("pts", "mean")})
    t.insert(3, "YPC", g.groupby("opp")["ryd"].sum() / g.groupby("opp")["car"].sum().replace(0, np.nan))
    for c in ("Rush pts", "Rec pts", "Total pts"):
        t[c.replace(" pts", " rank")] = t[c].rank(method="min").astype(int)
    t.index.name = "Defense"
    return t


# ---------------------------------------------------------------- injuries

def injury_history(reports: pd.DataFrame, pid: str) -> pd.DataFrame:
    r = reports[(reports["gsis_id"] == pid) & (reports["game_type"] == "REG")]
    if r.empty:
        return pd.DataFrame()
    return (r.sort_values("week")[["week", "practice_primary_injury", "practice_status", "report_status"]]
            .rename(columns={"week": "Week", "practice_primary_injury": "Injury", "practice_status": "Practice",
                             "report_status": "Game status"}).fillna("–"))


# ---------------------------------------------------------------- summary

def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def findings(position: str, summary: pd.DataFrame, bb: pd.DataFrame, script: pd.DataFrame | None,
             quarters: pd.DataFrame | None, check: pd.DataFrame | None, recent: int = RECENT) -> list[str]:
    """Plain-language takeaways from the tables above, most useful first."""
    out = []
    if not summary.empty:
        s = summary.set_index("Measure")
        key = "Carry share" if position == "RB" and s.loc["Carry share", "Earlier"] > 0.15 else "Target share"
        if position != "QB":
            e, l = s.loc[key, "Earlier"], s.loc[key, f"Last {recent}"]
            trend = "growing" if l - e >= 0.04 else ("shrinking" if e - l >= 0.04 else "steady")
            out.append(f"**Role is {trend}:** {key.lower()} {_pct(e)} → {_pct(l)} over his last {recent} games "
                       f"(snaps {_pct(s.loc['Snap %', 'Earlier'])} → {_pct(s.loc['Snap %', f'Last {recent}'])}).")
    if not bb.empty:
        n = bb.attrs["n"]
        top = bb[bb["Gap"].abs() >= 0.8].head(3)
        snap = bb[bb["key"] == "snap"]
        fmt = lambda r, c: _pct(r[c]) if r["key"] in ("snap", "tgt_share") else f"{r[c]:.1f}"
        parts = [f"{r['Factor'].lower()} ({fmt(r, f'Best {n} games')} vs {fmt(r, f'Worst {n} games')})"
                 for _, r in top.iterrows()]
        if parts:
            out.append(f"**Big weeks vs bad weeks** ({bb.attrs['boom_pts']:.1f} vs {bb.attrs['bust_pts']:.1f} pts): "
                       f"biggest differences are {', '.join(parts)}.")
        if not snap.empty and abs(snap["Gap"].iloc[0]) < 0.5:
            out.append("**He plays the same amount either way:** the swing comes from how often the ball finds him, "
                       "not from playing time.")
        td = bb[bb["key"] == "tds"]
        if not td.empty and td.index[0] == 0:
            out.append("**Touchdown-dependent:** touchdowns separate his big and bad weeks more than anything else.")
    if script is not None and not script.empty and position != "QB":
        col = "Carry share" if position == "RB" and script["Carry share"].mean() > script["Target share"].mean() else "Target share"
        tr, ld = script.loc["Trailing by 8+", col], script.loc["Leading by 8+", col]
        if pd.notna(tr) and pd.notna(ld) and abs(tr - ld) >= 0.05:
            better = "trailing" if tr > ld else "leading"
            out.append(f"**Game script matters:** his {col.lower()} is {_pct(tr)} when trailing by 8+ and {_pct(ld)} "
                       f"when leading by 8+, so he's better when his team is {better}.")
    if quarters is not None and not quarters.empty and quarters["Total"].sum() > 0:
        share = quarters[QUARTERS].sum() / quarters["Total"].sum()
        q = share.idxmax()
        if share.max() >= 0.33:
            out.append(f"**{_pct(share.max())} of his points come in {q}.**")
    if check is not None and not check.empty:
        shaky = check[check["Trust"] != "Solid"]
        for _, r in shaky.iterrows():
            out.append(f"**Opponent split '{r['Value']}' is shaky** ({r['Trust'][len('Shaky: '):]}): "
                       f"avg {r['Avg pts']:.1f}, median {r['Median pts']:.1f}.")
    return out
