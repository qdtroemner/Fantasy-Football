"""Fantasy roster analysis: simple projections, best lineups and free-agent upgrades."""

import numpy as np
import pandas as pd

from . import analysis as an
from .data import DST

# Which player positions can fill each ESPN starting slot.
SLOT_ELIGIBLE = {"QB": {"QB"}, "RB": {"RB"}, "WR": {"WR"}, "TE": {"TE"}, "K": {"K"}, "D/ST": {DST},
                 "RB/WR": {"RB", "WR"}, "WR/TE": {"WR", "TE"}, "FLEX": {"RB", "WR", "TE"},
                 "OP": {"QB", "RB", "WR", "TE"}}
UNAVAILABLE = {"OUT", "INJURY_RESERVE", "SUSPENSION", "DOUBTFUL"}
RECENT_GAMES = 3
MATCHUP_CLIP = (0.8, 1.2)


def projections(cur: pd.DataFrame, nxt: pd.DataFrame) -> pd.DataFrame:
    """One row per player this season: form, consistency, next game and a rough projection.

    Value = (season avg + last-3 avg) / 2, ignoring matchups and byes. Projection = Value scaled by how many points the next opponent allows to the
    position relative to the league average (clipped to ±20%). 0 on a bye.
    """
    if cur.empty:
        return pd.DataFrame()
    cur = cur.sort_values("week")
    g = cur.groupby("player_id")["pts"]
    vol = an.volatility(cur)
    out = vol[["Player", "Pos", "Team", "Games", "Avg pts", "Avg finish", "Top-12 %", "Bust %", "Avg rank jump"]].copy()
    out["Last 3"] = g.apply(lambda s: s.tail(RECENT_GAMES).mean())
    out["Floor"] = g.apply(lambda s: s.tail(4).mean() - s.tail(4).std(ddof=0) if len(s) >= 4 else np.nan)
    out["Total"] = g.sum()
    out["Pos rank"] = out.groupby("Pos")["Total"].rank(ascending=False, method="min")

    ranks = an.defense_ranks(cur, "pts", as_of_week=False).set_index(["defense", "position"])
    league_avg = ranks.groupby("position")["allowed_pg"].mean()
    this_week = int(nxt["week"].min()) if not nxt.empty else None
    game = nxt.reindex(out["Team"].values)
    game.index = out.index
    bye = game["week"].isna() | (game["week"] != this_week)
    out["Opp"] = np.where(bye, "BYE", np.where(game["venue"] == "Away", "@" + game["opp"].astype(str),
                                                 "vs " + game["opp"].astype(str)))
    keys = list(zip(game["opp"], out["Pos"]))
    out["Opp rank"] = [ranks["opp_rank"].get(k, np.nan) for k in keys]
    allowed = pd.Series([ranks["allowed_pg"].get(k, np.nan) for k in keys], index=out.index)
    factor = (allowed / out["Pos"].map(league_avg)).clip(*MATCHUP_CLIP).fillna(1.0)
    out["Matchup"] = out["Opp rank"].map(lambda r: an._tier(r).split(" ")[0] if pd.notna(r) else "")
    out["Value"] = (out["Avg pts"] + out["Last 3"]) / 2
    out["Proj"] = (out["Value"] * factor).where(~bye, 0.0)
    return out.drop(columns="Total")


def best_lineup(pool: pd.DataFrame, slots: dict[str, int], fixed: pd.Series | None = None,
                locked: pd.Index | None = None) -> pd.DataFrame:
    """Fill starting slots greedily by projection: dedicated positions first, then flex spots.

    `pool` is indexed by player_id with Pos and Proj. `fixed` maps locked starters (game already started) to the
    slot they're in, which they keep; `locked` players can't be moved, so locked bench players stay benched.
    Returns one row per filled slot.
    """
    counts = dict(slots)
    rows = []
    for pid, slot in (fixed if fixed is not None else pd.Series(dtype=str)).items():
        if counts.get(slot, 0) > 0:
            rows.append({"Slot": slot, "player_id": pid})
            counts[slot] -= 1
    out = pool.index.intersection(locked if locked is not None else pd.Index([]))
    left = pool.drop(out).sort_values("Proj", ascending=False)
    for slot, n in counts.items():
        for _ in range(n):
            fits = left[left["Pos"].isin(SLOT_ELIGIBLE.get(slot, set()))]
            if fits.empty:
                rows.append({"Slot": slot, "player_id": None})
                continue
            pid = fits.index[0]
            rows.append({"Slot": slot, "player_id": pid})
            left = left.drop(pid)
    return pd.DataFrame(rows)


def available(proj: pd.DataFrame, injury: pd.Series) -> pd.DataFrame:
    """Zero out projections for players ESPN lists as out, doubtful, on IR or suspended."""
    proj = proj.copy()
    proj.loc[injury.reindex(proj.index).isin(UNAVAILABLE).values, "Proj"] = 0.0
    return proj


def position_strength(lineups: dict[int, pd.DataFrame], proj: pd.DataFrame) -> pd.DataFrame:
    """Projected starter points per team and slot group, plus each team's rank (1 = best) in each."""
    rows = {}
    for team_id, lu in lineups.items():
        lu = lu.assign(Proj=lu["player_id"].map(proj["Proj"]).fillna(0.0))
        rows[team_id] = lu.groupby("Slot", sort=False)["Proj"].sum()
    pts = pd.DataFrame(rows).T.fillna(0.0)
    pts["Total"] = pts.sum(axis=1)
    return pts


def upgrades(proj: pd.DataFrame, mine: pd.Index, free_agents: pd.Index, per_pos: int = 3, by: str = "Value") -> pd.DataFrame:
    """Free agents who beat your weakest player at their position on `by`.

    by="Value" compares form (ignoring this week's matchup); by="Proj" compares this week's projection, where
    your players on a bye count as 0.
    """
    other = "Proj" if by == "Value" else "Value"
    rows = []
    for pos, grp in proj.loc[proj.index.intersection(mine)].groupby("Pos"):
        worst = grp[by].idxmin()
        fa = proj.loc[proj.index.intersection(free_agents)]
        fa = fa[(fa["Pos"] == pos) & (fa[by] > grp.loc[worst, by])].nlargest(per_pos, by)
        for pid, r in fa.iterrows():
            rows.append({"player_id": pid, "Player": r["Player"], "Pos": pos, "Team": r["Team"], "Opp": r["Opp"],
                         by: r[by], "Gain": r[by] - grp.loc[worst, by], "Replaces": grp.loc[worst, "Player"],
                         f"Their {by.lower()}": grp.loc[worst, by], other: r[other],
                         **({"Low": r["Low"], "High": r["High"]} if "Low" in proj.columns else {}),
                         **({"Role": r["Role"], "Status": r["Status"]} if "Role" in proj.columns else {}),
                         "Last 3": r["Last 3"], "Avg pts": r["Avg pts"],
                         **({"vs starter": r["vs starter"]} if "vs starter" in proj.columns else {}),
                         "Floor": r["Floor"], "Games": r["Games"]})
    out = pd.DataFrame(rows)
    return out.set_index("player_id").sort_values("Gain", ascending=False) if rows else out


# ---------------------------------------------------------------- trades
#
# A trade is judged by what it does to each team's best possible starting lineup, in points per week (rest-of-season
# form, i.e. Value). That captures "filling a gap": a third good RB adds nothing to a team that can only start two
# plus a flex, but the same RB replacing a weak starter adds the difference. Both teams can gain when each sends
# depth it can't start for a starter it lacks.

TRADE_POSITIONS = ["QB", "RB", "WR", "TE"]
LONG_TERM_OUT = {"INJURY_RESERVE", "SUSPENSION"}


def _slot_order(slots: dict[str, int]) -> list[set]:
    return [SLOT_ELIGIBLE.get(slot, set()) for slot, n in slots.items() for _ in range(n)]


def lineup_points(players: list[tuple[str, float]], slot_sets: list[set]) -> float:
    """Best lineup's total value, filled greedily (dedicated slots first, then flex). Fast pure-Python version of
    best_lineup for evaluating thousands of trades."""
    left = sorted(players, key=lambda p: -p[1])
    used = [False] * len(left)
    total = 0.0
    for eligible in slot_sets:
        for i, (pos, val) in enumerate(left):
            if not used[i] and pos in eligible:
                used[i] = True
                total += val
                break
    return total


def trade_values(proj: pd.DataFrame, injury: pd.Series) -> pd.Series:
    """Rest-of-season weekly value per player: Value, or 0 for players on IR or suspended."""
    v = proj["Value"].fillna(0.0).copy()
    v[injury.reindex(v.index).isin(LONG_TERM_OUT).to_numpy()] = 0.0
    return v


def _roster(ids, value: pd.Series, pos: pd.Series) -> list[tuple[str, float]]:
    return [(pos.get(p), float(value.get(p, 0.0))) for p in ids if p in pos.index]


def evaluate_trade(give: list, get: list, mine: pd.Index, theirs: pd.Index, value: pd.Series, pos: pd.Series,
                   slots: dict[str, int]) -> tuple[float, float]:
    """(my weekly gain, their weekly gain) in best-lineup points if I send `give` and receive `get`."""
    order = _slot_order(slots)
    my_after = [p for p in mine if p not in give] + list(get)
    their_after = [p for p in theirs if p not in get] + list(give)
    mine_gain = lineup_points(_roster(my_after, value, pos), order) - lineup_points(_roster(mine, value, pos), order)
    their_gain = lineup_points(_roster(their_after, value, pos), order) - lineup_points(_roster(theirs, value, pos), order)
    return mine_gain, their_gain


def suggest_trades(mine: pd.Index, theirs: pd.Index, value: pd.Series, pos: pd.Series, slots: dict[str, int],
                   max_players: int = 2, candidates: int = 10, unavailable: pd.Index | None = None) -> pd.DataFrame:
    """Every 1-for-1, 2-for-1, 1-for-2 and 2-for-2 swap among each side's top `candidates` QB/RB/WR/TE (by value,
    skipping unavailable players), with both teams' weekly lineup gain. Uneven trades assume the side receiving
    more players drops its least valuable one, which rarely touches the lineup."""
    from itertools import combinations
    order = _slot_order(slots)
    skip = set(unavailable) if unavailable is not None else set()

    def pool(ids):
        ok = [p for p in ids if pos.get(p) in TRADE_POSITIONS and p not in skip and value.get(p, 0) > 0]
        return sorted(ok, key=lambda p: -value[p])[:candidates]

    my_pool, their_pool = pool(mine), pool(theirs)
    my_base = lineup_points(_roster(mine, value, pos), order)
    their_base = lineup_points(_roster(theirs, value, pos), order)
    rows = []
    for n_give in range(1, max_players + 1):
        for n_get in range(1, max_players + 1):
            for give in combinations(my_pool, n_give):
                for get in combinations(their_pool, n_get):
                    my_after = [p for p in mine if p not in give] + list(get)
                    their_after = [p for p in theirs if p not in get] + list(give)
                    g_me = lineup_points(_roster(my_after, value, pos), order) - my_base
                    if g_me <= 0.05:
                        continue
                    g_them = lineup_points(_roster(their_after, value, pos), order) - their_base
                    rows.append({"give": give, "get": get, "You gain": g_me, "They gain": g_them})
    out = pd.DataFrame(rows, columns=["give", "get", "You gain", "They gain"])
    out["Fairness"] = out[["You gain", "They gain"]].min(axis=1).astype(float)
    return out


def slot_strength(ids: pd.Index, value: pd.Series, pos: pd.Series, slots: dict[str, int]) -> pd.Series:
    """Value of the best lineup by slot (RB = both RB slots together), for comparing teams' gaps."""
    pool = pd.DataFrame({"Pos": pos.reindex(ids), "Proj": value.reindex(ids).fillna(0.0)}).dropna(subset=["Pos"])
    lu = best_lineup(pool, slots)
    lu["Proj"] = lu["player_id"].map(pool["Proj"]).fillna(0.0)
    return lu.groupby("Slot", sort=False)["Proj"].sum()


# ---------------------------------------------------------------- position baselines

DEFAULT_SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "K": 1, "D/ST": 1, "FLEX": 1}  # ESPN standard
BASELINE_NAMES = {DST: "D/ST"}


def starter_baselines(log: pd.DataFrame, slots: dict[str, int] | None = None, n_teams: int = 10) -> pd.DataFrame:
    """Points per game of the average *starter* at each position in a league of this shape.

    Fills every team's starting slots from the whole player pool by points per game: dedicated slots first
    (8 teams x 1 QB = the top 8 QBs), then flex spots from whoever is left. So "starter" means what a typical
    fantasy team actually starts, and a 15-point QB can be below it while a 15-point WR is above it.
    Players need at least 40% of the most games anyone played (so a one-game fluke doesn't set the bar).
    Returns, per position: starters (how many), avg_starter, and replacement (average of the next 3: roughly
    the best a waiver pickup gives you).
    """
    slots = slots or DEFAULT_SLOTS
    g = log.groupby("player_id").agg(pos=("position", "last"), avg=("pts", "mean"), games=("pts", "size"))
    g = g[g["games"] >= max(1, round(0.4 * g["games"].max()))].sort_values("avg", ascending=False)
    taken: dict[str, list[float]] = {}
    left = g.copy()
    # Dedicated slots first, then flex-type slots, like a draft fills them
    for slot, n in sorted(slots.items(), key=lambda kv: len(SLOT_ELIGIBLE.get(kv[0], set())) > 1):
        eligible = SLOT_ELIGIBLE.get(slot, set())
        pick = left[left["pos"].isin(eligible)].head(n * n_teams)
        for pos, avg in zip(pick["pos"], pick["avg"]):
            taken.setdefault(pos, []).append(avg)
        left = left.drop(pick.index)
    rows = {}
    for pos, vals in taken.items():
        rest = left[left["pos"] == pos]["avg"].head(3)
        rows[pos] = {"starters": len(vals), "avg_starter": float(np.mean(vals)),
                     "replacement": float(rest.mean()) if len(rest) else np.nan}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Pos")


def baseline_caption(base: pd.DataFrame, n_teams: int) -> str:
    order = [p for p in ["QB", "RB", "WR", "TE", "K", DST] if p in base.index]
    parts = [f"{BASELINE_NAMES.get(p, p)} {base.loc[p, 'avg_starter']:.1f}" for p in order]
    article = "an" if n_teams in (8, 11, 18) else "a"
    return (f"vs starter = points per game minus the average starter at the position in {article} {n_teams}-team league "
            f"like yours ({', '.join(parts)} per game). + means better than a typical starter; − means you can "
            "probably find that production elsewhere.")
