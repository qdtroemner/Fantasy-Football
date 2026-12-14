"""Who's the starter, who's hurt, and who's covering: role and availability features for the matchup model.

Built from nflverse snap counts (2013+) and weekly injury reports (Wed–Fri practice reports with a game status).

The key idea is a team's *position room* in each game (e.g. Seattle's running backs in week 7). Every player who
has played for the team recently has a "usual role" (their average share of the room's touches and their snap %
so far this season). Then, for this game:

  - vacated share:  usual roles of room-mates who are NOT playing (injured, inactive) -> work up for grabs
  - returning share: usual roles of room-mates who ARE playing but missed recent games -> the backup's recent
                     stats were earned while covering, and that work is about to go back
  - expected share:  my usual role / sum of usual roles of everyone playing -> my slice of the pie today
  - depth:           my rank in the room by usual role among those playing (1 = starter)

"Playing" for past games = appeared in the snap counts or box score. Inactives are announced 90 minutes before
kickoff, so this is known before a lineup locks. For next week's games it comes from the injury report and
roster status (Out, Doubtful, IR, suspended = not playing), which is what you'd know on Saturday.
"""

import re

import nflreadpy as nfl
import numpy as np
import pandas as pd

from . import data

SKILL = ["QB", "RB", "WR", "TE"]
FIRST_SNAP_SEASON = 2013
RECENT_TEAM_GAMES = 4   # a room-mate counts if they played in one of the team's last this-many games
RETURN_WINDOW = 3       # "returning" = missed some of the team's last this-many games
INJURY_LEVEL = {"Questionable": 1, "Doubtful": 2, "Out": 3}
NOT_PLAYING_REPORT = {"Doubtful", "Out"}
NOT_PLAYING_ROSTER = {"RES", "INA", "CUT", "RET", "SUS", "EXE", "DEV", "NWT", "TRC", "TRD", "TRT", "UFA"}

FEATURES = ["p_snap3", "p_snap_season", "exp_share", "depth", "vac_share", "vac_snap", "ret_share", "p_missed3",
            "inj_status", "inj_dnp"]
LABELS = {
    "p_snap3": "Snap %, last 3 games", "p_snap_season": "Snap % this season",
    "exp_share": "Expected share of position's touches (given who's playing)", "depth": "Depth (1 = starter)",
    "vac_share": "Teammates out: their usual touch share", "vac_snap": "Teammates out: their usual snap %",
    "ret_share": "Teammates returning from injury: their usual share", "p_missed3": "Own games missed, team's last 3",
    "inj_status": "Injury report (0 none, 1 Q, 2 D, 3 Out)", "inj_dnp": "Missed practice (final report)",
}


# ---------------------------------------------------------------- loading

def _norm(name: str) -> str:
    name = re.sub(r"[^a-z ]", "", str(name).lower())
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", name).replace(" ", "")


def load_snaps(seasons: list[int], current_season: int, log: pd.DataFrame) -> pd.DataFrame:
    """Offensive snap share per skill player per game, keyed by nflverse (GSIS) player_id."""
    frames = []
    for s in seasons:
        if s < FIRST_SNAP_SEASON:
            continue
        df = data._cached("snaps", s, lambda s=s: nfl.load_snap_counts([s]), s >= current_season)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["player_id", "game_id", "season", "week", "team", "position", "snap"])
    sc = pd.concat(frames, ignore_index=True)
    sc = sc[(sc["game_type"] == "REG") & sc["position"].isin(SKILL + ["FB"])].copy()
    sc["position"] = sc["position"].replace({"FB": "RB"})
    ids = data._cached("ff_playerids_pfr", 0, lambda: nfl.load_ff_playerids(), True)[["pfr_id", "gsis_id"]].dropna()
    sc["player_id"] = sc["pfr_player_id"].map(ids.drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"])
    # Fall back to name + team + season against the box-score log
    names = (log[log["position"].isin(SKILL)].assign(k=lambda d: d["player"].map(_norm) + "|" + d["team"] + "|"
                                                   + d["season"].astype(str))
             .drop_duplicates("k").set_index("k")["player_id"])
    miss = sc["player_id"].isna()
    keys = sc.loc[miss, "player"].map(_norm) + "|" + sc.loc[miss, "team"] + "|" + sc.loc[miss, "season"].astype(str)
    sc.loc[miss, "player_id"] = keys.map(names).to_numpy()
    sc = sc.dropna(subset=["player_id"]).rename(columns={"offense_pct": "snap"})
    return sc[["player_id", "game_id", "season", "week", "team", "position", "snap"]].drop_duplicates(["player_id", "game_id"])


def load_injuries(seasons: list[int], current_season: int) -> pd.DataFrame:
    """Final weekly injury report per player: game status level and whether they missed practice."""
    frames = [data._cached("injuries", s, lambda s=s: nfl.load_injuries([s]), s >= current_season)
              for s in seasons if s >= 2009]
    inj = pd.concat(frames, ignore_index=True)
    inj = inj[inj["game_type"] == "REG"].rename(columns={"gsis_id": "player_id"})
    out = pd.DataFrame({"player_id": inj["player_id"], "season": inj["season"], "week": inj["week"],
                        "report_status": inj["report_status"],
                        "inj_status": inj["report_status"].map(INJURY_LEVEL).fillna(0.0),
                        "inj_dnp": inj["practice_status"].fillna("").str.startswith("Did Not").astype(float)})
    return out.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season", "week"], keep="last")


def roster_status(season: int, current_season: int) -> pd.DataFrame:
    """Each player's latest weekly roster entry this season: status (ACT, RES = injured reserve, CUT, ...) and team.

    Per player, not just the newest week: a released player has no row after his CUT week (and teams on a bye are
    missing from that week), so reading only the newest week would miss that he's gone."""
    r = data._cached("rosters_weekly", season, lambda: nfl.load_rosters_weekly([season]), season >= current_season)
    r = r.dropna(subset=["gsis_id"]).sort_values("week").drop_duplicates("gsis_id", keep="last")
    return r.rename(columns={"gsis_id": "player_id"})[["player_id", "team", "status", "week"]]


# ---------------------------------------------------------------- zero games

def zero_games(log: pd.DataFrame, snaps: pd.DataFrame, current_season: int) -> pd.DataFrame:
    """Rows worth 0 points for games a player was on the field (in the snap counts) but recorded no stats.

    The box score only lists players who touched the ball, so without these a backup's quiet weeks vanish and
    their averages look better than what a fantasy manager actually got. Only players with a box-score game
    earlier this season or last season, so we don't add every special-teamer.
    """
    sk = log[log["position"].isin(SKILL)]
    have = set(zip(sk["player_id"], sk["game_id"]))
    first = sk.groupby(["player_id", "season"])["week"].min()
    cand = snaps[[(p, g) not in have for p, g in zip(snaps["player_id"], snaps["game_id"])]]
    if cand.empty:
        return pd.DataFrame()
    this = first.reindex(pd.MultiIndex.from_arrays([cand["player_id"], cand["season"]])).to_numpy()
    prev = first.reindex(pd.MultiIndex.from_arrays([cand["player_id"], cand["season"] - 1])).notna().to_numpy()
    cand = cand[(this < cand["week"].to_numpy()) | prev]
    info = sk.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last").set_index("player_id")
    rows = cand[["player_id", "game_id", "season", "week", "team"]].copy()
    rows["player"] = rows["player_id"].map(info["player"])
    rows["position"] = rows["player_id"].map(info["position"])
    rows["headshot_url"] = rows["player_id"].map(info["headshot_url"])
    rows["season_type"] = "REG"
    games = sk.drop_duplicates(["game_id", "team"]).set_index(["game_id", "team"])
    key = pd.MultiIndex.from_arrays([rows["game_id"], rows["team"]])
    rows["opp"] = games["opp"].reindex(key).to_numpy()
    rows["team_targets"] = games["team_targets"].reindex(key).to_numpy()
    rows = rows.dropna(subset=["opp"])
    num = [c for c in data.STAT_COLS + data.KICK_COLS if not c.endswith("_list")]
    for c in num + ["pts_std", "pts_ppr", "pts_half"]:
        rows[c] = 0.0
    out = []
    stats = pd.DataFrame(columns=["player_id", "player_display_name"])
    for s, part in rows.groupby("season"):
        out.append(data.add_game_context(part, data.load_schedule(int(s), current_season), stats))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------- features

def _expanding_mean(g, col: str, mask: str) -> pd.Series:
    """Shifted mean of col over rows where mask is true, within each group (earlier games only)."""
    num = g[col].transform(lambda s: s.shift(1).cumsum())
    den = g[mask].transform(lambda s: s.shift(1).cumsum())
    return num / den.replace(0, np.nan)


def role_features(log: pd.DataFrame, snaps: pd.DataFrame, injuries: pd.DataFrame,
                  upcoming_out: set[str] | None = None, upcoming_games: set[str] | None = None) -> pd.DataFrame:
    """Role and availability features for every skill-player row in `log`, keyed by (player_id, game_id).

    `log` may include placeholder rows for unplayed games (`upcoming_games`); for those, a player counts as
    playing unless they're in `upcoming_out` (from the injury report and roster status).
    """
    upcoming_games = upcoming_games or set()
    upcoming_out = upcoming_out or set()
    sk = log[log["position"].astype(str).isin(SKILL)][["player_id", "game_id", "season", "week", "team", "position",
                                                       "attempts", "carries", "targets"]].copy()
    sk["position"] = sk["position"].astype(str)
    future = sk["game_id"].isin(upcoming_games)
    played = sk[~future].copy()
    played["opp"] = np.where(played["position"] == "QB", played["attempts"] + played["carries"],
                             played["targets"] + played["carries"])
    room = played.groupby(["game_id", "team", "position"])["opp"].transform("sum")
    played["share"] = played["opp"] / room.replace(0, np.nan)
    played = played.merge(snaps[["player_id", "game_id", "snap"]], on=["player_id", "game_id"], how="left")
    played.loc[played["season"] < FIRST_SNAP_SEASON, "snap"] = np.nan

    # Grid: every player who has played for a team this season x every game that team plays this season
    team_games = pd.concat([played, sk[future]])[["team", "season", "week", "game_id"]].drop_duplicates(["team", "game_id"])
    members = played[["player_id", "team", "season", "position"]].drop_duplicates(["player_id", "team", "season"])
    fut_members = sk[future][["player_id", "team", "season", "position"]]
    members = pd.concat([members, fut_members]).drop_duplicates(["player_id", "team", "season"])
    grid = members.merge(team_games, on=["team", "season"])
    grid = grid.merge(played[["player_id", "game_id", "share", "snap"]], on=["player_id", "game_id"], how="left")
    grid["played"] = grid.set_index(["player_id", "game_id"]).index.isin(
        played.set_index(["player_id", "game_id"]).index).astype(float)
    is_future = grid["game_id"].isin(upcoming_games)
    placeholder = grid.set_index(["player_id", "game_id"]).index.isin(sk[future].set_index(["player_id", "game_id"]).index)
    grid.loc[is_future, "played"] = (placeholder[is_future.to_numpy()]
                                     & ~grid.loc[is_future, "player_id"].isin(upcoming_out)).astype(float)
    grid["share0"] = grid["share"].fillna(0) * (grid["played"] * (~is_future))
    grid["shared"] = (grid["played"] * (~is_future)).astype(float)
    grid["snap0"] = grid["snap"].fillna(0)
    grid["snapped"] = grid["snap"].notna().astype(float)
    grid = grid.sort_values(["player_id", "team", "season", "week"]).reset_index(drop=True)

    g = grid.groupby(["player_id", "team", "season"], sort=False)
    grid["w_share"] = _expanding_mean(g, "share0", "shared")
    grid["w_snap"] = _expanding_mean(g, "snap0", "snapped")
    # No games yet this season (e.g. back from an injury that cost the first month): use last season's role
    prev = played.groupby(["player_id", "season"]).agg(ps=("share", "mean"), pn=("snap", "mean")).reset_index()
    prev["season"] += 1
    grid = grid.merge(prev, on=["player_id", "season"], how="left")
    grid["w_share"] = grid["w_share"].fillna(grid["ps"])
    grid["w_snap"] = grid["w_snap"].fillna(grid["pn"])
    g = grid.groupby(["player_id", "team", "season"], sort=False)
    grid["p_missed3"] = g["played"].transform(lambda s: (1 - s.shift(1)).rolling(RETURN_WINDOW, min_periods=1).mean())
    grid["recent"] = g["played"].transform(lambda s: s.shift(1).rolling(RECENT_TEAM_GAMES, min_periods=1).max()).fillna(0)
    grid["cand"] = (grid["recent"] > 0) & grid["w_share"].notna()

    # Room totals per team-game-position
    c = grid["cand"]
    act = grid["played"] > 0
    grid["_out_share"] = np.where(c & ~act, grid["w_share"], 0.0)
    grid["_out_snap"] = np.where(c & ~act, grid["w_snap"].fillna(0), 0.0)
    # Returning doesn't require recent games: a starter back from a month on IR is exactly the case we want
    grid["_ret"] = np.where(act & grid["w_share"].notna(), grid["w_share"] * grid["p_missed3"].fillna(0), 0.0)
    grid["_act_share"] = np.where(act & grid["w_share"].notna(), grid["w_share"], 0.0)
    room = grid.groupby(["game_id", "team", "position"])
    grid["vac_share"] = room["_out_share"].transform("sum")
    grid["vac_snap"] = room["_out_snap"].transform("sum")
    grid["ret_share"] = room["_ret"].transform("sum") - grid["_ret"]
    grid["exp_share"] = grid["w_share"] / room["_act_share"].transform("sum").replace(0, np.nan)
    grid["depth"] = (grid.assign(_r=np.where(act, grid["w_share"], np.nan))
                     .groupby(["game_id", "team", "position"])["_r"].rank(ascending=False, method="min"))
    grid.loc[grid["season"] < FIRST_SNAP_SEASON, "vac_snap"] = np.nan

    out = sk[["player_id", "game_id", "season", "week"]].merge(
        grid[["player_id", "game_id", "vac_share", "vac_snap", "ret_share", "exp_share", "depth", "p_missed3"]],
        on=["player_id", "game_id"], how="left")

    # Own snap share history (across teams and seasons)
    own = sk[["player_id", "game_id", "season", "week"]].merge(snaps[["player_id", "game_id", "snap"]],
                                                              on=["player_id", "game_id"], how="left")
    own = own.sort_values(["player_id", "season", "week"])
    own["p_snap3"] = own.groupby("player_id")["snap"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    own["p_snap_season"] = own.groupby(["player_id", "season"])["snap"].transform(lambda s: s.shift(1).expanding().mean())
    out = out.merge(own[["player_id", "game_id", "p_snap3", "p_snap_season"]], on=["player_id", "game_id"], how="left")
    out = out.merge(injuries[["player_id", "season", "week", "inj_status", "inj_dnp"]],
                    on=["player_id", "season", "week"], how="left")
    out[["inj_status", "inj_dnp"]] = out[["inj_status", "inj_dnp"]].fillna(0.0)
    return out.drop(columns=["season", "week"]).drop_duplicates(["player_id", "game_id"])


ESPN_LABELS = {"OUT": "Out", "DOUBTFUL": "Doubtful", "QUESTIONABLE": "Questionable", "INJURY_RESERVE": "IR",
               "SUSPENSION": "SUS"}
ESPN_NOT_PLAYING = {"OUT", "DOUBTFUL", "INJURY_RESERVE", "SUSPENSION"}


def upcoming_out(injuries: pd.DataFrame, status: pd.DataFrame, season: int, week: int,
                 espn: pd.Series | None = None) -> tuple[set, pd.Series]:
    """Players not expected to play next week and a status label per player.

    Sources, freshest first: ESPN's live status if given (player_id -> ESPN injuryStatus; it switches to OUT when
    inactives are announced on game day), then the NFL's final weekly injury report (Out/Doubtful), then roster
    status (IR, suspended, released, practice squad).
    """
    rep = injuries[(injuries["season"] == season) & (injuries["week"] == week)].set_index("player_id")["report_status"]
    st = status.set_index("player_id")["status"]
    label = rep.dropna().combine_first(st[st.isin(NOT_PLAYING_ROSTER)].map(lambda s: "IR" if s == "RES" else s))
    out = set(rep[rep.isin(NOT_PLAYING_REPORT)].index) | set(st[st.isin(NOT_PLAYING_ROSTER)].index)
    if espn is not None and not espn.empty:
        out |= set(espn[espn.isin(ESPN_NOT_PLAYING)].index)
        label = espn.map(ESPN_LABELS).dropna().combine_first(label)
    return out, label
