"""ESPN fantasy league rosters, mapped onto nflverse player IDs."""

import json
import re
import time

import nflreadpy as nfl
import pandas as pd
import requests

from .data import CACHE_DIR, DST

API = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leagues/{league}"
FREE_AGENT = "FA"
ID_MAP_MAX_AGE_S = 24 * 3600

# ESPN proTeamId -> nflverse team abbreviation
PRO_TEAMS = {1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET", 9: "GB", 10: "TEN",
             11: "IND", 12: "KC", 13: "LV", 14: "LA", 15: "MIA", 16: "MIN", 17: "NE", 18: "NO", 19: "NYG", 20: "NYJ",
             21: "PHI", 22: "ARI", 23: "PIT", 24: "LAC", 25: "SF", 26: "SEA", 27: "TB", 28: "WAS", 29: "CAR",
             30: "JAX", 33: "BAL", 34: "HOU"}
POSITIONS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: DST}
# ESPN lineupSlotId -> slot name. Starting slots are listed in the order a lineup is filled.
SLOTS = {0: "QB", 2: "RB", 4: "WR", 6: "TE", 17: "K", 16: "D/ST", 3: "RB/WR", 5: "WR/TE", 23: "FLEX", 7: "OP",
         20: "Bench", 21: "IR"}
BENCH_SLOTS = {"Bench", "IR"}


OWNER_COLS = ["team_id", "fantasy_team", "abbrev", "mine", "slot", "injury"]


class LeagueError(Exception):
    pass


def fetch_league(league_id: str, season: int, espn_s2: str = "", swid: str = "") -> dict:
    cookies = {k: v for k, v in {"espn_s2": espn_s2.strip(), "SWID": swid.strip()}.items() if v}
    if any(not v.isascii() for v in cookies.values()):
        raise LeagueError("A cookie contains non-ASCII characters (often a “…” from a truncated copy). "
                          "Copy the full value again.")
    try:
        r = requests.get(API.format(season=season, league=league_id.strip()),
                         params=[("view", "mTeam"), ("view", "mRoster"), ("view", "mSettings"), ("view", "mMatchup")],
                         cookies=cookies, timeout=20)
    except requests.RequestException as e:
        raise LeagueError(f"Couldn't reach ESPN: {e}") from e
    if r.status_code in (401, 403):
        raise LeagueError("ESPN says you're not authorized to view this league. For a private league, "
                          "check that espn_s2 and SWID are complete and current.")
    if r.status_code == 404:
        raise LeagueError(f"No ESPN league {league_id} for {season}.")
    if not r.ok:
        raise LeagueError(f"ESPN returned HTTP {r.status_code}.")
    return r.json()


def player_statuses(league_id: str, season: int, espn_s2: str = "", swid: str = "") -> pd.DataFrame:
    """ESPN's current injury status for every player in the league's player pool, free agents included.

    ESPN flips players to OUT once inactives are announced (90 minutes before kickoff), which the NFL's weekly
    injury report doesn't, so this catches a Questionable starter who ends up sitting.
    """
    cookies = {k: v for k, v in {"espn_s2": espn_s2.strip(), "SWID": swid.strip()}.items() if v}
    flt = {"players": {"filterSlotIds": {"value": [0, 2, 4, 6, 16, 17]}, "limit": 2000,
                       "sortPercOwned": {"sortAsc": False, "sortPriority": 1}}}
    try:
        r = requests.get(API.format(season=season, league=league_id.strip()), params={"view": "kona_player_info"},
                         headers={"X-Fantasy-Filter": json.dumps(flt)}, cookies=cookies, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        raise LeagueError(f"Couldn't load ESPN player statuses: {e}") from e
    rows = []
    for e in r.json().get("players", []):
        p = e.get("player", {})
        rows.append({"espn_id": p.get("id"), "name": p.get("fullName", ""),
                     "position": POSITIONS.get(p.get("defaultPositionId")), "nfl_team": PRO_TEAMS.get(p.get("proTeamId")),
                     "injury": p.get("injuryStatus") or "ACTIVE"})
    return pd.DataFrame(rows, columns=["espn_id", "name", "position", "nfl_team", "injury"])


def _team_name(t: dict) -> str:
    return t.get("name") or f"{t.get('location', '')} {t.get('nickname', '')}".strip() or t.get("abbrev", f"Team {t['id']}")


def rosters(league: dict, swid: str = "") -> pd.DataFrame:
    """One row per rostered player: fantasy team, slot, and the player's ESPN identity."""
    swid = swid.strip().upper()
    rows = []
    for t in league.get("teams", []):
        mine = bool(swid) and swid in {o.upper() for o in t.get("owners", [])}
        for e in t.get("roster", {}).get("entries", []):
            p = e.get("playerPoolEntry", {}).get("player", {})
            rows.append({
                "espn_id": e.get("playerId", p.get("id")),
                "team_id": t["id"],
                "name": p.get("fullName", ""),
                "position": POSITIONS.get(p.get("defaultPositionId")),
                "nfl_team": PRO_TEAMS.get(p.get("proTeamId")),
                "fantasy_team": _team_name(t),
                "abbrev": t.get("abbrev", ""),
                "mine": mine,
                "slot": SLOTS.get(e.get("lineupSlotId"), "Bench"),
                "injury": p.get("injuryStatus", "ACTIVE"),
            })
    return pd.DataFrame(rows, columns=["espn_id", "team_id", "name", "position", "nfl_team", "fantasy_team", "abbrev",
                                       "mine", "slot", "injury"])


def teams(league: dict, swid: str = "") -> pd.DataFrame:
    """One row per fantasy team with record, points and this week's opponent."""
    swid = swid.strip().upper()
    period = league.get("status", {}).get("currentMatchupPeriod")
    opp = {}
    for m in league.get("schedule", []):
        if m.get("matchupPeriodId") == period and "home" in m and "away" in m:
            opp[m["home"]["teamId"]], opp[m["away"]["teamId"]] = m["away"]["teamId"], m["home"]["teamId"]
    rows = []
    for t in league.get("teams", []):
        rec = t.get("record", {}).get("overall", {})
        rows.append({"team_id": t["id"], "Team": _team_name(t), "abbrev": t.get("abbrev", ""),
                     "mine": bool(swid) and swid in {o.upper() for o in t.get("owners", [])},
                     "W": rec.get("wins", 0), "L": rec.get("losses", 0), "T": rec.get("ties", 0),
                     "PF": rec.get("pointsFor", 0.0), "PA": rec.get("pointsAgainst", 0.0),
                     "Seed": t.get("playoffSeed"), "opp_id": opp.get(t["id"])})
    return pd.DataFrame(rows).set_index("team_id") if rows else pd.DataFrame()


def lineup_slots(league: dict) -> dict[str, int]:
    """Starting slots and how many of each, in fill order (dedicated positions before flex spots)."""
    counts = league.get("settings", {}).get("rosterSettings", {}).get("lineupSlotCounts", {})
    counts = {int(k): v for k, v in counts.items()}
    return {name: counts[sid] for sid, name in SLOTS.items() if name not in BENCH_SLOTS and counts.get(sid)}


def reception_points(league: dict) -> float | None:
    for item in league.get("settings", {}).get("scoringSettings", {}).get("scoringItems", []):
        if item.get("statId") == 53:
            return item.get("points")
    return None


def league_name(league: dict) -> str:
    return league.get("settings", {}).get("name", "ESPN league")


def _id_map() -> pd.DataFrame:
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / "ff_playerids.parquet"
    if path.exists() and time.time() - path.stat().st_mtime < ID_MAP_MAX_AGE_S:
        return pd.read_parquet(path)
    ids = nfl.load_ff_playerids().to_pandas()[["espn_id", "gsis_id"]].dropna()
    ids["espn_id"] = ids["espn_id"].astype("int64")
    ids = ids.drop_duplicates("espn_id")
    ids.to_parquet(path)
    return ids


def _norm(name: str) -> str:
    name = re.sub(r"[^a-z ]", "", str(name).lower())
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", name).replace(" ", "")


def ownership(roster: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Map rostered ESPN players onto nflverse player_ids.

    `players` is indexed by player_id with `player`, `position` columns. Matches by ESPN→GSIS ID first, then by
    normalized name + position; D/STs match by NFL team.
    """
    if roster.empty:
        return pd.DataFrame(columns=OWNER_COLS)
    return map_ids(roster, players)[OWNER_COLS]


def map_ids(roster: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Add nflverse player_ids to ESPN rows (espn_id, name, position, nfl_team) and index by them."""
    r = roster.copy()
    ids = _id_map().set_index("espn_id")["gsis_id"]
    r["player_id"] = r["espn_id"].map(ids)
    dst = r["position"] == DST
    r.loc[dst, "player_id"] = "DST-" + r.loc[dst, "nfl_team"].astype(str)
    by_name = {(_norm(n), pos): pid for pid, n, pos in zip(players.index, players["player"], players["position"])}
    missing = r["player_id"].isna() | ~r["player_id"].isin(players.index)
    r.loc[missing & ~dst, "player_id"] = [by_name.get((_norm(n), pos), pid) for n, pos, pid in
                                          r.loc[missing & ~dst, ["name", "position", "player_id"]].itertuples(index=False)]
    return r.dropna(subset=["player_id"]).drop_duplicates("player_id").set_index("player_id")
