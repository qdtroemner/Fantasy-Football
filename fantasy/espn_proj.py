"""ESPN's weekly fantasy projections (and actuals) for past weeks, from ESPN's public league-defaults API.

`leaguedefaults/3` is ESPN's default PPR scoring. Each player's `stats` list has one entry per
(seasonId, scoringPeriodId, statSourceId, statSplitTypeId): statSourceId 1 = projection, 0 = actual;
statSplitTypeId 1 = one week. `appliedTotal` is fantasy points; the raw stat lines are kept (as JSON) so other
scoring formats can be rescored later.

Cached as data/espn_proj_{season}.parquet, one row per (season, week, espn_id) that has a projection or an actual.
The current season re-downloads every 6 hours; the model also re-fetches the upcoming week live each time it
projects (model_inputs), so it sees ESPN's latest pre-kickoff number.

ESPN's projection is a model input from 2018 on (docs/MODEL_GUIDE.md section 11). For Half PPR and Standard it is
converted by taking off 0.5 or 1 point per projected reception.

Run from the project root:
  .venv/bin/python -m fantasy.espn_proj 2018 2019 ...   # download (cached seasons are skipped)
"""

import json
import sys
import time

import pandas as pd
import requests

import numpy as np

from .data import CACHE_DIR, REC_PTS
from .espn import POSITIONS, PRO_TEAMS

API = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leaguedefaults/3"
SLOT_FILTER = [0, 2, 4, 6, 16, 17]  # QB, RB, WR, TE, D/ST, K
MAX_WEEK = 18
FIRST_SEASON = 2018  # earliest season ESPN serves weekly projections for
MAX_AGE_S = 6 * 3600
RECEPTIONS = ["53", "41"]  # ESPN stat ids for receptions (projections use 53)
COLS = ["season", "week", "espn_id", "name", "position", "nfl_team", "espn_proj", "espn_actual", "proj_stats",
        "actual_stats", "fetched"]


def _path(season: int):
    return CACHE_DIR / f"espn_proj_{season}.parquet"


def fetch_week(season: int, week: int, session: requests.Session | None = None) -> pd.DataFrame:
    """Every player in ESPN's pool that week, with that week's projection and actual (NaN when missing)."""
    flt = {"players": {"filterSlotIds": {"value": SLOT_FILTER}, "limit": 5000,
                       "filterStatsForCurrentSeasonScoringPeriodId": {"value": [week]},
                       "sortPercOwned": {"sortAsc": False, "sortPriority": 1}}}
    get = (session or requests).get
    for attempt in range(4):
        try:
            r = get(API.format(season=season), params={"view": "kona_player_info", "scoringPeriodId": week},
                    headers={"X-Fantasy-Filter": json.dumps(flt)}, timeout=90)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    fetched = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    rows = []
    for e in r.json().get("players", []):
        p = e.get("player", {})
        row = {"season": season, "week": week, "espn_id": p.get("id"), "name": p.get("fullName", ""),
               "position": POSITIONS.get(p.get("defaultPositionId")), "nfl_team": PRO_TEAMS.get(p.get("proTeamId")),
               "espn_proj": float("nan"), "espn_actual": float("nan"), "proj_stats": None, "actual_stats": None,
               "fetched": fetched}
        for s in p.get("stats", []):
            if s.get("seasonId") != season or s.get("scoringPeriodId") != week or s.get("statSplitTypeId") != 1:
                continue
            kind = {1: "proj", 0: "actual"}.get(s.get("statSourceId"))
            if kind:
                row[f"espn_{kind}"] = s.get("appliedTotal")
                row[f"{kind}_stats"] = json.dumps(s.get("stats", {}), sort_keys=True)
        if row["espn_proj"] == row["espn_proj"] or row["espn_actual"] == row["espn_actual"]:  # either not NaN
            rows.append(row)
    return pd.DataFrame(rows, columns=COLS)


def fetch_season(season: int, weeks=range(1, MAX_WEEK + 1), pause: float = 0.5, progress=print) -> pd.DataFrame:
    frames = []
    with requests.Session() as s:
        for w in weeks:
            df = fetch_week(season, w, s)
            progress(f"{season} week {w}: {len(df)} players, {df['espn_proj'].notna().sum()} projections, "
                     f"{df['espn_actual'].notna().sum()} actuals")
            if not df.empty:
                frames.append(df)
            time.sleep(pause)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)


def load(seasons, refresh: bool = False, current_season: int | None = None, progress=None) -> pd.DataFrame:
    """Cached projections for the given seasons, downloading missing ones (and the current season when its cache is
    older than 6 hours). If a download fails, an older cached copy is used."""
    frames = []
    for season in seasons:
        path = _path(season)
        stale = (current_season is not None and season >= current_season and path.exists()
                 and time.time() - path.stat().st_mtime > MAX_AGE_S)
        if refresh or stale or not path.exists():
            try:
                CACHE_DIR.mkdir(exist_ok=True)
                fetch_season(season, progress=progress or (lambda *_: None)).to_parquet(path)
            except requests.RequestException as e:
                if not path.exists():
                    print(f"ESPN projections for {season} unavailable: {e}")
                    continue
                print(f"ESPN projections for {season}: using cached copy ({e})")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)


def _receptions(stats) -> float:
    if not isinstance(stats, str):
        return 0.0
    d = json.loads(stats)
    return next((float(d[k]) for k in RECEPTIONS if k in d), 0.0)


def model_inputs(feat: pd.DataFrame, scoring: str, current_season: int, live_week: tuple[int, int] | None = None,
                 espn: pd.DataFrame | None = None) -> pd.DataFrame:
    """`feat` plus espn_proj (ESPN's projection in this scoring) and espn_diff (espn_proj - base).

    live_week = (season, week) re-fetches that week now, for projecting games that haven't kicked off. Missing
    projections stay NaN; the model was trained with NaN before 2018, so it falls back gracefully.
    feat.attrs["espn_live"] records whether the live fetch worked."""
    feat = feat.drop(columns=["espn_proj", "espn_diff"], errors="ignore")
    if espn is None:
        seasons = [int(s) for s in sorted(feat["season"].unique()) if s >= FIRST_SEASON]
        espn = load(seasons, current_season=current_season)
    live_ok = None
    if live_week is not None:
        try:
            wk = fetch_week(*live_week)
            espn = pd.concat([espn[~((espn["season"] == live_week[0]) & (espn["week"] == live_week[1]))], wk],
                             ignore_index=True)
            live_ok = True
        except requests.RequestException as e:
            print(f"ESPN live projections unavailable ({e}); using the cached ones")
            live_ok = False
    espn = espn.dropna(subset=["espn_proj"])
    if espn.empty:
        out = feat.assign(espn_proj=np.nan)
    else:
        rec_off = 1.0 - REC_PTS[scoring]
        espn = espn.assign(espn_proj=espn["espn_proj"] - rec_off * espn["proj_stats"].map(_receptions))
        mapped = to_nflverse(espn, feat)[["player_id", "season", "week", "espn_proj"]]
        out = feat.merge(mapped, on=["player_id", "season", "week"], how="left")
        out.index = feat.index
    out["espn_diff"] = out["espn_proj"] - out["base"]
    out.attrs["espn_live"] = live_ok
    return out


def to_nflverse(espn: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """ESPN rows with nflverse player_ids, mapped the same way the app does (ESPN id -> GSIS id, then
    name + position; D/STs by team). Unmapped rows are dropped."""
    from .espn import map_ids
    players = (feat.drop_duplicates("player_id", keep="last").set_index("player_id")[["player", "position"]]
               .assign(position=lambda d: d["position"].astype(str)))
    parts = [map_ids(g, players).reset_index() for _, g in espn.groupby(["season", "week"])]
    if not parts:
        return pd.DataFrame(columns=["player_id", *espn.columns])
    return pd.concat(parts, ignore_index=True).drop_duplicates(["player_id", "season", "week"])


def attach(feat: pd.DataFrame, espn: pd.DataFrame) -> pd.DataFrame:
    """Add espn_proj / espn_actual to model rows by (player_id, season, week)."""
    mapped = to_nflverse(espn, feat)[["player_id", "season", "week", "espn_proj", "espn_actual"]]
    return feat.merge(mapped, on=["player_id", "season", "week"], how="left")


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:] if a.isdigit()]:
        load([s], refresh="--refresh" in sys.argv)
