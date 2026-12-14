"""Sleeper's weekly fantasy projections, from Sleeper's public API (no login), as a model input from 2018 on.

One request per season, week and position: https://api.sleeper.app/projections/nfl/{season}/{week}
?season_type=regular&position[]=QB (also RB, WR, TE, K, DEF). Each record carries Sleeper's projected PPR, Half PPR
and Standard points, so no conversion is needed (ESPN's has to be converted by projected receptions).

Cached as data/sleeper_proj_{season}.parquet. The current season re-downloads every 6 hours, and the model re-fetches
the upcoming week live each time it projects (model_inputs), like ESPN's projection.

Players are matched to nflverse ids with ffverse's id map (Sleeper id -> GSIS id), then by name and position for
anyone the map doesn't have yet (often rookies); D/STs by team.

Why it's an input: averaging experts beats any one of them. Added to E3 (trees and GRU), Sleeper's projection was worth
+0.19 start/sit points (SE 0.05) on 2019-2023, ahead in every season. Its archive passed the same checks as ESPN's
(no revision after kickoff). See docs/MODEL_GUIDE.md section 11.

Run from the project root:
  .venv/bin/python -m fantasy.sleeper_proj 2018 2019 ...   # download (cached seasons are skipped)
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import requests
import nflreadpy as nfl

from . import data
from .data import CACHE_DIR, DST

URL = "https://api.sleeper.app/projections/nfl/{season}/{week}"
POSITIONS = ["QB", "RB", "WR", "TE", "K", "DEF"]
FIRST_SEASON = 2018
MAX_WEEK = 18
MAX_AGE_S = 6 * 3600
POINTS = {"PPR": "pts_ppr", "Half PPR": "pts_half_ppr", "Standard": "pts_std"}
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX", "WSH": "WAS", "LAR": "LA"}
COLS = ["season", "week", "sleeper_id", "name", "position", "team", "pts_ppr", "pts_half_ppr", "pts_std", "stats",
        "fetched"]


def _path(season: int):
    return CACHE_DIR / f"sleeper_proj_{season}.parquet"


def fetch_week(season: int, week: int, session: requests.Session | None = None) -> pd.DataFrame:
    get = (session or requests).get
    fetched = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    rows = []
    for pos in POSITIONS:
        for attempt in range(4):
            try:
                r = get(URL.format(season=season, week=week), params={"season_type": "regular", "position[]": pos},
                        timeout=30)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        for d in r.json() or []:
            st = d.get("stats") or {}
            if "pts_ppr" not in st:
                continue
            p = d.get("player") or {}
            rows.append({"season": season, "week": week, "sleeper_id": str(d.get("player_id")),
                         "name": f"{p.get('first_name', '')} {p.get('last_name', '')}".strip(),
                         "position": DST if pos == "DEF" else pos, "team": TEAM_FIX.get(d.get("team"), d.get("team")),
                         "pts_ppr": st.get("pts_ppr"), "pts_half_ppr": st.get("pts_half_ppr"),
                         "pts_std": st.get("pts_std"), "stats": json.dumps(st, sort_keys=True), "fetched": fetched})
    return pd.DataFrame(rows, columns=COLS)


def fetch_season(season: int, weeks=range(1, MAX_WEEK + 1), pause: float = 0.2, progress=print) -> pd.DataFrame:
    frames = []
    with requests.Session() as s:
        for w in weeks:
            df = fetch_week(season, w, s)
            progress(f"{season} week {w}: {len(df)} Sleeper projections")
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
                    print(f"Sleeper projections for {season} unavailable: {e}")
                    continue
                print(f"Sleeper projections for {season}: using cached copy ({e})")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)


def _id_map() -> pd.Series:
    ids = data._cached("ff_playerids_pfr", 0, lambda: nfl.load_ff_playerids(), True)[["sleeper_id", "gsis_id"]].dropna()
    ids["sleeper_id"] = ids["sleeper_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    return ids.drop_duplicates("sleeper_id").set_index("sleeper_id")["gsis_id"]


def to_nflverse(sl: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Sleeper rows with nflverse player_ids: id map, then name + position; D/STs by team. Unmapped rows dropped."""
    from .roles import _norm
    sl = sl.copy()
    sl["player_id"] = sl["sleeper_id"].map(_id_map())
    dst = sl["position"] == DST
    sl.loc[dst, "player_id"] = "DST-" + sl.loc[dst, "team"].astype(str)
    players = feat.drop_duplicates("player_id", keep="last")
    known = set(players["player_id"])
    by_name = {(_norm(n), str(p)): pid for pid, n, p in zip(players["player_id"], players["player"], players["position"])}
    miss = (sl["player_id"].isna() | ~sl["player_id"].isin(known)) & ~dst
    sl.loc[miss, "player_id"] = [by_name.get((_norm(n), p), pid) for n, p, pid in
                                 sl.loc[miss, ["name", "position", "player_id"]].itertuples(index=False)]
    return sl.dropna(subset=["player_id"]).drop_duplicates(["player_id", "season", "week"])


def model_inputs(feat: pd.DataFrame, scoring: str, current_season: int, live_week: tuple[int, int] | None = None,
                 sl: pd.DataFrame | None = None) -> pd.DataFrame:
    """`feat` plus sl_proj (Sleeper's projection in this scoring) and sl_diff (sl_proj - base).

    live_week = (season, week) re-fetches that week now. Missing projections stay NaN (the model was trained with
    NaN before 2018 and for players Sleeper doesn't list). feat.attrs["sleeper_live"] records whether the live fetch
    worked; other attrs are kept."""
    attrs = dict(feat.attrs)
    feat = feat.drop(columns=["sl_proj", "sl_diff"], errors="ignore")
    if sl is None:
        seasons = [int(s) for s in sorted(feat["season"].unique()) if s >= FIRST_SEASON]
        sl = load(seasons, current_season=current_season)
    live_ok = None
    if live_week is not None:
        try:
            wk = fetch_week(*live_week)
            sl = pd.concat([sl[~((sl["season"] == live_week[0]) & (sl["week"] == live_week[1]))], wk], ignore_index=True)
            live_ok = True
        except requests.RequestException as e:
            print(f"Sleeper live projections unavailable ({e}); using the cached ones")
            live_ok = False
    col = POINTS[scoring]
    sl = sl.dropna(subset=[col]) if col in sl else sl.iloc[:0]
    if sl.empty:
        out = feat.assign(sl_proj=np.nan)
    else:
        mapped = to_nflverse(sl, feat)[["player_id", "season", "week", col]].rename(columns={col: "sl_proj"})
        out = feat.merge(mapped, on=["player_id", "season", "week"], how="left")
        out.index = feat.index
    out["sl_diff"] = out["sl_proj"] - out["base"]
    out.attrs.update(attrs)
    out.attrs["sleeper_live"] = live_ok
    return out


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:] if a.isdigit()]:
        load([s], refresh="--refresh" in sys.argv, progress=print)
