"""Sleeper's weekly projections (public API, no login), 2018 on, cached to data/extra/sleeper_proj.parquet.

One request per season, week and position: https://api.sleeper.app/projections/nfl/{season}/{week}
?season_type=regular&position[]=QB (also RB, WR, TE, K, DEF). Each row keeps Sleeper's projected PPR / Half PPR /
Standard points, its projected stat line as JSON, the record's `date` and `last_modified` (for the revision check),
and the nflverse player id via ffverse's id map (DEF rows: the team).

Run from the project root (background):  .venv/bin/python -m experiments.sleeper_proj
"""
import json
import time

import pandas as pd
import requests

from fantasy import model
from fantasy.data import CACHE_DIR

OUT = CACHE_DIR / "extra" / "sleeper_proj.parquet"
URL = "https://api.sleeper.app/projections/nfl/{season}/{week}"
POSITIONS = ["QB", "RB", "WR", "TE", "K", "DEF"]
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX", "WSH": "WAS", "LAR": "LA"}


def fetch(season: int, week: int, pos: str) -> list[dict]:
    for attempt in range(4):
        try:
            r = requests.get(URL.format(season=season, week=week),
                             params={"season_type": "regular", "position[]": pos}, timeout=30)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(2 ** attempt)
    print(f"  {season} wk{week} {pos}: failed", flush=True)
    return []


def main():
    cur = model.current_season()
    rows = []
    for s in range(2018, cur + 1):
        for w in range(1, 19):
            for pos in POSITIONS:
                for d in fetch(s, w, pos):
                    st = d.get("stats") or {}
                    if "pts_ppr" not in st:
                        continue
                    rows.append({"season": s, "week": w, "position": "DST" if pos == "DEF" else pos,
                                 "sleeper_id": str(d.get("player_id")), "team": TEAM_FIX.get(d.get("team"), d.get("team")),
                                 "sl_ppr": st.get("pts_ppr"), "sl_half": st.get("pts_half_ppr"), "sl_std": st.get("pts_std"),
                                 "sl_stats": json.dumps(st), "date": d.get("date"), "last_modified": d.get("last_modified")})
                time.sleep(0.15)
            print(f"{s} week {w}: {len(rows):,} rows so far", flush=True)
    df = pd.DataFrame(rows)
    ids = pd.read_parquet(CACHE_DIR / "extra" / "ff_playerids_full.parquet")[["sleeper_id", "gsis_id"]].dropna()
    ids["sleeper_id"] = ids["sleeper_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["player_id"] = df["sleeper_id"].map(ids.drop_duplicates("sleeper_id").set_index("sleeper_id")["gsis_id"])
    dst = df["position"] == "DST"
    df.loc[dst, "player_id"] = df.loc[dst, "sleeper_id"].replace(TEAM_FIX)  # D/ST ids are team abbreviations
    df.to_parquet(OUT)
    print(f"saved {len(df):,} rows; mapped to nflverse ids: {df['player_id'].notna().mean():.1%}", flush=True)


if __name__ == "__main__":
    main()
