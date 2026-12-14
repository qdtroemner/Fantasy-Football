"""Caveat 1, live: does ESPN change a week's stored projections after the games are played?

data/espn_live/ holds ESPN projections fetched at a known time (the first one on Sunday night of 2026 week 14,
before Monday night's kickoff). This re-fetches the same week now and compares player by player, split by
whether each player's game had kicked off at the first fetch.

Run from the project root after the week's last game:
  .venv/bin/python -m experiments.espn_live_check 14
"""
import sys

import pandas as pd

from fantasy import data, espn_proj, tracking
from fantasy.data import CACHE_DIR

LIVE = CACHE_DIR / "espn_live"


def main(week: int, season: int = 2026):
    first = sorted(LIVE.glob(f"{season}_w{week:02d}_*.parquet"))[0]
    old = pd.read_parquet(first)
    fetched = pd.Timestamp(old["fetched"].iloc[0])
    new = espn_proj.fetch_week(season, week)
    kick = tracking.kickoffs(season)
    sch = data.load_schedule(season, season)
    sch = sch[sch["week"] == week]
    team_kick = {}
    for _, g in sch.iterrows():
        for t in (g["home_team"], g["away_team"]):
            team_kick[t] = kick[g["game_id"]]
    m = old.merge(new, on="espn_id", suffixes=("_old", "_new"))
    m["kickoff"] = m["nfl_team_old"].map(team_kick)
    m["played_at_first_fetch"] = m["kickoff"] < fetched
    m["diff"] = (m["espn_proj_new"] - m["espn_proj_old"]).abs()
    out = m.groupby("played_at_first_fetch").agg(players=("diff", "size"), changed=("diff", lambda d: int((d > 0.01).sum())),
                                                  mean_abs_change=("diff", "mean"))
    print(f"first fetch {fetched}, second fetch now; week {week}")
    print(out.to_string())
    pre = m[~m["played_at_first_fetch"] & (m["diff"] > 0.01)]
    if len(pre):
        print("\nProjections that changed for games not yet played at the first fetch:")
        print(pre[["name_old", "nfl_team_old", "espn_proj_old", "espn_proj_new", "espn_actual_new"]].to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 14)
