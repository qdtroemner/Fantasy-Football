"""Build the full nflverse cache on this machine: everything the model and app need, plus full play-by-play
for every season (data/pbp_full_{season}.parquet) and the scouting subset (data/pbp_{season}.parquet).

Run from the project root:  .venv/bin/python -m experiments.build_cache
"""
import time

import nflreadpy as nfl

from fantasy import data, model, scouting

SEASONS = range(model.FIRST_SEASON, model.current_season() + 1)


def pbp_full(season: int, current: int):
    return data._cached("pbp_full", season, lambda: nfl.load_pbp([season]), season >= current)


if __name__ == "__main__":
    cur = model.current_season()
    t = time.time()
    feat = model.history_features("PPR", cur)  # stats, schedules, team stats, snaps, injuries, id map
    print(f"model features: {len(feat):,} rows, seasons {feat['season'].min()}-{feat['season'].max()} "
          f"({time.time() - t:.0f}s)", flush=True)
    for s in SEASONS:
        t = time.time()
        full = pbp_full(s, cur)
        path = data.CACHE_DIR / f"pbp_{s}.parquet"
        if not path.exists() or s >= cur:
            full[scouting.PBP_COLS].to_parquet(path)
        data._cached("rosters_weekly", s, lambda s=s: nfl.load_rosters_weekly([s]), s >= cur)
        print(f"{s}: pbp {len(full):,} plays x {full.shape[1]} cols ({time.time() - t:.0f}s)", flush=True)
