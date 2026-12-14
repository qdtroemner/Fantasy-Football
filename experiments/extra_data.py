"""Download every nflverse dataset the model doesn't use yet into data/extra/, and report what each covers.

Also pulls the older seasons (1999-2011) of the sources the model already uses, to see how many more
player-games exist before the model's FIRST_SEASON (2012).

Run from the project root:  .venv/bin/python -m experiments.extra_data
"""
import time

import nflreadpy as nfl
import pandas as pd

from fantasy import model
from fantasy.data import CACHE_DIR

OUT = CACHE_DIR / "extra"
CUR = model.current_season()


def _get(name: str, loader, refresh: bool = False) -> pd.DataFrame:
    path = OUT / f"{name}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    t = time.time()
    try:
        df = loader().to_pandas()
    except Exception as e:  # a source missing some seasons shouldn't stop the rest
        print(f"{name}: FAILED ({type(e).__name__}: {str(e)[:150]})", flush=True)
        return pd.DataFrame()
    df.to_parquet(path)
    print(f"{name}: {len(df):,} rows x {df.shape[1]} cols ({time.time() - t:.0f}s)", flush=True)
    return df


def _seasons(first: int) -> list[int]:
    return list(range(first, CUR + 1))


SOURCES = {
    # Expected fantasy points from each play's situation (ffverse model): opportunity quality, not just volume
    "ff_opportunity": lambda: nfl.load_ff_opportunity(_seasons(2006)),
    "ngs_passing": lambda: nfl.load_nextgen_stats(_seasons(2016), "passing"),
    "ngs_receiving": lambda: nfl.load_nextgen_stats(_seasons(2016), "receiving"),
    "ngs_rushing": lambda: nfl.load_nextgen_stats(_seasons(2016), "rushing"),
    "pfr_pass": lambda: nfl.load_pfr_advstats(_seasons(2018), "pass"),
    "pfr_rush": lambda: nfl.load_pfr_advstats(_seasons(2018), "rush"),
    "pfr_rec": lambda: nfl.load_pfr_advstats(_seasons(2018), "rec"),
    "pfr_def": lambda: nfl.load_pfr_advstats(_seasons(2018), "def"),
    "ftn_charting": lambda: nfl.load_ftn_charting(_seasons(2022)),
    "participation": lambda: nfl.load_participation(_seasons(2016)),
    "depth_charts": lambda: nfl.load_depth_charts(_seasons(2001)),
    "players": lambda: nfl.load_players(),
    "draft_picks": lambda: nfl.load_draft_picks(),
    "combine": lambda: nfl.load_combine(),
    "ff_rankings_week": lambda: nfl.load_ff_rankings("week"),
    "ff_rankings_all": lambda: nfl.load_ff_rankings("all"),
    # Older seasons of sources already used
    "stats_1999_2011": lambda: nfl.load_player_stats(list(range(1999, 2012)), summary_level="week"),
    "team_stats_1999_2011": lambda: nfl.load_team_stats(list(range(1999, 2012)), summary_level="week"),
    "schedules_1999_2011": lambda: nfl.load_schedules(list(range(1999, 2012))),
    "injuries_2009_2011": lambda: nfl.load_injuries(list(range(2009, 2012))),
}


def coverage(name: str, df: pd.DataFrame) -> dict:
    out = {"source": name, "rows": len(df), "cols": df.shape[1]}
    for c in ("season", "draft_year", "year"):
        if c in df and df[c].notna().any():
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            out["first"], out["last"] = int(s.min()), int(s.max())
            break
    if "week" in df:
        out["weekly"] = True
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [coverage(n, _get(n, f)) for n, f in SOURCES.items()]
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
