"""Would training on seasons before 2012 help? (One change: the first training season.)

Step 2 showed the training window matters: training on 2018+ instead of 2012+ cost 1.05 points of start/sit
(SE 0.17). nflverse box scores, schedules (with Vegas lines) and team stats go back to 1999, injuries to 2009;
snap counts only start in 2012, so the role features are missing before then (the trees handle missing values,
the same way ESPN is missing before 2018).

The feature table is rebuilt from 1999 so the rolling history (last season's average, career games) is complete
for every row. Arms, all E3's bagged trees with E's features, walk-forward on 2019-2023, graded on the same rows
and pairs:
  2012+   train 2012..S-1   (the shipped window)
  2006+   train 2006..S-1
  1999+   train 1999..S-1
  2012+ old table   the shipped feature table (history starts 2012), matched to the same rows: shows how much of
                    any difference is the longer history in the features rather than the extra training rows

Run from the project root (background):  .venv/bin/python -m experiments.more_seasons
"""
import time

import numpy as np
import pandas as pd

from fantasy import espn_proj, model
from fantasy.bag import Bag
from . import benchmark, grade, harness as H, results, step2

CACHE = benchmark.OUT / "feat_E_1999.parquet"


def bag():
    def fit(X, y, group):
        return Bag(model.HGB_PARAMS | model.GROUP_PARAMS[group] | {"loss": "squared_error"}).fit(X, y)
    return fit


def build() -> pd.DataFrame:
    if not CACHE.exists():
        old = model.FIRST_SEASON
        model.FIRST_SEASON = 1999
        try:
            feat, _ = benchmark.features(model.current_season())
        finally:
            model.FIRST_SEASON = old
        feat = step2.add_espn(feat, espn_proj.load(range(2018, model.current_season() + 1)))
        feat.assign(position=feat["position"].astype(str)).to_parquet(CACHE)
    f = pd.read_parquet(CACHE)
    f["position"] = pd.Categorical(f["position"], categories=model.POSITIONS)
    return f


def main():
    t = time.time()
    feat = build()
    print(f"feature table from 1999: {len(feat):,} rows ({time.time() - t:.0f}s)", flush=True)
    u = H.usable(feat)
    chk = u.groupby("season").agg(rows=("y", "size"), K=("position", lambda p: (p == "K").sum()),
                                  DST=("position", lambda p: (p == "DST").sum()),
                                  vegas=("implied_total", lambda s: s.notna().mean()),
                                  snap=("p_snap3", lambda s: s.notna().mean()),
                                  injury=("inj_status", lambda s: s.notna().mean()))
    print(chk.round(2).to_string(), flush=True)

    rows = H.graded_rows(u)
    preds = {}
    for first in (2012, 2006, 1999):
        t = time.time()
        preds[f"{first}+"] = H.walk_forward(u, bag(), first=first)
        print(f"train {first}+: {time.time() - t:.0f}s", flush=True)

    # The shipped table (history from 2012), same learner and window, matched to the same rows by player-game
    old = H.usable(H.load_feat())
    p_old = H.walk_forward(old, bag(), first=2012)
    key_old = old.loc[p_old.index, ["player_id", "game_id"]].assign(p=p_old.to_numpy())
    m = rows[["player_id", "game_id"]].reset_index().merge(key_old, on=["player_id", "game_id"], how="left")
    preds["2012+ old table"] = pd.Series(m["p"].to_numpy(), index=m["index"].to_numpy())
    print(f"old table matched to {m['p'].notna().mean():.1%} of graded rows", flush=True)

    keep = pd.concat(preds, axis=1).notna().all(axis=1)
    graded = rows[keep.reindex(rows.index, fill_value=False)]
    preds["ESPN"] = graded["espn_proj"]
    pd.set_option("display.width", 220)
    print("\n== All close pairs, 2019-2023 (diff vs 2012+) ==")
    s = H.score(graded, preds, ref="2012+")
    print(s.round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(graded, preds).round(2).to_string())

    for name in ("2006+", "1999+"):
        results.log(f"more-seasons-{name}", {"learner": "bagged HGB x5 (E3 trees)", "features": "variant E",
                                             "table": "rebuilt from 1999", "first_train": int(name[:4]),
                                             "incumbent": "same table, train 2012+"},
                    H.long_metrics(graded, preds[name], name="Model"))
    pd.concat(preds, axis=1).assign(**graded[["player_id", "season", "week", "y"]]).to_parquet(
        benchmark.OUT / "more_seasons_preds.parquet")


if __name__ == "__main__":
    main()
