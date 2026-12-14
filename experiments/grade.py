"""Grade several predictors on exactly the same rows and the same start/sit pairs.

Same definitions as fantasy.model.evaluate, generalized to any number of predictor columns:
  - Start/sit %: pairs at the same position and week whose *baselines* are within 3 points (the hard calls,
    chosen by a column no predictor controls), actual scores differ; how often the predictor orders them
    correctly. At most 400 pairs per position-week (seed 0), as in model._pair_accuracy. Unlike
    _pair_accuracy, an exact tie in the projections counts as half right, not wrong: ESPN ties on 1.6% of pairs
    (mostly two players both projected 0), our model almost never does.
  - Head-to-head: on the same pairs, when predictors A and B order a pair differently, how often A is right.
  - Rank corr: mean Spearman within position-week (groups with more than 5 rows).
  - MAE.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CLOSE = 3.0
warnings.filterwarnings("ignore", message="An input array is constant")
CAP = 400


def pairs(test: pd.DataFrame, close: float = CLOSE, cap: int = CAP, seed: int = 0):
    """Yield (group key, i, j) index arrays into `test` (positional) for each season-week-position."""
    rng = np.random.default_rng(seed)
    test = test.reset_index(drop=True)
    for key, g in test.groupby(["season", "week", "position"], observed=True, sort=True):
        if len(g) < 2:
            continue
        idx = g.index.to_numpy()
        b, y = g["base"].to_numpy(), g["y"].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        keep = (np.abs(b[i] - b[j]) < close) & (y[i] != y[j])
        i, j = i[keep], j[keep]
        if len(i) > cap:
            pick = rng.choice(len(i), cap, replace=False)
            i, j = i[pick], j[pick]
        if len(i):
            yield key, idx[i], idx[j]


def grade(test: pd.DataFrame, cols: dict[str, str], h2h: list[tuple[str, str]] = (), cap: int = CAP) -> dict:
    """Metrics per predictor (name -> column). Returns {name: {...}, 'h2h': {...}}."""
    test = test.reset_index(drop=True)
    y = test["y"].to_numpy()
    out = {}
    hits = {n: [] for n in cols}
    sizes = []
    dis = {f"{a} vs {b}": [0, 0] for a, b in h2h}
    for _, i, j in pairs(test, cap=cap):
        sizes.append(len(i))
        truth = np.sign(y[i] - y[j])
        signs = {n: np.sign(test[c].to_numpy()[i] - test[c].to_numpy()[j]) for n, c in cols.items()}
        for n in cols:  # an exact tie is a coin flip: half a hit (ESPN projects many players at exactly 0)
            hits[n].append(np.sum(signs[n] == truth) + 0.5 * np.sum(signs[n] == 0))
        for a, b in h2h:
            d = (signs[a] != signs[b]) & (signs[a] != 0) & (signs[b] != 0)
            dis[f"{a} vs {b}"][0] += int(np.sum(signs[a][d] == truth[d]))
            dis[f"{a} vs {b}"][1] += int(d.sum())
    n_pairs = int(np.sum(sizes))
    for n, c in cols.items():
        p = test[c].to_numpy()
        rs = [spearmanr(g[c], g["y"]).statistic for _, g in test.groupby(["season", "week", "position"], observed=True)
              if len(g) > 5]
        out[n] = {"n_rows": len(test), "n_pairs": n_pairs, "MAE": float(np.mean(np.abs(y - p))),
                  "Rank corr": float(np.nanmean(rs)) if rs else np.nan,
                  "Start/sit %": 100 * np.sum(hits[n]) / n_pairs if n_pairs else np.nan}
    out["_hits"] = {n: np.array(h) for n, h in hits.items()}
    out["_sizes"] = np.array(sizes)
    out["h2h"] = {k: {"A right %": 100 * v[0] / v[1] if v[1] else np.nan, "n disagreements": v[1]} for k, v in dis.items()}
    return out


def diff_se(g: dict, a: str, b: str) -> tuple[float, float]:
    """Start/sit difference a - b (percentage points) and its standard error, treating each position-week's
    pairs as one cluster (pairs within a week share players, so they aren't independent)."""
    ha, hb, n = g["_hits"][a], g["_hits"][b], g["_sizes"]
    if n.sum() == 0:
        return np.nan, np.nan
    d = (ha - hb) / n.sum() * len(n)  # per-cluster contribution, mean = overall diff
    return 100 * float(d.mean()), 100 * float(d.std(ddof=1) / np.sqrt(len(n)))


def table(test: pd.DataFrame, cols: dict[str, str], h2h: list[tuple[str, str]] = (),
          by: tuple[str, ...] = ("position",)) -> pd.DataFrame:
    """Long table: one row per (group..., predictor) with metrics, plus head-to-head rows."""
    rows = []
    groups = [("All", test)] + [(k, g) for k, g in test.groupby(list(by), observed=True)]
    for key, part in groups:
        key = key if isinstance(key, tuple) else (key,)
        label = dict(zip(by, key)) if key != ("All",) else {b: "All" for b in by}
        g = grade(part, cols, h2h)
        for n in cols:
            rows.append({**label, "predictor": n, **g[n]})
        for k, v in g["h2h"].items():
            rows.append({**label, "predictor": f"H2H {k}", "n_rows": len(part), "n_pairs": v["n disagreements"],
                         "Start/sit %": v["A right %"]})
    return pd.DataFrame(rows)
