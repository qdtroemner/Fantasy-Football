"""Season-long projections for drafting, walk-forward by season (train on every earlier season from 2012).

Columns written to data/draft/preds.parquet (all out-of-time):
  pred_mkt    : the market alone. Per position, season points on log(ADP position rank) (ADP = Fantasy Football
                Calculator's pre-kickoff 12-team PPR drafts). Undrafted players get the last drafted slot + 1.
  pred_stats  : bagged gradient-boosted trees on preseason stats/context only (draft.dataset), no market.
  pred_full   : the same trees with the market (ADP, its spread, position rank) as inputs.
  pred_resid  : market + trees fitted to what the market got wrong (y - pred_mkt), shrunk by `shrink`.
  pred_ecr    : FantasyPros consensus turned into points the same way as pred_mkt (2021 on).

Run from the project root:  .venv/bin/python -m draft.model
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from fantasy.data import CACHE_DIR

OUT = CACHE_DIR / "draft"
POS = ["QB", "RB", "WR", "TE"]
ID = ["player_id", "season", "player", "team", "position", "status", "qb_id"]
TARGETS = ["y_pts", "y_g", "y_ppg"]
ECR = ["ecr", "ecr_sd", "ecr_best", "ecr_worst", "ecr_pos"]
MKT = ["adp", "adp_high", "adp_low", "adp_sd", "adp_pos", "log_adp", "log_adp_pos", "has_adp"]
HGB = dict(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0)
FIRST_EVAL = 2014


def load() -> pd.DataFrame:
    d = pd.read_parquet(OUT / "players_full.parquet")
    d = d[(d["late_join"] == 0) | d["adp"].notna() | d["ecr"].notna()].reset_index(drop=True)
    for p in POS:
        d[f"is_{p}"] = (d["position"] == p).astype(int)
    # on the 53 (game-day inactives count as active: the inactive list comes out 90 minutes before kickoff)
    d["status_act"] = d["status"].isin(["ACT", "INA"]).astype(int)
    d = market_qb(d)
    d["has_adp"] = d["adp"].notna().astype(int)
    # undrafted: one slot past the last drafted player at the position that season
    last = d.groupby(["season", "position"])["adp_pos"].transform("max")
    d["adp_pos_f"] = d["adp_pos"].fillna(last + 1)
    d["log_adp_pos"] = np.log(d["adp_pos_f"])
    d["log_adp"] = np.log(d["adp"].fillna(200))
    return d


def market_qb(d: pd.DataFrame) -> pd.DataFrame:
    """Replace the week-1 starter (known on game day) with the QB the market expected to start: each team's
    highest-drafted QB, else the one who threw most last season."""
    q = d[d["position"] == "QB"].copy()
    q["order"] = q["adp"].fillna(1000 - q["p1_att_pg"].fillna(0))
    q = q.sort_values("order").drop_duplicates(["season", "team"])
    q = q[["season", "team", "player_id", "p1_ppg", "p1_epa_play", "new_team", "p1_g"]].rename(columns={
        "player_id": "mqb_id", "p1_ppg": "qb_p1_ppg", "p1_epa_play": "qb_p1_epa", "new_team": "qb_new", "p1_g": "qb_p1_g"})
    q["qb_exp"] = q["qb_p1_g"].notna().astype(int)
    d = d.drop(columns=["qb_p1_ppg", "qb_p1_epa", "qb_new", "qb_exp", "is_qb1"]).merge(
        q.drop(columns="qb_p1_g"), on=["season", "team"], how="left")
    d["is_qb1"] = (d["player_id"] == d["mqb_id"]).astype(int)
    return d.drop(columns="mqb_id")


def stat_features(d: pd.DataFrame) -> list[str]:
    drop = set(ID + TARGETS + ECR + MKT + ["adp_pos_f", "late_join"])
    return [c for c in d.columns if c not in drop and d[c].dtype != object and not c.startswith("pred")]


class Bag:
    def __init__(self, n=5, seed=0, **kw):
        self.models = [HistGradientBoostingRegressor(random_state=seed + i, max_features=0.6, **{**HGB, **kw})
                       for i in range(n)]

    def fit(self, X, y, w=None):
        self.cols = [c for c in X.columns if X[c].notna().any()]  # e.g. snap shares before 2014
        X = X[self.cols]
        rng = np.random.default_rng(0)
        for m in self.models:
            idx = rng.choice(len(X), len(X), replace=True)
            m.fit(X.iloc[idx], y.iloc[idx], sample_weight=None if w is None else np.asarray(w)[idx])
        return self

    def predict(self, X):
        return np.mean([m.predict(X[self.cols]) for m in self.models], axis=0)


def mkt_points(d: pd.DataFrame, rank="adp_pos", first=2013, last=2026, min_season=2012) -> pd.Series:
    """The market's rank turned into points: per position, a quadratic in log(position rank) fitted on earlier
    seasons' drafted players; players the market didn't draft get the average of earlier undrafted players at
    their position."""
    out = pd.Series(np.nan, index=d.index)
    has = d[rank].notna()
    X = pd.DataFrame({"l": np.log(d[rank]), "l2": np.log(d[rank]) ** 2}, index=d.index)
    for s in range(first, last + 1):
        for p in POS:
            past = (d["season"] < s) & (d["season"] >= min_season) & (d["position"] == p)
            now = (d["season"] == s) & (d["position"] == p)
            tr = past & has
            if tr.sum() < 30 or not now.any():
                continue
            out[now & has] = LinearRegression().fit(X[tr], d.loc[tr, "y_pts"]).predict(X[now & has])
            out[now & ~has] = d.loc[past & ~has, "y_pts"].mean()
    return out


def _fit_season(args):
    X_tr, y_tr, w_tr, X_te, kw = args
    return Bag(**kw).fit(X_tr, y_tr, w_tr).predict(X_te)


def tree_preds(d: pd.DataFrame, feats, target="y_pts", first=FIRST_EVAL, last=2026, min_season=2012, base=None,
               weight=None, procs=13, **kw) -> pd.Series:
    """Walk-forward tree predictions, one process per season."""
    import multiprocessing as mp
    out = pd.Series(np.nan, index=d.index)
    y = d[target] - (0 if base is None else d[base])
    ok = y.notna()
    jobs, idx = [], []
    for s in range(first, last + 1):
        tr = (d["season"] < s) & (d["season"] >= min_season) & ok
        te = d["season"] == s
        w = None if weight is None else np.asarray(weight[tr])
        jobs.append((d.loc[tr, feats], y[tr], w, d.loc[te, feats], kw))
        idx.append(te)
    with mp.get_context("fork").Pool(min(procs, len(jobs))) as pool:
        preds = pool.map(_fit_season, jobs)
    for te, p in zip(idx, preds):
        out[te] = p
    return out + (0 if base is None else d[base])


def build(d: pd.DataFrame) -> pd.DataFrame:
    sf = stat_features(d)
    d["pred_mkt"] = mkt_points(d)
    d["pred_stats"] = tree_preds(d, sf)
    d["pred_full"] = tree_preds(d, sf + MKT)
    # residual: needs pred_mkt in the training seasons, which starts in 2013
    d["pred_resid"] = tree_preds(d, sf + MKT, base="pred_mkt", min_season=2013, n=10)  # 10 bags (draft/tune.py)
    d["pred_ecr"] = mkt_points(d, rank="ecr_pos", first=2021, min_season=2020)
    return d


# ---------- evaluation ----------

def pair_accuracy(d: pd.DataFrame, col: str, rank="adp", gap=12, top=150, seasons=None):
    """Same-position pairs within `gap` market picks (both in the market's top `top`): how often the player `col`
    rates higher outscores the other (ties half), next to how often the market's higher pick does."""
    accs, base = [], []
    sel = d[d[rank].notna() & (d[rank] <= top) & d[col].notna()]
    if seasons is not None:
        sel = sel[sel["season"].isin(seasons)]
    for (s, p), g in sel.groupby(["season", "position"]):
        e, v, y = g[rank].to_numpy(), g[col].to_numpy(), g["y_pts"].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        keep = np.abs(e[i] - e[j]) <= gap
        i, j = i[keep], j[keep]
        truth = np.sign(y[i] - y[j])
        accs.append(np.where(truth == 0, 0.5, (np.sign(v[i] - v[j]) == truth)))
        base.append(np.where(truth == 0, 0.5, (np.sign(e[j] - e[i]) == truth)))
    a, b = np.concatenate(accs), np.concatenate(base)
    return a.mean(), b.mean(), len(a)


def rmse(d, col, seasons, top=150, rank="adp"):
    sel = d[d["season"].isin(seasons) & (d[rank] <= top) & d[col].notna()]
    return float(np.sqrt(((sel[col] - sel["y_pts"]) ** 2).mean()))


def table(d: pd.DataFrame, cols, groups) -> str:
    lines = []
    for name, seasons in groups:
        lines.append(f"\n== {name}   (pairs: same position, within 12 ADP picks, top-150 ADP; rmse: top-150 ADP)")
        for col in cols:
            a, b, n = pair_accuracy(d, col, seasons=seasons)
            lines.append(f"{col:12s} pairs {a:.3f} (market {b:.3f}, n={n})  rmse {rmse(d, col, seasons):6.1f}")
    return "\n".join(lines)


GROUPS = [("choose 2014-2021", list(range(2014, 2022))), ("confirm 2022-2025", [2022, 2023, 2024, 2025]),
          ("2026 weeks 1-14", [2026])]

if __name__ == "__main__":
    d = build(load())
    d.to_parquet(OUT / "preds.parquet")
    print(table(d, ["pred_mkt", "pred_stats", "pred_full", "pred_resid"], GROUPS))
    print(table(d, ["pred_ecr", "pred_mkt", "pred_full", "pred_resid"], [("ECR seasons 2021-2025", [2021, 2022, 2023, 2024, 2025])]))
