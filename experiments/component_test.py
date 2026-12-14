"""Predict the parts, then the points: volume, yards, touchdowns and team points as inputs to the points model.

Component models (one HistGradientBoosting per stat, QB/RB/WR/TE, E's inputs) predict each player's targets,
carries, receptions, receiving / rushing / passing yards, pass attempts, passing TDs, rushing + receiving TDs,
interceptions, and his team's points. Their predictions become inputs for the points model ("stacking"), plus
comp_pts: the components combined through PPR scoring.

No leakage: a season's component predictions always come from component models trained on earlier seasons only,
for training rows as much as for test rows (season T's rows get predictions from models fit on seasons < T;
2012, with no earlier season, has none). So the points model for test season S never sees a component prediction
made with data from S or later.

Arms (walk-forward 2019-2023, every close pair, same rows and pairs; K and D/ST unchanged in every arm):
  E trees           E3's bagged trees, E's inputs (incumbent)
  comp_pts alone    the components combined through scoring, no points model: how good is "predict the parts"?
  + team points     E + predicted team points only (vs the Vegas implied total already in E)
  + components      E + every component prediction + comp_pts

Run from the project root (background):  .venv/bin/python -m experiments.component_test
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from fantasy import model
from fantasy.data import CACHE_DIR
from . import benchmark, harness as H, results
from .more_seasons import bag

SKILL = ["QB", "RB", "WR", "TE"]
COMP = {"c_targets": "targets", "c_carries": "carries", "c_receptions": "receptions", "c_rec_yds": "receiving_yards",
        "c_rush_yds": "rushing_yards", "c_pass_att": "attempts", "c_pass_yds": "passing_yards", "c_pass_td": "passing_tds",
        "c_rr_td": "rr_tds", "c_ints": "passing_interceptions", "c_team_pts": "team_pts"}


def team_points(f: pd.DataFrame) -> pd.Series:
    s = pd.concat([pd.read_parquet(CACHE_DIR / f"schedule_{y}.parquet") for y in sorted(f["season"].unique())])
    home = s[["game_id", "home_team", "home_score"]].set_axis(["game_id", "team", "team_pts"], axis=1)
    away = s[["game_id", "away_team", "away_score"]].set_axis(["game_id", "team", "team_pts"], axis=1)
    tp = pd.concat([home, away])
    tp["team"] = tp["team"].replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
    return f[["game_id", "team"]].merge(tp.drop_duplicates(["game_id", "team"]), on=["game_id", "team"], how="left")[
        "team_pts"].set_axis(f.index)


def components(u: pd.DataFrame, last: int) -> pd.DataFrame:
    """Out-of-time component predictions for skill rows of seasons 2013..last."""
    sk = u[u["position"].isin(SKILL)]
    cols = [c for c in H.E_FEATURES if c in sk]
    out = pd.DataFrame(np.nan, index=u.index, columns=list(COMP))
    params = model.HGB_PARAMS | {"loss": "squared_error"}
    for T in range(2013, last + 1):
        tr, te = sk[sk["season"] < T], sk[sk["season"] == T]
        use = [c for c in cols if tr[c].notna().any()]  # e.g. ESPN and snaps are empty before 2018 / 2013
        for c, target in COMP.items():
            ok = tr[target].notna()
            m = HistGradientBoostingRegressor(**params).fit(tr.loc[ok, use], tr.loc[ok, target])
            out.loc[te.index, c] = m.predict(te[use])
        print(f"  components for {T}: done", flush=True)
    out["comp_pts"] = (0.1 * (out["c_rec_yds"] + out["c_rush_yds"]) + out["c_receptions"] + 6 * out["c_rr_td"]
                       + 0.04 * out["c_pass_yds"] + 4 * out["c_pass_td"] - 2 * out["c_ints"])
    return out


def main():
    feat = H.load_feat()
    feat["rr_tds"] = feat[["rushing_tds", "receiving_tds"]].fillna(0).sum(axis=1).where(feat["position"].isin(SKILL))
    feat["team_pts"] = team_points(feat)
    u = H.usable(feat)
    comp = components(u, max(H.TEST))
    u = u.join(comp)
    rows = H.graded_rows(u)
    sk = rows["position"].isin(SKILL)
    print("correlation with actual, skill rows 2019-2023:")
    print({"comp_pts": round(float(rows.loc[sk, ["comp_pts", "y"]].corr().iloc[0, 1]), 3),
           "ESPN": round(float(rows.loc[sk, ["espn_proj", "y"]].corr().iloc[0, 1]), 3),
           "team pts: predicted": round(float(rows.loc[sk, ["c_team_pts", "team_pts"]].corr().iloc[0, 1]), 3),
           "team pts: Vegas implied": round(float(rows.loc[sk, ["implied_total", "team_pts"]].corr().iloc[0, 1]), 3)},
          flush=True)
    preds = {"E trees": H.walk_forward(u, bag())}
    preds["comp_pts alone"] = preds["E trees"].where(~sk.reindex(preds["E trees"].index, fill_value=False),
                                                     rows["comp_pts"].reindex(preds["E trees"].index))
    preds["+ team points"] = H.walk_forward(u, bag(), features=H.E_FEATURES + ["c_team_pts"])
    preds["+ components"] = H.walk_forward(u, bag(), features=H.E_FEATURES + list(COMP) + ["comp_pts"])
    preds["ESPN"] = rows["espn_proj"]
    pd.set_option("display.width", 240)
    print("\n== All close pairs, 2019-2023 (diff vs E trees) ==")
    print(H.score(rows, preds, ref="E trees").round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    for name in ("comp_pts alone", "+ team points", "+ components"):
        results.log(f"components-{name.strip('+ ').replace(' ', '-')}", {
            "learner": "bagged HGB x5 (E3 trees); components: one HGB per stat, QB/RB/WR/TE",
            "components": list(COMP.values()), "stacking": "component predictions out-of-time (models fit on earlier seasons)",
            "incumbent": "E trees"}, H.long_metrics(rows, preds[name], name="Model"))
    pd.DataFrame(preds).to_parquet(benchmark.OUT / "component_preds.parquet")


if __name__ == "__main__":
    main()
