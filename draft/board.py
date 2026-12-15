"""Draft board for one season from the walk-forward predictions: market order (ADP) with the model's view next to
it, and the tie-break rule the simulation supports: when it's your pick, look at the two best players left by ADP
and take the one the model rates higher (in market-equivalent terms, so positions compare fairly).

  .venv/bin/python -m draft.board 2026 [pred column]
"""
import sys

import numpy as np
import pandas as pd

from draft.sim import POS_I
from fantasy.data import CACHE_DIR


def board(d: pd.DataFrame, season: int, col="pred_resid", top=180) -> pd.DataFrame:
    p = d[(d["season"] == season) & d["adp"].notna()].nsmallest(top, "adp").copy()
    # market-equivalent rank: where the market would draft a player at this position projected for `col` points
    p["equiv"] = p["adp"]
    for pos in POS_I:
        m = p["position"] == pos
        o = p[m].sort_values("adp")
        xs = np.maximum.accumulate(-o["pred_mkt"].to_numpy())
        p.loc[m, "equiv"] = np.interp(-p.loc[m, col].to_numpy(), xs, o["adp"].to_numpy())
    p["model_vs_market"] = p["adp"] - p["equiv"]  # + = model likes him more than his ADP
    p["proj_market"] = p["pred_mkt"].round(0)
    p["proj_model"] = p[col].round(0)
    out = p[["player", "position", "team", "adp", "adp_pos", "proj_market", "proj_model", "model_vs_market", "y_pts", "y_g"]]
    return out.rename(columns={"y_pts": "actual_pts", "y_g": "actual_games"}).round(1).reset_index(drop=True)


if __name__ == "__main__":
    season = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    col = sys.argv[2] if len(sys.argv) > 2 else "pred_resid"
    d = pd.read_parquet(CACHE_DIR / "draft" / "preds.parquet")
    b = board(d, season, col)
    b.to_csv(CACHE_DIR / "draft" / f"board_{season}.csv", index=False)
    print(b.head(60).to_string())
