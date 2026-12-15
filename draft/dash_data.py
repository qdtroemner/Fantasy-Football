"""JSON files for the Draft Lab dashboard, each {rows, meta} with this script's text in meta.
  .venv/bin/python -m draft.dash_data   -> data/draft/dash/*.json"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from draft import model as M
from draft.board import board
from fantasy.data import CACHE_DIR

OUT = CACHE_DIR / "draft" / "dash"
CHOOSE, CONFIRM = list(range(2014, 2022)), [2022, 2023, 2024, 2025]
LABELS = {
    "market": "Draft straight down ADP (the baseline)",
    "win2:pred_resid": "Model breaks ties: best of the top 2 by ADP",
    "win2/4:pred_resid": "Model breaks ties: top 2 early, top 4 from round 7",
    "win3:pred_resid": "Model picks from the top 3 by ADP",
    "win5:pred_resid": "Model picks from the top 5 by ADP",
    "win2:pred_stats": "Top-2 tie-break, stats-only model",
    "win2:pred_full": "Top-2 tie-break, trees with ADP as input",
    "resort:pred_resid": "ADP decides the position, model picks the player",
    "equiv:pred_resid": "Draft fully by the model",
    "vbd:pred_resid": "Value over replacement from the model",
    "rank:ecr": "Draft straight down FantasyPros expert rankings (2020 on)",
    "market+noRB5": "ADP, but Zero RB (no RB before round 5)",
    "market+noQB8": "ADP, but no QB before round 8",
    "market+noQB10": "ADP, but no QB before round 10",
    "market+RB12": "ADP, but RBs in rounds 1 and 2",
    "market+TE3": "ADP, but a TE by round 3",
    "market+noTE6": "ADP, but no TE before round 6",
}
KIND = {k: ("model" if "pred_" in k else "rule") for k in LABELS}
KIND["market"] = "baseline"
KIND["rank:ecr"] = "rule"


def dump(name, rows, meta):
    code = Path(__file__).read_text()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": [
        {"label": "dash_data.py", "value": code, "type": "code", "lang": "python"}, *meta]}, allow_nan=False))


def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 3)
    if isinstance(v, np.integer):
        return int(v)
    return v


if __name__ == "__main__":
    res = pd.read_parquet(CACHE_DIR / "draft" / "sim_final_adp.parquet")
    key = ["season", "slot", "seed"]
    ctrl = res[res["strategy"] == "market"].set_index(key)
    rows_s, rows_y = [], []
    for st, r in res.groupby("strategy"):
        if st not in LABELS:
            continue
        if st == "rank:ecr":  # expert rankings exist from 2020; earlier seasons fell back to ADP
            r = r[r["season"] >= 2020]
        r = r.set_index(key)
        diff = (r["pts_vs_avg"] - ctrl["pts_vs_avg"]).dropna().groupby(level="season").mean()
        for s, v in diff.items():
            rows_y.append({"strategy": st, "label": LABELS[st], "season": int(s), "pts_vs_adp": clean(v)})
        seasons = [s for s in diff.index if s <= 2025]
        rows_s.append({
            "strategy": st, "label": LABELS[st], "kind": KIND[st],
            "choose_2014_21": clean(diff[[c for c in CHOOSE if c in diff.index]].mean()), "confirm_2022_25": clean(diff[CONFIRM].mean()),
            "season_2026": clean(diff.get(2026, np.nan)),
            "seasons_ahead": int((diff[seasons] > 0).sum()) if st != "market" else None,
            "seasons": len(seasons),
            "title_pct": clean(100 * r.loc[r.index.get_level_values("season") <= 2025, "first"].mean()),
            "playoff_pct": clean(100 * r.loc[r.index.get_level_values("season") <= 2025, "top4"].mean()),
            "allplay_pct": clean(100 * r.loc[r.index.get_level_values("season") <= 2025, "allplay"].mean()),
        })
    meta = [{"label": "Input", "value": "data/draft/sim_final_adp.parquet (draft/sim.py, 100 rooms per slot)"},
            {"label": "League", "value": "12 teams, PPR, QB/2RB/2WR/TE/FLEX + 6 bench, best lineup each week, weeks 1-14"}]
    dump("strategies", sorted(rows_s, key=lambda x: -(x["choose_2014_21"] or 0)), meta)
    dump("seasons", rows_y, meta)

    d = pd.read_parquet(CACHE_DIR / "draft" / "preds.parquet")
    rows_p = []
    names = {"pred_mkt": "ADP alone", "pred_stats": "Stats-only model", "pred_full": "Trees with ADP as input",
             "pred_resid": "ADP + what it missed (residual)"}
    for name, seasons in (("2014-2021", CHOOSE), ("2022-2025", CONFIRM), ("2026 (weeks 1-14)", [2026])):
        for col, lab in names.items():
            a, b, n = M.pair_accuracy(d, col, seasons=seasons)
            rows_p.append({"period": name, "model": lab, "model_pct": clean(100 * a), "adp_pct": clean(100 * b),
                           "pairs": n, "rmse": clean(M.rmse(d, col, seasons))})
    dump("pairs", rows_p, [{"label": "Input", "value": "data/draft/preds.parquet (draft/model.py, walk-forward)"},
                           {"label": "Pairs", "value": "same position, within 12 ADP picks, both in ADP top 150"}])

    g = pd.read_csv(CACHE_DIR / "draft" / "market_gaps.csv")
    rows_g = [{"trait": t["trait"], "early_pts": clean(t["2013-19 pts"]), "early_se": clean(t["2013-19 se"]),
               "early_n": int(t["2013-19 n"]), "late_pts": clean(t["2020-25 pts"]), "late_se": clean(t["2020-25 se"]),
               "late_n": int(t["2020-25 n"]), "holds": bool(t["both eras same sign, >1.5 SE"])} for _, t in g.iterrows()]
    dump("gaps", rows_g, [{"label": "Input", "value": "data/draft/market_gaps.csv (draft/market_gaps.py)"},
                          {"label": "Measure", "value": "actual PPR points minus the market's expectation for his ADP slot"}])

    b = board(d, 2026).head(120)
    rows_b = [{k: clean(v) for k, v in r.items()} for r in b.to_dict("records")]
    dump("board2026", rows_b, [{"label": "Input", "value": "data/draft/preds.parquet, 2026 (draft/board.py)"},
                               {"label": "Actual", "value": "PPR points weeks 1-14 so far"}])
    print("wrote", sorted(p.name for p in OUT.glob("*.json")))
