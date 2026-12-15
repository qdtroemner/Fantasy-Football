"""Where the draft market (ADP) has been wrong: average points above or below the market's expectation
(y_pts - pred_mkt, walk-forward) for drafted players, by trait, in two eras.  .venv/bin/python -m draft.market_gaps"""
import numpy as np
import pandas as pd

from fantasy.data import CACHE_DIR


def traits(d):
    t = {}
    for p in ["RB", "WR", "TE", "QB"]:
        t[f"{p} age 28+" if p != "QB" else "QB age 34+"] = (d["position"] == p) & (d["age"] >= (28 if p != "QB" else 34))
        t[f"{p} age <24"] = (d["position"] == p) & (d["age"] < 24)
    t["rookie (any)"] = d["rookie"] == 1
    t["rookie RB"] = (d["rookie"] == 1) & (d["position"] == "RB")
    t["rookie WR"] = (d["rookie"] == 1) & (d["position"] == "WR")
    t["2nd-year WR"] = (d["exp"] == 1) & (d["position"] == "WR")
    t["new team"] = d["new_team"] == 1
    t["new QB on team (skill pos)"] = (d["qb_new"] == 1) & (d["position"] != "QB")
    t["missed 5+ games last year"] = d["p1_g"].fillna(0).between(1, 12)
    t["TDs well above expected last yr (foe > +2/g)"] = d["p1_foe_pg"] > 2
    t["below expected last yr (foe < -1.5/g)"] = d["p1_foe_pg"] < -1.5
    t["big late-season finish (late ppg > season +4)"] = (d["p1_ppg_late"] - d["p1_ppg"]) > 4
    t["high target share (>25%)"] = d["p1_tgt_share"] > 0.25
    t["lots of vacated targets (>30%)"] = (d["vac_tgt_share"] > 0.3) & d["position"].isin(["WR", "TE"])
    t["top-100 rookie at same position on team"] = d["mates_top_rookies"] > 0
    t["drafters disagree (ADP sd top third)"] = d["adp_sd"] > d.groupby("season")["adp_sd"].transform(lambda s: s.quantile(0.67))
    t["early pick (ADP 1-24)"] = d["adp"] <= 24
    t["late pick (ADP 120+)"] = d["adp"] >= 120
    return t


if __name__ == "__main__":
    d = pd.read_parquet(CACHE_DIR / "draft" / "preds.parquet")
    d = d[d["adp"].notna() & d["pred_mkt"].notna() & (d["season"] <= 2025)].copy()
    d["miss"] = d["y_pts"] - d["pred_mkt"]
    eras = {"2013-19": d["season"] <= 2019, "2020-25": d["season"] >= 2020}
    rows = []
    for name, m in traits(d).items():
        r = {"trait": name}
        for e, em in eras.items():
            x = d.loc[m & em, "miss"]
            r[f"{e} n"] = len(x)
            r[f"{e} pts"] = x.mean()
            r[f"{e} se"] = x.std() / np.sqrt(max(len(x), 1))
        rows.append(r)
    t = pd.DataFrame(rows).set_index("trait")
    t["both eras same sign, >1.5 SE"] = [(np.sign(a) == np.sign(b)) and abs(a) > 1.5 * sa and abs(b) > 1.5 * sb
                                         for a, b, sa, sb in zip(t["2013-19 pts"], t["2020-25 pts"], t["2013-19 se"], t["2020-25 se"])]
    print(t.round(1).to_string())
    t.to_csv(CACHE_DIR / "draft" / "market_gaps.csv")
