"""Where does the model (E3) win and lose against ESPN? Diagnostic only: nothing here is fitted.

Uses the saved walk-forward predictions of E3 on 2019-2023 (step3_final_preds) and every close pair (same position,
same week, baselines within 3 points). For each segment (rookies, early weeks, QB changes, bad weather, ...):
  - start/sit on pairs with at least one player in the segment, model vs ESPN, with a paired SE
  - the model's and ESPN's mean miss (actual minus projection) on the segment's rows: a bias the model could fix
  - the same split into 2019-2021 and 2022-2023: a segment only counts as a weak spot if it shows up in both halves
    (slicing many ways is how you fool yourself; the second half is the check)

Also: FLEX decisions. Every pair in the same week of an RB, WR or TE at *different* positions with baselines within
3 points: does the model order cross-position calls as well as same-position ones?

Weather comes from the play-by-play's weather text (temperature, wind, rain/snow), which covers more games than the
schedule's temp/wind columns.

Run from the project root:  .venv/bin/python -m experiments.error_analysis
"""
import re

import numpy as np
import pandas as pd

from fantasy.data import CACHE_DIR
from . import benchmark, grade, harness as H

SELECT, CONFIRM = [2019, 2020, 2021], [2022, 2023]


def weather(seasons) -> pd.DataFrame:
    frames = [pd.read_parquet(CACHE_DIR / f"pbp_full_{s}.parquet", columns=["game_id", "weather", "roof"])
              .drop_duplicates("game_id") for s in seasons]
    w = pd.concat(frames)
    txt = w["weather"].fillna("")
    num = lambda pat: pd.to_numeric(txt.str.extract(pat, flags=re.I)[0], errors="coerce")
    w["wx_temp"] = num(r"Temp:\s*(-?\d+)")
    w["wx_wind"] = num(r"Wind:\s*[A-Za-z ]*?(\d+)\s*mph")
    w["wx_precip"] = (txt.str.contains(r"rain|snow|shower|drizzle|sleet|flurr", case=False)
                      & ~txt.str.contains(r"no rain|chance", case=False)).astype(float)
    w["wx_snow"] = txt.str.contains(r"snow|flurr", case=False).astype(float)
    indoor = w["roof"].isin(["dome", "closed"])
    w.loc[indoor, ["wx_wind", "wx_precip", "wx_snow"]] = 0.0
    w.loc[indoor, "wx_temp"] = 70.0
    w["wx_known"] = (w["wx_temp"].notna() | indoor).astype(float)
    return w[["game_id", "wx_temp", "wx_wind", "wx_precip", "wx_snow", "wx_known"]]


def all_pairs(df):
    I, J = [], []
    for _, i, j in grade.pairs(df, cap=H.ALL_PAIRS):
        I.append(i), J.append(j)
    return np.concatenate(I), np.concatenate(J)


def flex_pairs(df):
    """RB/WR/TE pairs at different positions in the same week, baselines within 3 points."""
    I, J = [], []
    d = df.reset_index(drop=True)
    flex = d[d["position"].astype(str).isin(["RB", "WR", "TE"])]
    for _, g in flex.groupby(["season", "week"]):
        idx = g.index.to_numpy()
        b, y, p = g["base"].to_numpy(), g["y"].to_numpy(), g["position"].astype(str).to_numpy()
        i, j = np.triu_indices(len(g), 1)
        keep = (np.abs(b[i] - b[j]) < 3) & (y[i] != y[j]) & (p[i] != p[j])
        I.append(idx[i[keep]]), J.append(idx[j[keep]])
    return np.concatenate(I), np.concatenate(J)


def score_pairs(I, J, y, preds, cluster):
    """Start/sit % per predictor and the model-minus-ESPN difference with an SE clustered by `cluster`."""
    truth = np.sign(y[I] - y[J])
    hit = {}
    for n, p in preds.items():
        s = np.sign(p[I] - p[J])
        hit[n] = (s == truth) + 0.5 * (s == 0)
    d = hit["Model"] - hit["ESPN"]
    c = pd.Series(d).groupby(cluster).agg(["sum", "size"])
    k = len(c)
    mean = d.mean()
    se = np.sqrt(k / (k - 1) * (((c["sum"] - mean * c["size"]) ** 2).sum())) / len(d) if k > 1 else np.nan
    return {"pairs": len(I), "Model %": 100 * hit["Model"].mean(), "ESPN %": 100 * hit["ESPN"].mean(),
            "diff": 100 * mean, "SE": 100 * se}


def main():
    feat = H.load_feat()
    extra = pd.read_parquet(benchmark.OUT / "feat_step4.parquet", columns=["qb_change"])
    preds = pd.read_parquet(benchmark.OUT / "step3_final_preds.parquet")
    rows = feat.loc[preds.index].join(extra).assign(Model=preds["E3"], ESPN=preds["ESPN"])
    rows = rows.merge(weather(H.TEST), on="game_id", how="left").set_index(rows.index)
    rows["pos"] = rows["position"].astype(str)
    df = rows.reset_index(drop=True)
    y = df["y"].to_numpy()
    P = {"Model": df["Model"].to_numpy(), "ESPN": df["ESPN"].to_numpy()}
    I, J = all_pairs(df.assign(base=df["base"]))
    pw = (df["season"].astype(str) + "-" + df["week"].astype(str) + "-" + df["pos"]).to_numpy()

    skill = df["pos"].isin(["QB", "RB", "WR", "TE"])
    seg = {
        "All": np.ones(len(df), bool),
        "Weeks 1-3": df["week"] <= 3, "Weeks 4-8": df["week"].between(4, 8), "Weeks 9-13": df["week"].between(9, 13),
        "Weeks 14-18": df["week"] >= 14,
        "Rookie (first 8 career games)": skill & (df["p_career_games"] < 8),
        "First game of the season": skill & (df["p_season_games"] == 0),
        "Back from missed games": skill & (df["p_missed3"] > 0),
        "On injury report (Q/D)": df["inj_status"].isin([1, 2]),
        "Teammates out (>=10% of touches)": df["vac_share"] >= 0.10,
        "Backup (depth 2+)": skill & (df["depth"] >= 2),
        "Team's starting QB changed": skill & (df["qb_change"] == 1),
        "Big favorite (7+)": df["team_spread"] >= 7, "Big underdog (7+)": df["team_spread"] <= -7,
        "High total (48+)": df["total_line"] >= 48, "Low total (<41)": df["total_line"] < 41,
        "Windy (15+ mph)": df["wx_wind"] >= 15, "Rain or snow": df["wx_precip"] == 1, "Cold (<=32F)": df["wx_temp"] <= 32,
        "Weather unknown": df["wx_known"] == 0,
        "ESPN projects 0-5": df["ESPN"] < 5, "ESPN projects 5-10": df["ESPN"].between(5, 10),
        "ESPN projects 10-15": df["ESPN"].between(10, 15), "ESPN projects 15+": df["ESPN"] >= 15,
        "Model and ESPN differ by 3+": (df["Model"] - df["ESPN"]).abs() >= 3,
    }
    for p in ["QB", "RB", "WR", "TE", "K", "DST"]:
        seg[f"Position {p}"] = df["pos"] == p
    season = df["season"].to_numpy()
    out = []
    for name, m in seg.items():
        m = np.asarray(m, bool)
        sel = m[I] | m[J]
        r = {"segment": name, "rows": int(m.sum())}
        s = score_pairs(I[sel], J[sel], y, P, pw[I[sel]])
        r |= {k: s[k] for k in ("pairs", "Model %", "ESPN %", "diff", "SE")}
        for label, yrs in (("19-21", SELECT), ("22-23", CONFIRM)):
            ss = sel & np.isin(season[I], yrs)
            r[f"diff {label}"] = score_pairs(I[ss], J[ss], y, P, pw[I[ss]])["diff"] if ss.sum() > 500 else np.nan
        r["model bias"] = float(np.mean(y[m] - P["Model"][m]))
        r["ESPN bias"] = float(np.mean(y[m] - P["ESPN"][m]))
        out.append(r)
    res = pd.DataFrame(out).set_index("segment")
    pd.set_option("display.width", 250, "display.max_rows", 100)
    print("== Model (E3) vs ESPN by segment, 2019-2023, every close pair (pairs with at least one player in the segment) ==")
    print("   bias = mean of actual minus projection on the segment's rows (positive: projected too low)")
    print(res.round(3).to_string())

    print("\n== FLEX: RB/WR/TE pairs at different positions, same week, baselines within 3 points ==")
    FI, FJ = flex_pairs(df)
    fw = (df["season"].astype(str) + "-" + df["week"].astype(str)).to_numpy()
    rows_f = []
    for label, yrs in (("2019-2023", H.TEST), ("2019-2021", SELECT), ("2022-2023", CONFIRM)):
        k = np.isin(season[FI], yrs)
        rows_f.append({"seasons": label, **score_pairs(FI[k], FJ[k], y, P, fw[FI[k]])})
    pos = df["pos"].to_numpy()
    for a, b in (("RB", "WR"), ("RB", "TE"), ("WR", "TE")):
        k = ((pos[FI] == a) & (pos[FJ] == b)) | ((pos[FI] == b) & (pos[FJ] == a))
        rows_f.append({"seasons": f"{a} vs {b}", **score_pairs(FI[k], FJ[k], y, P, fw[FI[k]])})
    print(pd.DataFrame(rows_f).set_index("seasons").round(3).to_string())
    print("\nMean miss by position (model / ESPN): a cross-position bias would mis-order FLEX calls")
    print(df[skill].groupby("pos").apply(lambda g: pd.Series({"model": (g["y"] - g["Model"]).mean(),
                                                               "ESPN": (g["y"] - g["ESPN"]).mean()})).round(3).to_string())
    res.to_csv(benchmark.OUT / "error_analysis.csv")


if __name__ == "__main__":
    main()
