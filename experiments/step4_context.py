"""Step 4: teammates, QB fingerprint, game script, and per-position models. One change per arm, each against E3's
bagged trees with E's inputs (the incumbent), walk-forward on 2019-2023, all close pairs, same rows and pairs.

  + QB fingerprint   this game's starting QB's traits, receiver-QB fit, QB change, history with this QB
  + game script      each player's share when leading / trailing / close, garbage-time and second-half shares
  + team context     team volume (dropbacks, runs, yards, TDs, red-zone trips, plays), target concentration,
                     biggest teammate's target share
  per-position       separate tree models for QB, RB, WR and TE (instead of one shared skill model), E's inputs

Features: experiments/context_features.py. The starting QB comes from the schedule (who actually started); he was
ESPN's projected starter in 98.9% of 2018-2023 team-games and 95.3% of weeks where the starter changed, so that
leaks little (see the step-4 notes in MODEL_GUIDE section 11).

Also reported: receivers (RB/WR/TE) in games where their team's starting QB changed, where a QB fingerprint
should matter most: start/sit on close pairs that include at least one such player, MAE and mean miss.

Run from the project root (background):  .venv/bin/python -m experiments.step4_context
"""
import numpy as np
import pandas as pd

from fantasy import model
from . import benchmark, context_features as C, grade, harness as H, results
from .more_seasons import bag

ARMS = {"+ QB fingerprint": C.QB, "+ game script": C.SCRIPT, "+ team context": C.TEAM}
PER_POS = {"QB": ["QB"], "RB": ["RB"], "WR": ["WR"], "TE": ["TE"], "K": ["K"], "DST": ["DST"]}


def per_position(u):
    """Walk-forward with one model per position (QB/RB/WR/TE use the skill group's tree settings)."""
    old_groups, old_params = H.GROUPS, model.GROUP_PARAMS
    H.GROUPS = PER_POS
    model.GROUP_PARAMS = old_params | {p: old_params["Skill"] for p in ("QB", "RB", "WR", "TE")}
    try:
        return H.walk_forward(u, bag())
    finally:
        H.GROUPS, model.GROUP_PARAMS = old_groups, old_params


def change_subset(rows, preds, change):
    """Start/sit on close pairs with at least one receiver whose team's starting QB changed; MAE and bias."""
    df = rows.assign(base=rows["pair_base"]).reset_index()
    ch = change.reindex(rows.index).fillna(0).to_numpy() == 1
    rec = df["position"].astype(str).isin(["RB", "WR", "TE"]).to_numpy()
    I, J = [], []
    for _, i, j in grade.pairs(df, cap=H.ALL_PAIRS):
        keep = (ch[i] | ch[j]) & rec[i]
        I.append(i[keep]), J.append(j[keep])
    I, J = np.concatenate(I), np.concatenate(J)
    y = df["y"].to_numpy()
    truth = np.sign(y[I] - y[J])
    out = {}
    for n, p in preds.items():
        v = p.reindex(rows.index).to_numpy()
        s = np.sign(v[I] - v[J])
        sel = ch & rec
        out[n] = {"Start/sit %": 100 * float(np.mean((s == truth) + 0.5 * (s == 0))), "pairs": len(I),
                  "MAE": float(np.mean(np.abs(y[sel] - v[sel]))), "mean miss": float(np.mean(y[sel] - v[sel])),
                  "rows": int(sel.sum())}
    return pd.DataFrame(out).T


def main():
    feat = H.load_feat()
    extra = pd.read_parquet(benchmark.OUT / "feat_step4.parquet")
    feat = feat.join(extra)
    u = H.usable(feat)
    rows = H.graded_rows(u)
    preds = {"E trees": H.walk_forward(u, bag())}
    print("E trees: done", flush=True)
    for name, cols in ARMS.items():
        preds[name] = H.walk_forward(u, bag(), features=H.E_FEATURES + cols)
        print(f"{name}: done", flush=True)
    preds["per-position models"] = per_position(u)
    print("per-position: done", flush=True)
    preds["ESPN"] = rows["espn_proj"]

    pd.set_option("display.width", 240)
    print("\n== All close pairs, 2019-2023 (diff vs E trees) ==")
    print(H.score(rows, preds, ref="E trees").round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    print("\n== Receivers whose team's starting QB changed (pairs with at least one of them) ==")
    print(change_subset(rows, preds, rows["qb_change"]).round(3).to_string())

    for name in [n for n in preds if n not in ("E trees", "ESPN")]:
        cfg = {"learner": "bagged HGB x5 (E3 trees)", "incumbent": "E trees (variant E features)"}
        cfg |= ({"features": "variant E + " + ", ".join(ARMS[name])} if name in ARMS
                else {"features": "variant E", "groups": "QB, RB, WR, TE, K, DST each its own model"})
        results.log(f"step4-{name.strip('+ ').replace(' ', '-')}", cfg, H.long_metrics(rows, preds[name], name="Model"))
    pd.DataFrame(preds).to_parquet(benchmark.OUT / "step4_preds.parquet")


if __name__ == "__main__":
    main()
