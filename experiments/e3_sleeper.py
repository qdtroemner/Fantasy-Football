"""Does Sleeper's gain survive in the full recipe (E3: bagged trees + GRU blend)?

experts_test.py found + Sleeper worth +0.21 (SE 0.05) on E3's trees alone (2019-2023, every close pair). Here the
whole shipped recipe is rebuilt with and without Sleeper, one change (the two Sleeper inputs, sl_proj and
sl_proj - baseline, added to both the trees and the GRU's static inputs):

  E3                0.5 bagged trees + 0.5 GRU for QB/RB/WR/TE, bagged trees for K and D/ST, E's inputs
  E3 + Sleeper      the same with Sleeper added to the trees and the GRU
  (and the mixes: Sleeper in the trees only, in the GRU only)

Run from the project root (GPU, background):  .venv/bin/python -m experiments.e3_sleeper
"""
import pandas as pd

from fantasy import model
from . import benchmark, harness as H, results, seq_model as S
from .experts_test import SL, sleeper
from .more_seasons import bag


def prepare(feat):
    _, snaps, _ = model.load_history(model.current_season())
    f = feat.merge(snaps[["player_id", "game_id", "snap"]], on=["player_id", "game_id"], how="left").set_axis(feat.index)
    f["td"] = f[["passing_tds", "rushing_tds", "receiving_tds"]].sum(axis=1, min_count=1)
    f = f.reset_index().rename(columns={"index": "_orig"})
    return f[f["position"].isin(S.SKILL)].sort_values(["player_id", "season", "week"]).reset_index(drop=True)


def static(f, cols):
    s = f[[c for c in cols if c != "position"]].astype(float)
    return pd.concat([s, pd.get_dummies(f["position"].astype(str), dtype=float)], axis=1)


def main():
    feat = H.load_feat()
    feat = feat.join(sleeper(feat))
    u = H.usable(feat)
    rows = H.graded_rows(u)
    skill = rows["position"].isin(S.SKILL)
    trees = {"E": H.walk_forward(u, bag()), "E+SL": H.walk_forward(u, bag(), features=H.E_FEATURES + SL)}
    print("trees: done", flush=True)
    f = prepare(feat)
    seq = S.sequences(f)
    gru = {}
    for name, cols in (("E", H.E_FEATURES), ("E+SL", H.E_FEATURES + SL)):
        print(f"GRU {name}", flush=True)
        gru[name] = S.walk_forward(f, seq, static(f, cols)).reindex(rows.index)

    def blend(t, g):
        tt = trees[t].reindex(rows.index)
        return tt.where(~skill | gru[g].isna(), 0.5 * tt + 0.5 * gru[g])

    preds = {"E3": blend("E", "E"), "E3 + Sleeper": blend("E+SL", "E+SL"),
             "Sleeper in trees only": blend("E+SL", "E"), "Sleeper in GRU only": blend("E", "E+SL"),
             "ESPN": rows["espn_proj"]}
    pd.set_option("display.width", 240)
    print("\n== All close pairs, 2019-2023 (diff vs E3) ==")
    print(H.score(rows, preds, ref="E3").round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    for name in ("E3 + Sleeper", "Sleeper in trees only", "Sleeper in GRU only"):
        results.log(f"e3-sleeper-{name.replace(' ', '-').replace('+', 'plus')}", {
            "model": "0.5 bagged trees + 0.5 GRU (skill), bagged trees (K, D/ST)",
            "sleeper inputs": SL, "where": name, "incumbent": "E3 rebuilt in the same run"},
            H.long_metrics(rows, preds[name], name="Model"))
    pd.DataFrame(preds).to_parquet(benchmark.OUT / "e3_sleeper_preds.parquet")


if __name__ == "__main__":
    main()
