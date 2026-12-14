"""Step 3 result: the combined candidate, graded on the tuning seasons (2019-2023) against ESPN and variant E.

Candidate ("E3"): skill players = 0.5 x bagged trees (E features, 5 seeds, max_features 0.6) + 0.5 x GRU (default
settings); kickers and D/ST = the bagged trees. Everything else as in variant E.

Uses saved walk-forward predictions from step3_ablation (bagged trees) and seq_model (GRU).
Run from the project root:  .venv/bin/python -m experiments.step3_final
"""
import pandas as pd

from . import benchmark, grade, harness as H, results


def main():
    u = H.usable(H.load_feat())
    rows = H.graded_rows(u)
    ab = pd.read_parquet(H.benchmark.OUT / "ablation_preds.parquet")
    seq = pd.read_parquet(H.benchmark.OUT / "seq_preds.parquet")
    bag = ab["E trees x5 (bagged)"].reindex(rows.index)
    gru = seq["GRU"].reindex(rows.index)
    e3 = bag.where(gru.isna(), 0.5 * bag + 0.5 * gru)
    vegas = pd.Series(model_vegas(u, rows), index=rows.index)
    preds = {"Baseline": rows["base"], "Baseline + Vegas": vegas, "ESPN": rows["espn_proj"],
             "E": ab["E"].reindex(rows.index), "E3": e3}
    pd.set_option("display.width", 260)
    print("All close pairs:")
    print(H.score(rows, preds, ref="ESPN").round(3).to_string())
    print(H.by_position(rows, preds).round(2).to_string())
    df = rows.assign(base=rows["pair_base"], **preds)
    g = grade.grade(df, {n: n for n in preds}, [("E3", "ESPN"), ("E3", "E")], cap=H.ALL_PAIRS)
    print("Head-to-head on disagreements:", g["h2h"])
    for pos in ["QB", "RB", "WR", "TE", "K", "DST"]:
        gp = grade.grade(df[df["position"] == pos], {"E3": "E3", "ESPN": "ESPN"}, cap=H.ALL_PAIRS)
        d, se = grade.diff_se(gp, "E3", "ESPN")
        print(f"  {pos:3s} E3 - ESPN {d:+.2f} (SE {se:.2f})")
    print("\nCapped pairs (400 per position-week, the benchmark's metric):")
    gc = grade.grade(df, {n: n for n in preds})
    print({n: round(gc[n]["Start/sit %"], 2) for n in preds})
    results.log("step3-final-E3", {"skill": "0.5 bagged HGB (5 seeds, max_features 0.6) + 0.5 GRU", "K/DST": "bagged HGB",
                                   "features": "variant E"}, H.long_metrics(rows, e3, "E3"))
    pd.DataFrame(preds).to_parquet(H.benchmark.OUT / "step3_final_preds.parquet")


def model_vegas(u, rows):
    from fantasy import model
    out = pd.Series(index=rows.index, dtype=float)
    for s in H.TEST:
        te = rows[rows["season"] == s]
        out[te.index] = model._vegas_baseline(u[u["season"] < s], te)
    return out.to_numpy()


if __name__ == "__main__":
    main()
