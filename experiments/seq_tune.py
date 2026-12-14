"""Step 3.3b: a few one-change settings for the GRU, judged by its 50/50 blend with E's trees.
Choose on 2019-2021, confirm on 2022-2023.

Run from the project root (GPU):  .venv/bin/python -m experiments.seq_tune
"""
import pandas as pd

from . import harness as H, results, seq_model as S

CONFIGS = {
    "default": {},
    "lr 3e-4": {"lr": 3e-4},
    "hidden 128": {"hidden": 128},
    "dropout 0.3": {"dropout": 0.3},
    "weight decay 1e-2": {"wd": 1e-2},
    "last 17 games": {"N": 17},
    "batch 2048": {"bs": 2048},
}


def main():
    f = S.prepare()
    stat_all = S.static(f)
    seqs = {}
    u = H.usable(H.load_feat())
    rows = H.graded_rows(u)
    rows = rows[rows["position"].isin(S.SKILL)]
    trees = pd.read_parquet(H.benchmark.OUT / "seq_preds.parquet")["E trees"].reindex(rows.index)
    preds = {"ESPN": rows["espn_proj"], "E trees": trees}
    for name, cfg in CONFIGS.items():
        cfg = dict(cfg)
        n = cfg.pop("N", S.N)
        if n not in seqs:
            seqs[n] = S.sequences(f, n)
        print(name, flush=True)
        g = S.walk_forward(f, seqs[n], stat_all, **cfg).reindex(rows.index)
        preds[f"GRU {name}"] = g
        preds[f"blend {name}"] = 0.5 * trees + 0.5 * g
    pd.set_option("display.width", 260)
    print(H.score(rows, preds, ref="E trees").round(3).to_string())
    pd.DataFrame(preds).to_parquet(H.benchmark.OUT / "seq_tune_preds.parquet")
    for name, cfg in CONFIGS.items():
        for kind in ("GRU", "blend"):
            results.log(f"step3-seqtune-{kind} {name}", {"change": cfg, "blend": "0.5 trees + 0.5 GRU" if kind == "blend"
                                                         else None}, H.long_metrics(rows, preds[f"{kind} {name}"]))


if __name__ == "__main__":
    main()
