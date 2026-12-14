"""Does the GRU gain from training on seasons before 2012? (One change: the GRU's first training season.)

Follow-up to experiments/more_seasons.py, where the trees gained nothing from 1999-2011 (+0.04, SE 0.05).
Sequence models often gain more from extra data than trees do, so the GRU gets the same test.

Same feature table (rebuilt from 1999, feat_E_1999), same GRU settings as E3 (seq_model defaults, 5 seeds,
epochs early-stopped on S-1), walk-forward on 2019-2023, skill positions, same rows and pairs:
  GRU 2012+   train 2012..S-1 (the shipped window)
  GRU 2006+   train 2006..S-1
  GRU 1999+   train 1999..S-1
and each blended 50/50 with the matching trees from more_seasons.py, as E3 does.

Snap share starts in 2013, and the GRU's history reads a missing snap share as 0%, which would make every older
game look like the player barely played. Missing snap shares before 2013 are filled with the position's average
over 2013-2018 (training seasons for every test year), identically in all arms.

Run from the project root (GPU, background):  .venv/bin/python -m experiments.more_seasons_gru
"""
import pandas as pd

from fantasy import model
from . import benchmark, harness as H, more_seasons, results, seq_model as S

ARMS = (2012, 2006, 1999)


def prepare() -> pd.DataFrame:
    f = more_seasons.build()
    _, snaps, _ = model.load_history(model.current_season())
    f = f.merge(snaps[["player_id", "game_id", "snap"]], on=["player_id", "game_id"], how="left")
    pos_avg = f[f["season"].between(2013, 2018)].groupby("position", observed=True)["snap"].mean()
    old = f["season"] < 2013
    f.loc[old, "snap"] = f.loc[old, "snap"].fillna(f.loc[old, "position"].map(pos_avg).astype(float))
    f["td"] = f[["passing_tds", "rushing_tds", "receiving_tds"]].sum(axis=1, min_count=1)
    f = f.reset_index().rename(columns={"index": "_orig"})
    return f[f["position"].isin(S.SKILL)].sort_values(["player_id", "season", "week"]).reset_index(drop=True)


def main():
    f = prepare()
    seq_all, stat_all = S.sequences(f), S.static(f)
    print(f"rows {len(f):,} (seasons {f['season'].min()}-{f['season'].max()}), sequence {seq_all.shape}", flush=True)
    u = H.usable(more_seasons.build())
    rows = H.graded_rows(u)
    rows = rows[rows["position"].isin(S.SKILL)]
    trees = pd.read_parquet(benchmark.OUT / "more_seasons_preds.parquet")
    preds = {"ESPN": rows["espn_proj"]}
    for first in ARMS:
        print(f"GRU {first}+", flush=True)
        g = S.walk_forward(f, seq_all, stat_all, first=first).reindex(rows.index)
        preds[f"GRU {first}+"] = g
        t = trees[f"{first}+"].reindex(rows.index)
        preds[f"trees {first}+"] = t
        preds[f"blend {first}+"] = 0.5 * t + 0.5 * g
    keep = pd.concat(preds, axis=1).notna().all(axis=1)
    rows = rows[keep]
    pd.set_option("display.width", 260)
    for ref, names in (("GRU 2012+", [f"GRU {a}+" for a in ARMS]), ("blend 2012+", [f"blend {a}+" for a in ARMS])):
        print(f"\n== All close pairs, skill positions, 2019-2023 (diff vs {ref}) ==")
        print(H.score(rows, {n: preds[n] for n in names + ["ESPN"]}, ref=ref).round(3).to_string())
        print(H.by_position(rows, {n: preds[n] for n in names}).round(2).to_string())
    for first in ARMS[1:]:
        for kind in ("GRU", "blend"):
            results.log(f"more-seasons-{kind}-{first}+", {
                "model": "GRU (E3 settings)" if kind == "GRU" else "0.5 bagged trees + 0.5 GRU (E3 recipe)",
                "positions": S.SKILL, "table": "rebuilt from 1999, pre-2013 snap share = position avg 2013-18",
                "first_train": first, "incumbent": f"same table, {kind} trained 2012+"},
                H.long_metrics(rows, preds[f"{kind} {first}+"], name="Model"))
    pd.DataFrame(preds).to_parquet(benchmark.OUT / "more_seasons_gru_preds.parquet")


if __name__ == "__main__":
    main()
