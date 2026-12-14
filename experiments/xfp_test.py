"""Does the strongest new source from experiments/correlations.py help the model? (One change: added inputs.)

ffverse expected fantasy points (ff_opportunity, 2006+): what a player's recent opportunities are usually worth,
and how far his actual points ran above that ("efficiency over expected"). In correlations.py these were the
inputs most related to what E3 still misses (r ~0.04-0.05 with y-E3 for RB/WR). Plus rolling EPA per game, the
box-score figure most related to E3's misses.

Arms (E3's bagged trees, E's features, walk-forward 2019-2023, same rows and pairs):
  E trees        the shipped tree half of E3
  + xFP          + expected points (last 3, last 8) and points over expected (last 3, last 8), TDs over expected
  + xFP + EPA    + receiving/rushing/passing EPA (last 3)

Caveat: ffverse fits its expected-points model on all seasons, so its *coefficients* have seen the test years
(the inputs themselves are only earlier games). A gain here would need that checked before shipping.

Run from the project root (background):  .venv/bin/python -m experiments.xfp_test
"""
import pandas as pd

from . import benchmark, harness as H, results
from .more_seasons import bag

XFP = ["xfp_total_fantasy_points_exp_3", "xfp_total_fantasy_points_exp_8", "xfp_total_fantasy_points_diff_3",
       "xfp_total_fantasy_points_diff_8", "xfp_total_touchdown_diff_8"]
EPA = ["st_receiving_epa_3", "st_rushing_epa_3", "st_passing_epa_3"]
ARMS = {"E trees": [], "+ xFP": XFP, "+ xFP + EPA": XFP + EPA}


def main():
    feat = H.load_feat()
    cand = pd.read_parquet(benchmark.OUT / "correlation_candidates.parquet", columns=XFP + EPA)
    feat = feat.join(cand)
    u = H.usable(feat)
    rows = H.graded_rows(u)
    preds = {}
    for name, extra in ARMS.items():
        preds[name] = H.walk_forward(u, bag(), features=H.E_FEATURES + extra)
        print(f"{name}: done", flush=True)
    preds["ESPN"] = rows["espn_proj"]
    pd.set_option("display.width", 220)
    print("\n== All close pairs, 2019-2023 (diff vs E trees) ==")
    print(H.score(rows, preds, ref="E trees").round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    for name, extra in ARMS.items():
        if extra:
            results.log(f"xfp-{name.replace(' ', '').replace('+', '-').strip('-')}",
                        {"learner": "bagged HGB x5 (E3 trees)", "features": "variant E + " + ", ".join(extra),
                         "incumbent": "E trees"}, H.long_metrics(rows, preds[name], name="Model"))


if __name__ == "__main__":
    main()
