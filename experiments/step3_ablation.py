"""Step 3.4: ablation of variant E's trees, plus a control for the GRU blend.

Ablation: drop one feature group at a time (model.FEATURES groups, plus the ESPN inputs) and re-run the
walk-forward. If start/sit doesn't drop, the group isn't pulling its weight.

Control: is the trees + GRU blend's gain just from averaging two models? Average five tree models instead
(different seeds with feature subsampling, max_features 0.6) and compare.

Run from the project root:  .venv/bin/python -m experiments.step3_ablation
"""
import pandas as pd

from fantasy import model
from . import harness as H, results, step2


def main():
    u = H.usable(H.load_feat())
    rows = H.graded_rows(u)
    preds = {"ESPN": rows["espn_proj"], "E": H.walk_forward(u, H.hgb())}
    groups = {**model.FEATURES, "ESPN": step2.ESPN}
    for g, cols in groups.items():
        preds[f"E without {g}"] = H.walk_forward(u, H.hgb(), features=[c for c in H.E_FEATURES if c not in cols])
        print(g, flush=True)
    bag = []
    for seed in range(5):
        p = {grp: {"max_features": 0.6, "random_state": seed} for grp in H.GROUPS}
        bag.append(H.walk_forward(u, H.hgb(p)))
    preds["E trees x5 (bagged)"] = sum(bag) / 5
    pd.set_option("display.width", 260)
    print(H.score(rows, preds, ref="E").round(3).to_string())
    print(H.by_position(rows, preds).round(2).to_string())
    pd.DataFrame(preds).to_parquet(H.benchmark.OUT / "ablation_preds.parquet")
    for name in [p for p in preds if p not in ("ESPN", "E")]:
        results.log(f"step3-ablation-{name}", {"learner": "HGB, E settings",
                                               "removed": groups.get(name.replace("E without ", ""), []),
                                               **({"bagged": "5 seeds, max_features 0.6"} if "bagged" in name else {})},
                    H.long_metrics(rows, preds[name]))


if __name__ == "__main__":
    main()
