"""Step 3.2: does adding play-by-play features to variant E help? (HGB, E's settings, 2019-2023 walk-forward)

  E           variant E
  E+PBP       E + all play-by-play features
  E+PBP-pl    E + player features only (red zone, inside 10, air yards, aDOT)
  E+PBP-tm    E + team features only (neutral pass rate, pace, pressure, EPA allowed)

Run from the project root:  .venv/bin/python -m experiments.step3_pbp
"""
import pandas as pd

from fantasy import model
from . import harness as H, pbp_features as P, results

CACHE = H.benchmark.OUT / "feat_E_pbp.parquet"
VARIANTS = {"E": H.E_FEATURES, "E+PBP": H.E_FEATURES + P.FEATURES, "E+PBP-pl": H.E_FEATURES + P.PLAYER,
            "E+PBP-tm": H.E_FEATURES + P.TEAM}


def load() -> pd.DataFrame:
    if not CACHE.exists():
        df = P.build(H.load_feat())
        df.assign(position=df["position"].astype(str)).to_parquet(CACHE)
    df = pd.read_parquet(CACHE)
    df["position"] = pd.Categorical(df["position"], categories=model.POSITIONS)
    return df


def main():
    u = H.usable(load())
    rows = H.graded_rows(u)
    preds = {"ESPN": rows["espn_proj"]}
    for name, feats in VARIANTS.items():
        preds[name] = H.walk_forward(u, H.hgb(), features=feats)
    pd.set_option("display.width", 250)
    print(H.score(rows, preds, ref="E").round(3).to_string())
    print(H.by_position(rows, preds).round(2).to_string())
    for name in VARIANTS:
        results.log(f"step3-pbp-{name}", {"learner": "HGB, E settings", "features_added": [f for f in VARIANTS[name]
                    if f not in H.E_FEATURES]}, H.long_metrics(rows, preds[name]))
    pd.DataFrame(preds).to_parquet(H.benchmark.OUT / "step3_pbp_preds.parquet")


if __name__ == "__main__":
    main()
