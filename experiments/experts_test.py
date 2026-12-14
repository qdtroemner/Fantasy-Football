"""Other experts as inputs: Sleeper's projection and FantasyPros' weekly expert consensus rank, next to ESPN's.

ESPN's projection was the biggest single gain (removing it costs 1.75 points). Each expert source carries news the
box score can't (role changes, coaching comments, practice reports), and averaging several experts usually beats
any one. These are the structured version of "what the experts said before the game":
  Sleeper    weekly projections 2018 on (experiments/sleeper_proj.py). Revision check passed: for starters who
             left a game early it projected 0.98x their baseline (ESPN 0.97x, actual 0.22x).
  FantasyPros  weekly expert consensus rank by position (2020 on, scraped Fridays, ~15 weeks a year; only matched
             to games in the 4 days after the scrape, so Thursday games are left out), plus the experts'
             disagreement (SD and best-worst range of ranks).

Arms (E3's bagged trees, E's inputs incl. ESPN, walk-forward 2019-2023, every close pair, same rows and pairs):
  E trees            incumbent
  + Sleeper          sl_proj (PPR) and sl_proj - baseline
  + FantasyPros      fp_ecr, fp_sd, fp_range (2020 on: 2019 has none)
  + both
Also graded alone, as projections: Sleeper, and the ESPN + Sleeper average, next to ESPN.

Run from the project root (background):  .venv/bin/python -m experiments.experts_test
"""
import pandas as pd

from fantasy.data import CACHE_DIR
from . import benchmark, harness as H, results
from .more_seasons import bag

SL = ["sl_proj", "sl_diff"]
FP = ["fp_ecr", "fp_sd", "fp_range"]


def sleeper(feat: pd.DataFrame) -> pd.DataFrame:
    s = pd.read_parquet(CACHE_DIR / "extra" / "sleeper_proj.parquet").dropna(subset=["player_id"])
    dst = s["position"] == "DST"
    s.loc[dst, "player_id"] = "DST-" + s.loc[dst, "player_id"]
    s = s.drop_duplicates(["player_id", "season", "week"])[["player_id", "season", "week", "sl_ppr"]]
    m = feat[["player_id", "season", "week", "base"]].merge(s, on=["player_id", "season", "week"], how="left")
    return pd.DataFrame({"sl_proj": m["sl_ppr"].to_numpy(), "sl_diff": (m["sl_ppr"] - m["base"]).to_numpy()},
                        index=feat.index)


def main():
    feat = H.load_feat()
    feat = feat.join(sleeper(feat))
    feat = feat.join(pd.read_parquet(benchmark.OUT / "correlation_candidates.parquet", columns=FP))
    u = H.usable(feat)
    rows = H.graded_rows(u)
    cov = rows.groupby("season")[["sl_proj", "fp_ecr"]].agg(lambda s: s.notna().mean()).round(3)
    print("coverage of graded rows:\n", cov.to_string(), flush=True)
    arms = {"E trees": H.E_FEATURES, "+ Sleeper": H.E_FEATURES + SL, "+ FantasyPros": H.E_FEATURES + FP,
            "+ both": H.E_FEATURES + SL + FP}
    preds = {}
    for name, cols in arms.items():
        preds[name] = H.walk_forward(u, bag(), features=cols)
        print(f"{name}: done", flush=True)
    sl = rows["sl_proj"]
    preds["Sleeper alone"] = sl.fillna(rows["espn_proj"])  # Sleeper doesn't list some fringe players
    preds["ESPN + Sleeper average"] = (rows["espn_proj"] + sl.fillna(rows["espn_proj"])) / 2
    preds["ESPN"] = rows["espn_proj"]
    pd.set_option("display.width", 240)
    print("\n== All close pairs, 2019-2023 (diff vs E trees) ==")
    print(H.score(rows, preds, ref="E trees").round(3).to_string())
    print("\n== Experts alone, diff vs ESPN ==")
    print(H.score(rows, {k: preds[k] for k in ("ESPN", "Sleeper alone", "ESPN + Sleeper average")}, ref="ESPN")
          .round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    for name in ("+ Sleeper", "+ FantasyPros", "+ both", "Sleeper alone", "ESPN + Sleeper average"):
        results.log(f"experts-{name.strip('+ ').replace(' ', '-')}", {
            "learner": "bagged HGB x5 (E3 trees)" if name.startswith("+") else "no model: projection as is",
            "features": "variant E + " + ", ".join(arms[name][len(H.E_FEATURES):]) if name in arms else None,
            "sources": "Sleeper weekly projections (2018+), FantasyPros weekly ECR (2020+, Friday scrape)",
            "incumbent": "E trees"}, H.long_metrics(rows, preds[name], name="Model"))
    pd.DataFrame(preds).to_parquet(benchmark.OUT / "experts_preds.parquet")


if __name__ == "__main__":
    main()
