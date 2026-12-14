"""Weather: better game weather, and each player's (and his QB's) history in bad weather.

The error analysis found the model ~0.5 points too high in rain or snow (2019-21 and 2022-23 alike), and the
model has no rain/snow input. Its temperature and wind come from the schedule, which only fills them in after
the game (upcoming outdoor games are blank) and leaves about half of past outdoor games blank too.

Arms (E3's bagged trees, E's inputs, walk-forward 2019-2023, every close pair, same rows and pairs), one change each:
  E trees              incumbent (schedule temp/wind)
  no weather           temp and wind removed: is weather worth anything to the model now?
  game weather         schedule temp/wind replaced by the play-by-play's game weather (temperature, wind, rain/snow,
                       snow), which covers nearly every game
  + player weather     game weather + each player's average result vs his baseline in earlier bad-weather games
                       (wind 15+ mph, rain or snow), shrunk as if he had 4 average games, and the same for his
                       team's starting QB (QB rows: his own)

Caveat for shipping: in training these use the weather that happened. Live, it would have to be a forecast, which
is noisier, so any gain here is an upper bound until the forecast is added.

Run from the project root (background):  .venv/bin/python -m experiments.weather_test
"""
import numpy as np
import pandas as pd

from . import benchmark, harness as H, results
from .error_analysis import weather
from .more_seasons import bag

K = 4.0
GAME_WX = ["wx_temp", "wx_wind", "wx_precip", "wx_snow"]
PLAYER_WX = ["p_badwx_resid", "p_badwx_games", "qb_badwx_resid"]


def player_weather(f: pd.DataFrame) -> pd.DataFrame:
    """As-of shrunk mean of (points - baseline) over each player's earlier bad-weather games."""
    d = f[["player_id", "season", "week", "game_id", "team", "y", "base", "wx_wind", "wx_precip"]].copy()
    d["bad"] = ((d["wx_wind"] >= 15) | (d["wx_precip"] == 1)).astype(float)
    d["r"] = (d["y"] - d["base"]).where(d["bad"] == 1, 0.0).fillna(0.0)
    d["n"] = d["bad"].where((d["y"] - d["base"]).notna(), 0.0)
    d = d.sort_values(["player_id", "season", "week"])
    g = d.groupby("player_id")
    cr = g["r"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    cn = g["n"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    d["p_badwx_resid"] = cr / (cn + K)
    d["p_badwx_games"] = cn
    d = d.reindex(f.index)
    qbs = pd.read_parquet(benchmark.OUT / "qb_starters.parquet")[["game_id", "team", "qb_id"]]
    q = d.merge(qbs, left_on=["game_id", "team", "player_id"], right_on=["game_id", "team", "qb_id"])[
        ["game_id", "team", "p_badwx_resid"]].drop_duplicates(["game_id", "team"]).rename(
        columns={"p_badwx_resid": "qb_badwx_resid"})
    out = d[["p_badwx_resid", "p_badwx_games"]].copy()
    out["qb_badwx_resid"] = f[["game_id", "team"]].merge(q, on=["game_id", "team"], how="left")["qb_badwx_resid"].to_numpy()
    return out


def main():
    feat = H.load_feat()
    wx = weather(range(2012, 2024))
    feat = feat.join(feat[["game_id"]].merge(wx, on="game_id", how="left").set_index(feat.index).drop(columns="game_id"))
    feat = feat.join(player_weather(feat))
    u = H.usable(feat)
    rows = H.graded_rows(u)
    old = [c for c in H.E_FEATURES if c not in ("temp", "wind")]
    arms = {"E trees": H.E_FEATURES, "no weather": old, "game weather": old + GAME_WX,
            "+ player weather": old + GAME_WX + PLAYER_WX}
    cov = u[u["season"].between(2012, 2023)]
    print("coverage, 2012-2023 rows:", {c: round(float(cov[c].notna().mean()), 3) for c in ["temp", "wind", *GAME_WX]},
          flush=True)
    preds = {}
    for name, cols in arms.items():
        preds[name] = H.walk_forward(u, bag(), features=cols)
        print(f"{name}: done", flush=True)
    preds["ESPN"] = rows["espn_proj"]
    pd.set_option("display.width", 240)
    print("\n== All close pairs, 2019-2023 (diff vs E trees) ==")
    print(H.score(rows, preds, ref="E trees").round(3).to_string())
    print("\n== By position ==")
    print(H.by_position(rows, preds).round(2).to_string())
    bad = (rows["wx_wind"] >= 15) | (rows["wx_precip"] == 1)
    print(f"\n== Bad-weather games only ({int(bad.sum()):,} rows): mean miss (actual - projection) and MAE ==")
    print(pd.DataFrame({n: {"mean miss": float((rows.loc[bad, "y"] - p.reindex(rows.index)[bad]).mean()),
                            "MAE": float((rows.loc[bad, "y"] - p.reindex(rows.index)[bad]).abs().mean())}
                        for n, p in preds.items()}).T.round(3).to_string())
    for name in [n for n in arms if n != "E trees"]:
        results.log(f"weather-{name.strip('+ ').replace(' ', '-')}", {
            "learner": "bagged HGB x5 (E3 trees)", "features": "variant E with " + {
                "no weather": "temp and wind removed", "game weather": "play-by-play game weather instead of schedule temp/wind",
                "+ player weather": "play-by-play game weather + player and QB bad-weather history"}[name],
            "incumbent": "E trees", "note": "actual weather, not a forecast"}, H.long_metrics(rows, preds[name], name="Model"))
    pd.DataFrame(preds).to_parquet(benchmark.OUT / "weather_preds.parquet")


if __name__ == "__main__":
    main()
