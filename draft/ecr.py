"""FantasyPros' preseason consensus PPR draft rankings (ECR), 2020 on, from nflverse's ranking archive.

For each season: the last weekly snapshot before week 1 kicks off (scraped 1-6 days before). Matched to nflverse ids
by FantasyPros id, then name + position. Players outside our pool (unsigned free agents) are dropped; K and D/ST
ranks are kept separately because drafters spend picks on them.

Columns: ecr (overall rank, average of experts), ecr_sd, ecr_best, ecr_worst, ecr_pos (rank within position).
"""
from __future__ import annotations

import pandas as pd

from fantasy.data import CACHE_DIR
from fantasy.roles import _norm

EXTRA = CACHE_DIR / "extra"
PAGE = "ppr-cheatsheets"


def snapshots() -> pd.DataFrame:
    r = pd.read_parquet(EXTRA / "ff_rankings_all.parquet")
    r = r[(r["ecr_type"] == "ro") & r["fp_page"].str.contains(PAGE) & ~r["fp_page"].str.contains("superflex")].copy()
    r["date"] = pd.to_datetime(r["scrape_date"])
    r["season"] = r["date"].dt.year
    return r


def kickoffs() -> dict[int, pd.Timestamp]:
    out = {}
    for y in range(2020, 2027):
        s = pd.read_parquet(CACHE_DIR / f"schedule_{y}.parquet")
        out[y] = pd.to_datetime(s[(s["game_type"] == "REG") & (s["week"] == 1)]["gameday"]).min()
    return out


def preseason() -> pd.DataFrame:
    r = snapshots()
    rows = []
    for y, kick in kickoffs().items():
        s = r[(r["season"] == y) & (r["date"] < kick)]
        if s.empty:
            continue
        rows.append(s[s["date"] == s["date"].max()])
    e = pd.concat(rows, ignore_index=True)
    e["pos"] = e["pos"].replace({"PK": "K"})
    e = e.sort_values(["season", "ecr"])
    e["ecr_pos"] = e.groupby(["season", "pos"]).cumcount() + 1
    return e[["season", "scrape_date", "id", "player", "pos", "team", "ecr", "sd", "best", "worst", "ecr_pos"]].rename(
        columns={"sd": "ecr_sd", "best": "ecr_best", "worst": "ecr_worst"})


def attach(players: pd.DataFrame) -> pd.DataFrame:
    """players (draft.dataset rows) + ECR columns, matched by FantasyPros id then name and position."""
    e = preseason()
    ids = pd.read_parquet(EXTRA / "ff_playerids_full.parquet")[["fantasypros_id", "gsis_id"]].dropna()
    ids["id"] = ids["fantasypros_id"].astype(int).astype(str)
    e = e.merge(ids.drop_duplicates("id")[["id", "gsis_id"]], on="id", how="left")
    skill = e[e["pos"].isin(["QB", "RB", "WR", "TE"])].copy()
    known = players[["player_id", "season", "player", "position"]]
    by_name = {(s, _norm(n), p): pid for pid, s, n, p in known[["player_id", "season", "player", "position"]].itertuples(index=False)}
    pool_ids = set(zip(known["player_id"], known["season"]))
    miss = [not ((g, s) in pool_ids) for g, s in zip(skill["gsis_id"], skill["season"])]
    skill.loc[miss, "gsis_id"] = [by_name.get((s, _norm(n), p), g) for s, n, p, g in
                                  skill.loc[miss, ["season", "player", "pos", "gsis_id"]].itertuples(index=False)]
    skill = skill.dropna(subset=["gsis_id"]).drop_duplicates(["gsis_id", "season"])
    cols = ["ecr", "ecr_sd", "ecr_best", "ecr_worst", "ecr_pos"]
    out = players.drop(columns=cols, errors="ignore").merge(
        skill.rename(columns={"gsis_id": "player_id"})[["player_id", "season", *cols]], on=["player_id", "season"], how="left")
    unmatched = skill[~skill.set_index(["gsis_id", "season"]).index.isin(pd.MultiIndex.from_frame(out[["player_id", "season"]]))]
    out.attrs["ecr_unmatched"] = unmatched[unmatched["ecr"] <= 200][["season", "player", "pos", "team", "ecr"]]
    return out


def special_teams() -> pd.DataFrame:
    """Kicker and D/ST rows from the same snapshots (for where drafters take them)."""
    e = preseason()
    return e[e["pos"].isin(["K", "DST"])]


if __name__ == "__main__":
    p = pd.read_parquet(CACHE_DIR / "draft" / "players.parquet")
    out = attach(p)
    print(out.groupby("season")["ecr"].agg(["count", "min", "max"]))
    print("unmatched top-200:\n", out.attrs["ecr_unmatched"].to_string())
    out.attrs = {}
    out.to_parquet(CACHE_DIR / "draft" / "players_ecr.parquet")
