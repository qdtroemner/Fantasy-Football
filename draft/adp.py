"""Average draft position from Fantasy Football Calculator's public API (12-team PPR mock drafts), 2010 on.

https://fantasyfootballcalculator.com/api/v1/adp/ppr?teams=12&year=YYYY returns the last few days of drafts before
week 1 (the meta block gives the date window). This is the market: where real drafters took each player.

Cached as data/draft/ffc_adp_{year}.json. Matched to our pool by normalized name + position (+ team when two
players share a name).

Run from the project root:  .venv/bin/python -m draft.adp
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
import requests

from fantasy.data import CACHE_DIR
from fantasy.roles import _norm

OUT = CACHE_DIR / "draft"
URL = "https://fantasyfootballcalculator.com/api/v1/adp/{fmt}?teams=12&year={year}"
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX", "WSH": "WAS", "LAR": "LA", "GB": "GB", "KC": "KC",
            "NE": "NE", "NO": "NO", "SF": "SF", "TB": "TB"}
NAME_FIX = {"robbyanderson": "robbiechosen", "hollywoodbrown": "marquisebrown", "kennygainwell": "kennethgainwell",
            "joshuapalmer": "joshpalmer", "gabedavis": "gabrieldavis", "jeffwilson": "jefferywilson",
            "chigokonkwo": "chigoziemokonkwo", "mitchtrubisky": "mitchelltrubisky", "benwatson": "benjaminwatson",
            "steviejohnson": "stevejohnson", "chrisherndon": "christopherherndon"}


def fetch(year: int, fmt="ppr") -> dict:
    path = OUT / f"ffc_adp_{fmt}_{year}.json"
    if path.exists():
        return json.loads(path.read_text())
    r = requests.get(URL.format(fmt=fmt, year=year), timeout=30, headers={"User-Agent": "fantasy-research"})
    r.raise_for_status()
    path.write_text(r.text)
    time.sleep(0.5)
    return r.json()


def table(years=range(2010, 2027), fmt="ppr") -> pd.DataFrame:
    rows = []
    for y in years:
        j = fetch(y, fmt)
        for p in j.get("players", []):
            rows.append({"season": y, "ffc_id": p["player_id"], "name": p["name"], "pos": p["position"],
                         "team": TEAM_FIX.get(p["team"], p["team"]), "adp": p["adp"], "adp_high": p["high"],
                         "adp_low": p["low"], "adp_sd": p["stdev"], "times": p["times_drafted"],
                         "drafts": j["meta"]["total_drafts"], "window": f'{j["meta"]["start_date"]}..{j["meta"]["end_date"]}'})
    a = pd.DataFrame(rows)
    a["pos"] = a["pos"].replace({"PK": "K", "DEF": "DST"})
    return a


def _key(n: str) -> str:
    k = _norm(n)
    return NAME_FIX.get(k, k)


def _last(n: str) -> str:
    parts = [w for w in re.sub(r"[^a-z ]", "", str(n).lower()).split() if w not in ("jr", "sr", "ii", "iii", "iv", "v")]
    return parts[-1] if parts else ""


def attach(players: pd.DataFrame, a: pd.DataFrame | None = None) -> pd.DataFrame:
    a = table() if a is None else a
    skill = a[a["pos"].isin(["QB", "RB", "WR", "TE"])].copy()
    skill["k"] = skill["name"].map(_key)
    pl = players[["player_id", "season", "player", "position", "team"]].copy()
    pl["k"] = pl["player"].map(_key)
    m = skill.merge(pl, left_on=["season", "k", "pos"], right_on=["season", "k", "position"], how="left", suffixes=("", "_p"))
    # same name twice: prefer the team match
    m["team_ok"] = (m["team"] == m["team_p"]).astype(int)
    m = m.sort_values("team_ok", ascending=False).drop_duplicates(["season", "ffc_id"])
    # last-name + team fallback for nicknames (e.g. "Mitch" vs "Mitchell")
    miss = m["player_id"].isna()
    if miss.any():
        pl["last"] = pl["player"].map(_last)
        pl["first1"] = pl["k"].str[0]
        mm = m[miss].copy()
        mm["last"] = mm["name"].map(_last)
        mm["first1"] = mm["k"].str[0]
        fb = mm.drop(columns=["player_id"]).merge(pl[["season", "last", "first1", "position", "team", "player_id"]],
                                                  left_on=["season", "last", "first1", "pos", "team"],
                                                  right_on=["season", "last", "first1", "position", "team"], how="left",
                                                  suffixes=("", "_fb"))
        fb = fb.drop_duplicates(["season", "ffc_id"]).set_index(["season", "ffc_id"])["player_id"]
        idx = pd.MultiIndex.from_frame(m.loc[miss, ["season", "ffc_id"]])
        m.loc[miss, "player_id"] = fb.reindex(idx).to_numpy()
    unmatched = m[m["player_id"].isna()][["season", "name", "pos", "team", "adp"]]
    m = m.dropna(subset=["player_id"]).sort_values("adp").drop_duplicates(["player_id", "season"])
    m = m.sort_values(["season", "adp"])
    m["adp_pos"] = m.groupby(["season", "pos"]).cumcount() + 1
    cols = ["adp", "adp_high", "adp_low", "adp_sd", "adp_pos"]
    out = players.drop(columns=cols, errors="ignore").merge(m[["player_id", "season", *cols]], on=["player_id", "season"], how="left")
    out.attrs["adp_unmatched"] = unmatched
    return out


if __name__ == "__main__":
    a = table()
    print(a.groupby("season").agg(n=("adp", "size"), drafts=("drafts", "first"), window=("window", "first")))
    p = pd.read_parquet(OUT / "players_ecr.parquet")
    out = attach(p, a)
    print(out.groupby("season")["adp"].count())
    u = out.attrs.pop("adp_unmatched")
    print(f"unmatched skill players: {len(u)}\n", u.sort_values("adp").head(40).to_string())
    out.attrs = {}
    out.to_parquet(OUT / "players_full.parquet")
