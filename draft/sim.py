"""Mock-draft simulator: does drafting with our projections beat a room that drafts by consensus?

League: 12 teams, PPR, starters QB, 2 RB, 2 WR, TE, FLEX (RB/WR/TE), 6 bench = 13 skill picks (kickers and D/STs
are assumed to go in the last rounds and are left out). Snake order.

Opponents draft by FantasyPros' consensus rank with personal noise (each opponent sees rank x exp(N(0, sigma)), so
they reach and fall like real drafters), never take a second QB or TE before round 10, and fill their starting slots.

Our team uses a strategy (below) from one draft slot; everything is replayed for every slot and many noise seeds.
Teams are scored on actual weekly points with the best possible lineup each week (no waivers or trades), over the
fantasy regular season (weeks 1-14) and weeks 1-17.

Strategies:
  ecr        : the consensus, no noise (control: what drafting "by the book" gets you)
  vbd:<col>  : value over replacement from a projection column (points - the 12th QB/TE, 30th RB/WR)
  hybrid:<col>: among the 4 best available by consensus, take the best value by <col>
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from draft.dataset import weekly

TEAMS, ROUNDS = 12, 13
STARTERS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1}
FLEX = 1
REPL = {"QB": 12, "RB": 30, "WR": 30, "TE": 12}
MAX = {"QB": 2, "RB": 7, "WR": 7, "TE": 2}
POS_I = {"QB": 0, "RB": 1, "WR": 2, "TE": 3}


def week_points(season: int, ids: list[str], wk: pd.DataFrame, last_week=17) -> np.ndarray:
    w = wk[(wk["season"] == season) & (wk["week"] <= last_week)]
    m = w.pivot_table(index="player_id", columns="week", values="fantasy_points_ppr", aggfunc="sum")
    return m.reindex(ids).fillna(0).reindex(columns=range(1, last_week + 1), fill_value=0).to_numpy()


def lineup_points(roster: list[int], pos: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Best lineup each week for one roster: (weeks,) points."""
    r = np.array(roster)
    total = np.zeros(pts.shape[1])
    flex_pool = []
    for p, k in STARTERS.items():
        idx = r[pos[r] == POS_I[p]]
        if len(idx) == 0:
            continue
        s = np.sort(pts[idx], axis=0)[::-1]
        total += s[:k].sum(axis=0)
        if p != "QB":
            flex_pool.append(s[k:])
    if flex_pool:
        rest = np.concatenate(flex_pool, axis=0)
        if len(rest):
            total += rest.max(axis=0)
    return total


def needs_ok(counts: np.ndarray, p: int, picks_left: int) -> bool:
    """Can we take position p and still fill every starting slot with the picks we have left after it?"""
    c = counts.copy()
    c[p] += 1
    need = sum(max(0, STARTERS[q] - c[POS_I[q]]) for q in STARTERS)
    flex_have = sum(max(0, c[POS_I[q]] - STARTERS[q]) for q in ("RB", "WR", "TE"))
    need += max(0, FLEX - flex_have)
    return need <= picks_left - 1


def allowed(counts, p, rnd, picks_left):
    name = list(POS_I)[p]
    if counts[p] >= MAX[name]:
        return False
    if name in ("QB", "TE") and counts[p] >= 1 and rnd < 10:
        return False
    return needs_ok(counts, p, picks_left)


class Season:
    def __init__(self, d: pd.DataFrame, season: int, wk: pd.DataFrame, top=260, market="adp"):
        p = d[d["season"] == season].copy()
        # the market's order: ADP (or consensus rank); undrafted players after, by last season's points
        fill = 400 + p["p1_pts"].fillna(0).rank(ascending=False, method="first")
        p["m"] = p[market].fillna(fill)
        p["m_sd"] = (p["adp_sd"] if market == "adp" else p["ecr_sd"]).fillna(p["m"] * 0.15).clip(lower=0.5)
        p = p.nsmallest(top, "m").reset_index(drop=True)
        self.p = p
        self.pos = p["position"].map(POS_I).to_numpy()
        self.ecr = p["m"].to_numpy()  # market rank (named ecr for history)
        self.sd = p["m_sd"].to_numpy()
        self.pts = week_points(season, p["player_id"].tolist(), wk)

    def vbd(self, col: str) -> np.ndarray:
        v = self.p[col].fillna(self.p[col].min()).to_numpy().astype(float)
        out = v.copy()
        for name, k in REPL.items():
            m = self.pos == POS_I[name]
            s = np.sort(v[m])[::-1]
            out[m] = v[m] - s[min(k, len(s)) - 1]
        return out

    def resort(self, col: str) -> np.ndarray:
        """The consensus decides when each position goes; `col` decides which player at that position: within a
        position, players are re-ordered by `col` and handed the position's consensus ranks in order."""
        out = self.ecr.copy()
        v = self.p[col].fillna(-1e9).to_numpy()
        for q in range(4):
            idx = np.flatnonzero(self.pos == q)
            out[idx[np.argsort(-v[idx], kind="stable")]] = np.sort(self.ecr[idx])
        return out

    def equiv(self, col: str, implied="pred_mkt") -> np.ndarray:
        """Consensus-equivalent rank: the overall consensus rank at which the consensus expects a player at this
        position to score what `col` projects. Lets the model move a player across positions as well as within."""
        out = self.ecr.copy()
        v = self.p[col].to_numpy()
        imp = self.p[implied].to_numpy()
        for q in range(4):
            idx = np.flatnonzero(self.pos == q)
            o = idx[np.argsort(self.ecr[idx])]
            ok = ~np.isnan(imp[o])
            if ok.sum() < 2:
                continue
            xs, ys = -imp[o][ok], self.ecr[o][ok]
            xs = np.maximum.accumulate(xs)
            out[idx] = np.interp(-np.nan_to_num(v[idx], nan=-1e9), xs, ys)
        return out

    def values(self, base: str) -> tuple[np.ndarray, tuple[int, int]]:
        """Our valuation (higher = better) and market window (early rounds, late rounds; 0 = no window)."""
        if base in ("ecr", "market"):
            return -self.ecr, (0, 0)
        kind, col = base.split(":")
        if kind == "rank":  # draft straight down another ranking (e.g. rank:ecr); unranked last
            return -self.p[col].fillna(1e6).to_numpy(), (0, 0)
        if kind == "vbd":
            return self.vbd(col), (0, 0)
        if kind == "resort":
            return -self.resort(col), (0, 0)
        if kind == "equiv":
            return -self.equiv(col), (0, 0)
        if kind.startswith("win"):  # win2 or win2/4 (rounds 1-6 / 7+)
            w = kind[3:].split("/")
            return -self.equiv(col), (int(w[0]), int(w[-1]))
        raise ValueError(base)

    @staticmethod
    def rule_mask(mods, rnd, counts, pos):
        """Positional rules on top of a strategy: noRB5 = no RB before round 5 (Zero RB), noQB8 = no QB before
        round 8, noTE6 ...; RB12 = an RB in rounds 1 and 2 (Robust RB); TE3 = have a TE by round 3."""
        m = np.ones(len(pos), bool)
        for mod in mods:
            if mod.startswith("no"):
                q, r = POS_I[mod[2:4]], int(mod[4:])
                if rnd < r:
                    m &= pos != q
            elif mod == "RB12" and rnd <= 2:
                m &= pos == POS_I["RB"]
            elif mod.startswith("TE") and counts[POS_I["TE"]] == 0 and rnd == int(mod[2:]):
                m &= pos == POS_I["TE"]
            elif mod.startswith("QB") and counts[POS_I["QB"]] == 0 and rnd == int(mod[2:]):
                m &= pos == POS_I["QB"]
        return m

    def run(self, strategy: str, slot: int, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        n = len(self.p)
        # each opponent sees the market rank plus that player's real spread in drafts
        noisy = self.ecr[None, :] + self.sd[None, :] * rng.standard_normal((TEAMS, n))
        base, *mods = strategy.split("+")
        ours, (w_early, w_late) = self.values(base)
        taken = np.zeros(n, bool)
        counts = np.zeros((TEAMS, 4), int)
        rosters = [[] for _ in range(TEAMS)]
        for rnd in range(1, ROUNDS + 1):
            order = range(TEAMS) if rnd % 2 else range(TEAMS - 1, -1, -1)
            for t in order:
                left = ROUNDS - rnd + 1
                ok = ~taken & np.array([allowed(counts[t], q, rnd, left) for q in range(4)])[self.pos]
                if t == slot:
                    if mods:
                        ruled = ok & self.rule_mask(mods, rnd, counts[t], self.pos)
                        ok = ruled if ruled.any() else ok
                    window = w_early if rnd <= 6 else w_late
                    cand = np.flatnonzero(ok)
                    if window:
                        cand = cand[np.argsort(self.ecr[cand])[:window]]
                    pick = cand[np.argmax(ours[cand])]
                else:
                    pick = np.flatnonzero(ok)[np.argmin(noisy[t][ok])]
                taken[pick] = True
                counts[t, self.pos[pick]] += 1
                rosters[t].append(pick)
        weekly_pts = np.array([lineup_points(r, self.pos, self.pts) for r in rosters])
        reg = weekly_pts[:, :14].sum(axis=1)
        full = weekly_pts.sum(axis=1)
        # head-to-head record over weeks 1-14 against the league "all-play" (every team every week), which is
        # what a random schedule averages to
        wins = np.array([(weekly_pts[t, :14][None, :] > np.delete(weekly_pts[:, :14], t, 0)).mean() for t in range(TEAMS)])
        return {"rank": int((reg > reg[slot]).sum() + 1), "pts_vs_avg": float(reg[slot] - reg.mean()),
                "full_vs_avg": float(full[slot] - full.mean()), "allplay": float(wins[slot]),
                "first": int(reg.argmax() == slot), "top4": int((reg > reg[slot]).sum() < 4),
                "roster": [self.p["player"].iloc[i] for i in rosters[slot]]}


def evaluate(d: pd.DataFrame, strategies: list[str], seasons, seeds=40, wk=None) -> pd.DataFrame:
    wk = wk if wk is not None else weekly()
    rows = []
    for s in seasons:
        S = Season(d, s, wk)
        for strat in strategies:
            for slot in range(TEAMS):
                for seed in range(seeds):
                    r = S.run(strat, slot, seed * 100 + slot)
                    r.pop("roster")
                    rows.append({"season": s, "strategy": strat, "slot": slot + 1, "seed": seed, **r})
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame, control="ecr") -> pd.DataFrame:
    g = res.groupby(["strategy", "season"])[["rank", "pts_vs_avg", "allplay", "first", "top4"]].mean()
    return g.unstack("season") if False else g


def _job(args):
    d, wk, s, strat, seeds, market = args
    S = Season(d, s, wk, market=market)
    rows = []
    for slot in range(TEAMS):
        for seed in range(seeds):
            r = S.run(strat, slot, seed * 100 + slot)
            r.pop("roster")
            rows.append({"season": s, "strategy": strat, "slot": slot + 1, "seed": seed, **r})
    return rows


def evaluate_parallel(d: pd.DataFrame, strategies, seasons, seeds=40, procs=16, market="adp") -> pd.DataFrame:
    import multiprocessing as mp
    wk = weekly()
    wk = wk[wk["season"].isin(list(seasons))][["player_id", "season", "week", "fantasy_points_ppr"]]
    base = ["player_id", "season", "player", "position", "ecr", "ecr_sd", "adp", "adp_sd", "p1_pts", "pred_mkt"]
    cols = base + sorted({s.split("+")[0].split(":")[1] for s in strategies if ":" in s.split("+")[0]} - set(base))
    d = d[d["season"].isin(list(seasons))][cols]
    jobs = [(d, wk, s, st, seeds, market) for s in seasons for st in strategies]
    with mp.get_context("fork").Pool(procs) as pool:
        out = pool.map(_job, jobs)
    return pd.DataFrame([r for rows in out for r in rows])


def report(res: pd.DataFrame, control="market") -> str:
    """Per strategy: average finish, points vs league average (weeks 1-14), all-play win %, title odds; and the
    paired difference from the control by season."""
    lines = []
    g = res.groupby("strategy")[["rank", "pts_vs_avg", "allplay", "first", "top4"]].mean()
    lines.append(g.round(3).to_string())
    ctrl = res[res["strategy"] == control].set_index(["season", "slot", "seed"])["pts_vs_avg"]
    per = {}
    for st, r in res.groupby("strategy"):
        diff = r.set_index(["season", "slot", "seed"])["pts_vs_avg"] - ctrl
        per[st] = diff.groupby(level="season").mean()
    lines.append("\nPoints per season (weeks 1-14) vs the consensus control, by season:")
    lines.append(pd.DataFrame(per).T.round(1).to_string())
    return "\n".join(lines)
