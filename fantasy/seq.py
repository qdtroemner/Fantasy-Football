"""Sequence model for QB/RB/WR/TE: a small GRU that reads each player's previous games, blended 50/50 with the trees.

Inputs for each player-game:
  - sequence: the player's previous N games (any season), oldest first: points, targets, carries, receptions,
    yards, pass attempts/yards, TDs, target and carry share, snap share, home, Vegas implied total, opponent's
    points allowed to the position (as of that game), weeks since that game, new-season flag
  - static: the same inputs the trees use for the game being predicted (standardized on the training rows,
    missing values as 0 plus a missing flag)
Target: points minus baseline, like the trees. Prediction = baseline + output.

Only earlier games ever enter a row's sequence (experiments/ checked this by perturbing a game's points and
confirming only later games' inputs move). See docs/MODEL_GUIDE.md section 11.

PyTorch is optional: without it the app uses the trees alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    AVAILABLE = True
except ImportError:  # trees-only fallback
    torch = nn = None
    AVAILABLE = False

SKILL = ["QB", "RB", "WR", "TE"]
N = 10
SEQ = ["y", "targets", "carries", "receptions", "receiving_yards", "rushing_yards", "attempts", "passing_yards", "td",
       "_tgt_share", "_car_share", "game_snap", "home", "implied_total", "opp_pos_allow"]
SEEDS = 5
WEIGHT = 0.5  # blend: (1 - WEIGHT) * trees + WEIGHT * GRU


def device() -> str:
    return "cuda" if AVAILABLE and torch.cuda.is_available() else "cpu"


def sequences(full: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    """(rows, N, len(SEQ) + 4) for every skill row of `full`, plus the matching index. Previous N games of the same
    player, oldest first; extra channels: present, weeks since, new-season flag, games ago."""
    f = full[full["position"].isin(SKILL)].assign(td=lambda d: d[["passing_tds", "rushing_tds", "receiving_tds"]]
                                                   .sum(axis=1, min_count=1))
    for c in SEQ:
        if c not in f:
            f[c] = np.nan
    f = f.sort_values(["player_id", "season", "week"])
    X = f[SEQ].to_numpy(dtype=np.float32)
    X = np.where(np.isfinite(X), X, 0.0)
    pid = f["player_id"].to_numpy()
    t = (f["season"] * 20 + f["week"]).to_numpy()
    season = f["season"].to_numpy()
    out = np.zeros((len(f), N, len(SEQ) + 4), dtype=np.float32)
    r = np.arange(len(f))
    k = len(SEQ)
    for lag in range(1, N + 1):
        idx = np.clip(r - lag, 0, None)
        ok = (r - lag >= 0) & (pid[idx] == pid)
        slot = N - lag
        out[:, slot, :k] = X[idx] * ok[:, None]
        out[:, slot, k] = ok
        out[:, slot, k + 1] = np.where(ok, np.minimum(t - t[idx], 40) / 10.0, 0)
        out[:, slot, k + 2] = np.where(ok, season != season[idx], 0)
        out[:, slot, k + 3] = np.where(ok, lag / N, 0)
    return out, f.index


def _static(rows: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    s = rows[[c for c in cols if c != "position"]].astype(float)
    for p in SKILL:
        s[f"pos_{p}"] = (rows["position"].astype(str) == p).astype(float)
    return s


if AVAILABLE:
    class Net(nn.Module):
        def __init__(self, n_seq, n_static, hidden=64, dropout=0.1):
            super().__init__()
            self.gru = nn.GRU(n_seq, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Linear(n_static + hidden, 128), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, seq, stat):
            _, h = self.gru(seq)
            return self.head(torch.cat([h[-1], stat], dim=1)).squeeze(1)


class SeqModel:
    """Fitted GRU ensemble plus everything needed to prepare inputs the same way at prediction time."""

    def __init__(self, features: list[str]):
        self.features = features
        self.states, self.epochs = [], 0

    # -------- input preparation (statistics from training rows only)
    def _prep_fit(self, seq, stat: pd.DataFrame):
        self.mu, self.sd = stat.mean(), stat.std().replace(0, 1).fillna(1)
        self.miss_cols = [c for c in stat.columns if stat[c].isna().any()]
        k = len(SEQ)
        m = seq[:, :, k] > 0
        vals = seq[:, :, :k][m]
        self.smu, self.ssd = vals.mean(0), vals.std(0) + 1e-6

    def _prep(self, seq, stat: pd.DataFrame):
        st = ((stat - self.mu) / self.sd).fillna(0).clip(-6, 6).to_numpy(np.float32)
        miss = stat[self.miss_cols].isna().to_numpy(np.float32)
        k = len(SEQ)
        sq = seq.copy()
        sq[:, :, :k] = np.where(sq[:, :, k:k + 1] > 0, (sq[:, :, :k] - self.smu) / self.ssd, 0)
        return sq, np.concatenate([st, miss], axis=1)

    # -------- training
    def _train(self, sq, S, y, epochs, seed, val=None, patience=5, lr=1e-3, bs=512):
        dev = device()
        torch.manual_seed(seed)
        net = Net(sq.shape[2], S.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        Tq, TS, Ty = (torch.tensor(a, device=dev) for a in (sq, S, y.astype(np.float32)))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        best, best_ep, bad = np.inf, 0, 0
        for ep in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(len(y), generator=gen).to(dev)
            for b in range(0, len(perm), bs):
                i = perm[b:b + bs]
                loss = nn.functional.mse_loss(net(Tq[i], TS[i]), Ty[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if val is not None:
                vq, vS, vy = val
                mse = float(np.mean((self._run(net, vq, vS) - vy) ** 2))
                if mse < best - 1e-4:
                    best, best_ep, bad = mse, ep, 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
        return net, best_ep

    @staticmethod
    def _run(net, sq, S):
        dev = device()
        net.eval()
        out = []
        with torch.no_grad():
            for b in range(0, len(sq), 4096):
                out.append(net(torch.tensor(sq[b:b + 4096], device=dev), torch.tensor(S[b:b + 4096], device=dev)).cpu())
        return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)

    def fit(self, full: pd.DataFrame, train_index: pd.Index, target_season: int, verbose: bool = False) -> "SeqModel":
        """Train on the skill rows of `full` in train_index (all before target_season's predictions).

        Epochs: train on seasons < target_season - 1, early-stop on target_season - 1; then refit on every training
        row for that many epochs with SEEDS seeds."""
        seq, idx = sequences(full)
        pos = pd.Series(np.arange(len(idx)), index=idx)
        rows = full.loc[idx.intersection(train_index)]
        rows = rows[rows["y"].notna() & rows["base"].notna()]
        p = pos[rows.index].to_numpy()
        stat = _static(rows, self.features)
        self.stat_cols = list(stat.columns)
        self._prep_fit(seq[p], stat)
        sq, S = self._prep(seq[p], stat)
        resid = (rows["y"] - rows["base"]).to_numpy()
        self.resid_sd = float(resid.std())
        y = resid / self.resid_sd
        early = (rows["season"] < target_season - 1).to_numpy()
        val = (rows["season"] == target_season - 1).to_numpy()
        if early.any() and val.any():
            _, ep = self._train(sq[early], S[early], y[early], 40, 0, val=(sq[val], S[val], y[val]))
        else:
            ep = 3
        self.epochs = max(ep, 2)
        self.states = []
        for k in range(SEEDS):
            net, _ = self._train(sq, S, y, self.epochs, k)
            self.states.append({n: t.detach().cpu() for n, t in net.state_dict().items()})
        self.n_seq, self.n_static = sq.shape[2], S.shape[1]
        if verbose:
            print(f"  GRU: {len(rows):,} rows, {self.epochs} epochs x {SEEDS} seeds", flush=True)
        return self

    def predict(self, full: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
        """Baseline + GRU residual for the skill rows of `rows` (which must be in `full`); NaN for others."""
        out = pd.Series(np.nan, index=rows.index)
        skill = rows[rows["position"].isin(SKILL) & rows["base"].notna()]
        if skill.empty or not self.states:
            return out
        seq, idx = sequences(full)
        pos = pd.Series(np.arange(len(idx)), index=idx)
        stat = _static(skill, self.features).reindex(columns=self.stat_cols)
        sq, S = self._prep(seq[pos[skill.index].to_numpy()], stat)
        preds = []
        for state in self.states:
            net = Net(self.n_seq, self.n_static).to(device())
            net.load_state_dict(state)
            preds.append(self._run(net, sq, S))
        out[skill.index] = skill["base"].to_numpy() + self.resid_sd * np.mean(preds, axis=0)
        return out

    # -------- saving without pickling torch objects into the trees' file
    def save(self, path) -> None:
        torch.save({k: v for k, v in self.__dict__.items()}, path)

    @classmethod
    def load(cls, path) -> "SeqModel":
        d = torch.load(path, weights_only=False, map_location="cpu")
        m = cls(d["features"])
        m.__dict__.update(d)
        return m
