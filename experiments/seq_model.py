"""Step 3.3: a sequence model (GRU) for skill players, and its blend with variant E's trees.

Input for each player-game:
  - sequence: the player's previous N games (any season), one vector per game: points, targets, carries,
    receptions, yards, pass attempts/yards, TDs, target and carry share, snap share, home, Vegas implied total,
    opponent's points allowed to the position (as of that game), weeks since that game, new-season flag
  - static: variant E's inputs for the game being predicted (as-of features + ESPN projection), standardized on
    the training seasons, missing values as 0 plus a missing flag
Target: points minus baseline (same residual as the trees). Prediction = baseline + network output.

Walk-forward per test season S (2019-2023): early-stop on season S-1 with the model trained on < S-1, then retrain on
every season < S for that many epochs, averaged over 5 seeds. Only games before S are ever seen in training.

Variants (one change each):
  MLP     static inputs only (no sequence)                vs GRU: does the sequence add anything?
  GRU     sequence + static
Blends with the trees: 50/50, and a weight chosen on 2019-2021 then checked on 2022-2023.

Run from the project root (GPU):  .venv/bin/python -m experiments.seq_model
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from fantasy import model
from . import harness as H, results

N = 10
SKILL = ["QB", "RB", "WR", "TE"]
SEQ = ["y", "targets", "carries", "receptions", "receiving_yards", "rushing_yards", "attempts", "passing_yards", "td",
       "_tgt_share", "_car_share", "snap", "home", "implied_total", "opp_pos_allow"]
DEV = "cuda"


def prepare():
    f = H.load_feat()
    log, snaps, _ = model.load_history(model.current_season())
    f = f.merge(snaps[["player_id", "game_id", "snap"]], on=["player_id", "game_id"], how="left")
    f["td"] = f[["passing_tds", "rushing_tds", "receiving_tds"]].sum(axis=1, min_count=1)
    f = f.reset_index().rename(columns={"index": "_orig"})
    f = f[f["position"].isin(SKILL)].sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    return f


def sequences(f: pd.DataFrame, N: int = N) -> np.ndarray:
    """(rows, N, len(SEQ) + 4): previous N games of the same player, oldest first; plus mask, weeks since,
    new-season flag, games-ago index. Missing games are zeros with mask 0. Values are filled per training fold."""
    X = f[SEQ].to_numpy(dtype=np.float32)
    X = np.where(np.isfinite(X), X, 0.0)
    pid = f["player_id"].to_numpy()
    t = (f["season"] * 20 + f["week"]).to_numpy()  # weeks on a single clock (a season is < 20 weeks)
    season = f["season"].to_numpy()
    out = np.zeros((len(f), N, len(SEQ) + 4), dtype=np.float32)
    r = np.arange(len(f))
    for lag in range(1, N + 1):
        idx = r - lag
        ok = (idx >= 0) & (pid[np.clip(idx, 0, None)] == pid)
        idx = np.clip(idx, 0, None)
        slot = N - lag
        out[:, slot, :len(SEQ)] = X[idx] * ok[:, None]
        out[:, slot, len(SEQ)] = ok
        out[:, slot, len(SEQ) + 1] = np.where(ok, np.minimum(t - t[idx], 40) / 10.0, 0)
        out[:, slot, len(SEQ) + 2] = np.where(ok, season != season[idx], 0)
        out[:, slot, len(SEQ) + 3] = np.where(ok, lag / N, 0)
    return out


def static(f: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in H.E_FEATURES if c != "position"]
    s = f[cols].astype(float)
    s = pd.concat([s, pd.get_dummies(f["position"].astype(str), dtype=float)], axis=1)
    return s


class Net(nn.Module):
    def __init__(self, n_seq, n_static, use_seq=True, hidden=64, dropout=0.1):
        super().__init__()
        self.use_seq = use_seq
        self.gru = nn.GRU(n_seq, hidden, batch_first=True) if use_seq else None
        self.head = nn.Sequential(nn.Linear(n_static + (hidden if use_seq else 0), 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, seq, stat):
        z = stat
        if self.use_seq:
            _, h = self.gru(seq)
            z = torch.cat([h[-1], stat], dim=1)
        return self.head(z).squeeze(1)


def _norm(train_mask, seq, stat):
    """Standardize with training-row statistics only."""
    st = stat.copy()
    mu, sd = st[train_mask].mean(), st[train_mask].std().replace(0, 1)
    miss = st.isna().astype(np.float32)
    miss = miss.loc[:, miss[train_mask].any()]
    st = ((st - mu) / sd).fillna(0).clip(-6, 6)
    S = np.concatenate([st.to_numpy(np.float32), miss.to_numpy(np.float32)], axis=1)
    sq = seq.copy()
    k = len(SEQ)
    m = sq[train_mask][:, :, len(SEQ)] > 0
    vals = sq[train_mask][:, :, :k][m]
    smu, ssd = vals.mean(0), vals.std(0) + 1e-6
    sq[:, :, :k] = np.where(sq[:, :, k:k + 1] > 0, (sq[:, :, :k] - smu) / ssd, 0)
    return sq, S


def train(seq, S, y, tr, va=None, epochs=40, seed=0, use_seq=True, lr=1e-3, bs=512, patience=5, hidden=64,
          dropout=0.1, wd=1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(seq.shape[2], S.shape[1], use_seq, hidden, dropout).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Tq, TS, Ty = (torch.tensor(a, device=DEV) for a in (seq, S, y.astype(np.float32)))
    tr_idx = torch.tensor(np.flatnonzero(tr), device=DEV)
    best, best_ep, bad, hist = np.inf, 0, 0, []
    for ep in range(1, epochs + 1):
        net.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=DEV)]
        for b in range(0, len(perm), bs):
            i = perm[b:b + bs]
            loss = nn.functional.mse_loss(net(Tq[i], TS[i]), Ty[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if va is not None:
            v = predict(net, Tq, TS, va)
            mse = float(np.mean((v - y[va]) ** 2))
            hist.append(mse)
            if mse < best - 1e-4:
                best, best_ep, bad = mse, ep, 0
            else:
                bad += 1
                if bad >= patience:
                    break
    return net, best_ep, hist


@torch.no_grad()
def predict(net, Tq, TS, mask):
    net.eval()
    idx = torch.tensor(np.flatnonzero(mask), device=DEV)
    out = [net(Tq[idx[b:b + 4096]], TS[idx[b:b + 4096]]) for b in range(0, len(idx), 4096)]
    return torch.cat(out).cpu().numpy()


def walk_forward(f, seq_all, stat_all, use_seq=True, seeds=5, verbose=True, test=H.TEST, first=None, **cfg):
    """`first`: earliest season trained on (default: every season in f). Earlier games still feed the sequences."""
    ok = f["y"].notna() & f["base"].notna()
    if first is not None:
        ok &= f["season"] >= first
    resid = (f["y"] - f["base"]).fillna(0).to_numpy()
    sd = float(resid[ok & (f["season"] < min(test))].std())
    pred = pd.Series(np.nan, index=f.index)
    for s in test:
        t0 = time.time()
        fit_mask = (ok & (f["season"] < s)).to_numpy()
        sq, S = _norm(fit_mask, seq_all, stat_all)
        Tq, TS = torch.tensor(sq, device=DEV), torch.tensor(S, device=DEV)
        # 1) epochs: train on < S-1, early-stop on S-1
        tr = (ok & (f["season"] < s - 1)).to_numpy()
        va = (ok & (f["season"] == s - 1)).to_numpy()
        _, ep, hist = train(sq, S, resid / sd, tr, va, use_seq=use_seq, **cfg)
        ep = max(ep, 2)
        # 2) retrain on everything < S for that many epochs, several seeds
        te = (ok & (f["season"] == s)).to_numpy()
        p = np.mean([predict(train(sq, S, resid / sd, fit_mask, None, epochs=ep, seed=k, use_seq=use_seq, **cfg)[0], Tq, TS, te)
                     for k in range(seeds)], axis=0)
        pred[te] = f.loc[te, "base"].to_numpy() + sd * p
        if verbose:
            print(f"  {s}: {ep} epochs (val mse {min(hist):.4f}), {time.time() - t0:.0f}s", flush=True)
    return pd.Series(pred.to_numpy(), index=f["_orig"].to_numpy())


def main():
    f = prepare()
    seq_all, stat_all = sequences(f), static(f)
    print(f"rows {len(f):,}, sequence {seq_all.shape}, static {stat_all.shape}", flush=True)
    u = H.usable(H.load_feat())
    rows = H.graded_rows(u)
    rows = rows[rows["position"].isin(SKILL)]
    trees = H.walk_forward(u, H.hgb(), groups=["Skill"]).reindex(rows.index)
    preds = {"ESPN": rows["espn_proj"], "E trees": trees}
    for name, use_seq in (("MLP", False), ("GRU", True)):
        print(name, flush=True)
        preds[name] = walk_forward(f, seq_all, stat_all, use_seq=use_seq).reindex(rows.index)
    for name in ("MLP", "GRU"):
        for w in (0.25, 0.5, 0.75):
            preds[f"blend E+{name} w={w}"] = (1 - w) * trees + w * preds[name]
    pd.set_option("display.width", 260)
    out = H.score(rows, preds, ref="E trees")
    print(out.round(3).to_string())
    print(H.by_position(rows, preds).round(2).to_string())
    pd.DataFrame(preds).to_parquet(H.benchmark.OUT / "seq_preds.parquet")
    for name in [p for p in preds if p not in ("ESPN", "E trees")]:
        results.log(f"step3-seq-{name}", {"positions": SKILL, "N": N, "hidden": 64, "seeds": 5,
                                          "epochs": "early-stopped on S-1, retrained on <S",
                                          "static": "variant E features"}, H.long_metrics(rows, preds[name]))


if __name__ == "__main__":
    main()
