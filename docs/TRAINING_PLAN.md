# Training plan: beating ESPN's weekly projections

The goal, the rules for judging it, and the order of work for the few days of DGX Spark access. Read [MODEL_GUIDE.md](MODEL_GUIDE.md) first. It explains the current model, which is the starting point here.

## 1. The goal, stated precisely

> On the same player-weeks, make better weekly projections than ESPN's, measured on games the model never trained on.

"Better" means winning on the metrics that matter for lineups, not just one number:

| Metric | What it answers |
|---|---|
| **Start/sit accuracy** on close calls | Same position and week, projections within 3 points of each other: who picks the higher scorer more often? This is the headline number. |
| **Head-to-head on disagreements** | When our model and ESPN rank two players in opposite orders, who turns out to be right? |
| **Rank correlation** within position and week | Does the projection order players the way they finished? |
| **MAE** (average miss in points) | Reported, but secondary. It rewards safe middle-of-the-road guesses. |

All of these are reported **by position and by season**. A win that only shows up in one season or one position is probably noise.

## 2. Where we start

The current model (PPR, walk-forward 2021–2025): **63.0%** on close start/sit calls against 57.8% for the player's own average and 59.6% for average plus the Vegas line. Average miss is 3.98 points. It has **never been compared with ESPN**, so we don't know yet whether it already wins.

## 3. ESPN's projections: the benchmark data

ESPN's public API serves its weekly projections for past weeks, back to at least 2018 (checked 2018, 2022, 2025 and 2026). No league or login is needed:

```
GET https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leaguedefaults/3
    ?view=kona_player_info&scoringPeriodId={week}
    header X-Fantasy-Filter: {"players": {"filterSlotIds": {"value": [0,2,4,6,16,17]}, "limit": ..., ...}}
```

Each player's `stats` list has one entry per `(seasonId, scoringPeriodId, statSourceId, statSplitTypeId)`:

- `statSourceId` **1 = projection**, **0 = actual**
- `statSplitTypeId` **1 = a single week**, 0 = season total
- `appliedTotal` = fantasy points. `leaguedefaults/3` is **PPR**: Kelce 2022 week 5 shows 33.5 actual, which matches his PPR score. The raw stat lines are in `stats` too, so Half PPR and Standard can be rescored from them.

Players map to nflverse IDs with the existing `espn.map_ids` (ESPN ID → GSIS ID, then name + position; D/STs by team).

**Things to check before trusting it:**

1. **Is it what ESPN showed before kickoff?** Projections may be revised after the fact. Compare 2026 weeks with our own saved snapshots (`data/model/snapshots/`) and with what the app showed at the time. If ESPN's stored numbers look suspiciously close to actual results (for example, injured players already set to 0), the benchmark is too easy for ESPN and needs care.
2. **Byes and inactive players** show a projection of 0.0. Compare like for like: grade both models on players who actually played, and separately on how each handles players who sat.
3. **Coverage.** Low-owned players may have no projection. Grade only player-weeks where both sides have one, and report how many were dropped.

## 4. The rules (non-negotiable)

These come straight from MODEL_GUIDE and matter even more when tuning hard:

- **No leakage.** Every input must be known before kickoff. Any big jump in accuracy is assumed to be leakage until proven otherwise.
- **Walk-forward only.** To test season S, train only on seasons before S. Never shuffle games across time.
- **Held-out seasons stay held out.** Pick hyperparameters with walk-forward on 2018–2023. Then test **once** on 2024, 2025 and 2026 weeks played so far. Tuning against the final test seasons makes the result meaningless.
- **Change one thing at a time** and always compare against the baseline, baseline plus Vegas, and ESPN.
- **Live check.** 2026 projections saved before kickoff (`tracking.py`) are the purest test. Keep saving them each Sunday.

## 5. Order of work

### Step 1: Benchmark (on the Mac, no DGX needed)

- Add `fantasy/espn_proj.py`: download ESPN's weekly projections and actuals for 2018–2026, cache them as `data/espn_proj_{season}.parquet`.
- Add an ESPN column to `model.backtest` and grade all four (baseline, baseline + Vegas, our model, ESPN) on the same rows.
- Output: a table by position and season. This tells us where ESPN is strong and where we already win.

### Step 2: ESPN's projection as an input

Give the model ESPN's projection as a feature, the same way it uses Vegas lines. ESPN knows things we don't (news, depth charts, their own analysts), and the model then learns where ESPN is reliably off: role changes, backups covering for injured starters, matchups, regression after hot streaks. This is the most likely way to beat ESPN outright.

The residual target can stay the same (points minus our baseline), with ESPN's projection minus our baseline as a feature. Also try ESPN's projection as the baseline itself.

ESPN's projection only exists back to 2018, so this model trains on fewer seasons than the current one. Compare it with and without the feature on the same years.

### Step 3: DGX Spark

The data is small (about 104,000 player-games; the cache is 38 MB), so the Spark's advantage is **running many experiments in parallel**, not handling big data.

1. **Hyperparameter sweeps.** XGBoost or LightGBM on the GPU, or many scikit-learn runs in parallel. Ranges from MODEL_GUIDE: `min_samples_leaf` 50–400, `learning_rate` 0.02–0.1, tree size, `SHRINK_GAMES` 1–6, and the baseline blend weights. Score each setting on walk-forward start/sit across all tuning seasons, not one.
2. **Play-by-play features for every season.** Only 2026 play-by-play is cached now. Candidates that add genuinely new information (the run/pass experiment showed that "true but already known" doesn't help):
   - red-zone and inside-the-10 targets and carries
   - air yards and air-yard share
   - neutral-situation pass rate (play-calling apart from game script)
   - opponent pressure rate against the team's pass blocking
3. **Sequence model.** A small neural network (GRU or transformer) that reads each player's last N games plus team and opponent context, trained with the same walk-forward split. On tables this size, trees usually win alone. The point is the **blend**: average the network with the trees and check whether the blend beats both.
4. **Ablation.** Remove one feature group at a time and keep only what pays its way.

Each experiment logs: settings, training seasons, test season, and all metrics by position, to one results file so nothing is judged from memory.

### Step 4: Ship the winner

- Retrain the best setup on all seasons and save it in `data/model/` so the app uses it.
- Update MODEL_GUIDE.md with what worked, what didn't and why.
- Keep grading it each week against ESPN in the Model tab's **How it did** section.

## 6. DGX Spark setup notes

- It's an **ARM64 (aarch64)** machine with NVIDIA's GB10 chip and 128 GB of memory shared between CPU and GPU. Check that each Python package installs on ARM64 with CUDA before relying on it (PyTorch, XGBoost, LightGBM).
- Copy the repo there with `git clone`, then build the data cache on the Spark (the app downloads nflverse data on first use) or copy `data/` across.
- Copy back only results: the experiment log and the final model files.
- The models are saved with scikit-learn 1.9.1. Retrain on the Mac, or match the version, before the app loads a model trained elsewhere.

## 7. What would count as success

- **Clear win:** better start/sit accuracy than ESPN in every held-out season, at most positions, and on the live 2026 weeks.
- **Useful win:** better overall, or better at specific positions (QB and TE look most promising from the current model's gains). The app can then use ours where it wins and ESPN's elsewhere.
- **Honest loss:** ESPN wins. The model plus ESPN as an input should still beat ESPN alone. If it doesn't, that's worth knowing too.

Weekly fantasy scores are mostly noise, so expect gains of a few percentage points on close calls, not dramatic ones.
