# Draft model (season-long, preseason)

A separate model from the weekly projections: it rates players **before week 1** for a season-long PPR draft and
is tested by mock-drafting every season since 2014 against a room that drafts by real ADP. Nothing in `fantasy/`,
`app.py` or `data/model/` is touched; everything lives in `draft/` and `data/draft/`.

## Data (all known before kickoff)

| Piece | Source | Seasons |
|---|---|---|
| Player pool | nflverse week-1 rosters (QB/RB/WR/TE on the 53, IR/PUP/suspended included), plus players who joined by week 10 if the market ranked them (suspensions, holdouts) | 2012-2026 |
| Prior-season usage | nflverse weekly stats: points, per-game volume, target/carry/air-yard shares, efficiency, EPA, snap share, expected points from usage (ffopportunity) and points over expected, late-season form | from 1999 |
| History | S-2 / S-3 points per game and games, career games/points, best season | |
| Player | age on Sept 1, years in the league, NFL draft pick, height/BMI | |
| Team context | team's previous pass/run volume, targets and carries left behind by departed teammates, teammates' points at his position, top-100 rookies added at his position, the expected starting QB (the team's highest-drafted QB) and his previous season | |
| Market | Fantasy Football Calculator ADP, 12-team PPR, last days before week 1 (`draft/adp.py`) | 2010-2026 |
| Expert consensus | FantasyPros preseason PPR ECR, last snapshot before kickoff (`draft/ecr.py`) | 2020-2026 |
| Outcome | PPR points over fantasy weeks 1-17 (2026: weeks played so far) | |

Leaks closed: the week-1 starting QB and game-day inactive lists (known only on game day) are not used. The 2026
ADP window ran a few days past the 2026 kickoff, so 2026's market had a little extra information.

## Models (walk-forward: each season uses only earlier seasons)

- `pred_mkt`: the market alone; ADP position rank turned into points per position.
- `pred_stats`: bagged gradient-boosted trees on the stats/context above, no market.
- `pred_full`: the same trees with ADP as inputs.
- `pred_resid`: the market plus trees (10 bags) fitted to what the market got wrong. **This is the one to use.**

## How it's judged

1. **Close calls**: same-position pairs within 12 ADP picks. The market's earlier pick outscores the later one only
   52-54% of the time (close picks are near coin flips).
2. **Mock drafts** (`draft/sim.py`): 12 teams, QB/2RB/2WR/TE/FLEX + 6 bench, snake. Eleven opponents draft by ADP
   with each player's real spread in drafts. Our team drafts from every slot, 100 random rooms each, and every team
   is scored on actual weekly points with its best lineup each week (weeks 1-14). Strategies are compared to drafting
   straight down ADP from the same slot in the same rooms.

Strategies were chosen on 2014-2021 and confirmed on 2022-2025. 2026 is reported separately (weeks 1-14).

## Results

Points per 14-week season over drafting straight down ADP from the same slot in the same rooms (12 teams,
100 rooms per slot). Title = most points in the league; top 4 = playoff spot. Odds are 2014-2025.

| Strategy | 2014-21 | 2022-25 | 2026 (wk 1-14) | Seasons ahead (2014-25) | Most points | Top 4 |
|---|---:|---:|---:|---:|---:|---:|
| Draft straight down ADP (baseline) | 0 | 0 | 0 | - | 11.4% | 40.2% |
| **Model breaks ties: best of the top 2 left by ADP** | **+22** | **+28** | **+9** | **12 of 12** | **14.5%** | **46.8%** |
| Same, top 2 early and top 4 from round 7 | +26 | +39 | +2 | 11 of 12 | 15.3% | 48.2% |
| Model picks from the top 3 by ADP | +15 | +28 | -16 | 10 of 12 | 13.5% | 45.6% |
| Model picks from the top 5 by ADP | -3 | +23 | -35 | 9 of 12 | 11.6% | 41.5% |
| ADP decides the position, model picks the player | -34 | +7 | -202 | 5 of 12 | 5.8% | 32.2% |
| Draft fully by the model | -97 | +47 | +21 | 6 of 12 | 5.9% | 29.1% |
| Value over replacement from the model | -5 | -85 | +43 | 4 of 12 | 8.5% | 30.0% |
| Zero RB (ADP, no RB before round 5) | -18 | -29 | -55 | 3 of 12 | 8.1% | 33.7% |
| ADP, no QB before round 8 | -7 | -12 | 0 | 5 of 12 | 10.7% | 38.3% |
| ADP, RBs in rounds 1 and 2 | -6 | +9 | +8 | 5 of 12 | 11.5% | 40.6% |
| ADP, a TE by round 3 | +18 | +2 | -10 | 6 of 12 | 12.6% | 43.0% |
| FantasyPros expert rankings straight down (2020 on) | -2 (2020-21) | -8 | -177 | 4 of 6 | 11.3% | 37.9% |

What this says:

- **Small, steady edge from breaking near-ties.** On the clock, look at the two best players left by ADP and take the
  one the model rates higher (compared in market-equivalent terms, so an RB and a WR compare fairly). It came out
  ahead in every season from 2014 to 2026, about +20-28 points over 14 weeks (+1.5-2 a week). The chance of a top-4
  finish went from 40% to 47%, and of the most points from 11.4% to 14.5%.
- **Bigger departures from ADP lose.** Drafting fully by the model, by value over replacement, or re-sorting players
  within a position all lose points on average, with huge swings. The model knows less than the market about camp
  news, depth charts and injuries; it adds value only where the market is nearly indifferent.
- **The edge is picking the player, not the position.** The model rates RBs about 11 points above their market price
  and WRs about 2. Removing that lean kept most of the gain in a test on the 5-bag model (+29 in 2014-21, +13 in 2022-25); the lean on its own
  loses 32 a season (`draft/tilt_test.py`).
- **Positional rules don't help.** Zero RB cost about 20-30 points a season; waiting on QB until round 8-10 cost 7-23.
  The market's positional timing is about right.
- **Versus experts, no edge.** In a room that drafts by FantasyPros expert rankings (2021-2026), the tie-break averaged
  about -6 a season. The model learned where casual ADP is wrong, and the experts already fix most of that.
- **Close calls by count.** Within 12 ADP picks at one position, the earlier ADP pick outscores the later one only
  52-54% of the time. The model's favorite won 57% in 2014-21 but 53% (vs 54%) in 2022-25; it still gains points
  there because its wins tend to be bigger.
- **Market mispricing that held in both eras** (`draft/market_gaps.py`): only one. WRs aged 28+ scored about 11 points
  below their draft slot in both 2013-19 and 2020-25. Old RBs, rookies, TD regression, players coming back from injury,
  vacated targets: each flipped sign between eras or was noise.

Tuning (`draft/tune.py`): shallower trees, slower learning, per-game targets, half-strength residuals and a 10-bag
average all land within noise of each other (+17 to +27 in 2014-21). The 10-bag version was kept as plain variance
reduction.

## Using it

```bash
.venv/bin/python -m draft.dataset     # player-season table      -> data/draft/players.parquet
.venv/bin/python -m draft.ecr         # + FantasyPros ECR        -> players_ecr.parquet
.venv/bin/python -m draft.adp         # + ADP (downloads)        -> players_full.parquet
.venv/bin/python -m draft.model       # walk-forward predictions -> preds.parquet
.venv/bin/python -m draft.run_sim 40  # mock drafts vs ADP
.venv/bin/python -m draft.board 2026  # draft board              -> board_2026.csv
```

For a 2027 draft, the pieces that don't exist yet are August data: 2027 rosters (the pool reads week-1 rosters, so it
needs a preseason-roster fallback), and Fantasy Football Calculator's 2027 ADP. Once the 2026 season is final, the
model trains on 2012-2026 as is.

Limits: one league format (12-team PPR, one QB); no waivers or trades, which matter a lot in real leagues; the
simulated opponents follow ADP with each player's real spread but no positional runs or homer picks; 2026's ADP
window ran a few days past kickoff.

