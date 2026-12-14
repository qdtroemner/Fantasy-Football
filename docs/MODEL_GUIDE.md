# How the matchup model works

A walkthrough of `fantasy/model.py`, written to teach the ideas as much as to document the code. Read it top to bottom once, then use the section headings as a reference.

## 1. The question, stated precisely

"Who should I start?" is vague. A model needs a number to predict. We predict:

> **residual = this week's fantasy points − the player's baseline**

The **baseline** (`base` in the code) is a blend of season average and last-3 average, pulled toward last season early in the year. It's what you'd guess knowing only the player's own history.

Why predict the residual instead of raw points? Raw points are mostly "is this player good?", and the model would spend its effort relearning that Ja'Marr Chase scores more than a backup tight end. The residual isolates what you asked about: **what the situation (opponent, Vegas, weather, role) adds or takes away**. Final projection = baseline + predicted residual.

## 2. Data, and the one rule you can't break

One row per player per game, 2012 to now (about 104,000 rows you can learn from). That includes **0-point games** for players who were on the field (in the snap counts) but never touched the ball. The box score only lists players with a stat, so without these a backup's quiet weeks would vanish and his average would look better than what you'd actually have gotten from him. Positions: QB, RB, WR, TE, K, D/ST.

**The rule: every input must be something you could have known before kickoff.** Breaking it is called **leakage**, and it's the most common way sports models look brilliant in testing and then fail. Examples of leakage:

- Using a defense's full-season points allowed to predict week 3. In week 3 you only knew weeks 1–2.
- Using a player's average that includes the game you're predicting.

How the code avoids it:

- `_shifted(...)` shifts each player's history by one game before any rolling average, so a row only sees earlier games. `s.shift(1).rolling(3).mean()` is "average of the 3 games *before* this one".
- `_asof(...)` builds opponent stats the same way: a defense's average over its earlier games this season.

**Shrinkage.** In week 2 a defense has one game of data, which is mostly noise. `_asof` blends this season with last season:

```
shrunk = (n × this_season_avg + 3 × last_season_avg) / (n + 3)
```

With n = 1 game, last season gets 75% of the weight; by week 9 (n = 8) this season gets 73%. The 3 (`SHRINK_GAMES`) is a judgment call you could tune. This is the same idea as a Bayesian prior: start with a reasonable belief and let data move you as it piles up.

## 3. Features (the inputs)

Listed in `FEATURES`, grouped:

| Group | Examples | Why |
|---|---|---|
| Role and health | snap %, expected share, depth, teammates out, teammates returning, injury report | Starter vs. backup. See section 3b. |
| Player history | baseline, last 3, last 8, std, last season, trend, target share, carry share | Role and form. Target share often predicts better than points. |
| Opponent | points allowed to this position (vs league), sacks, INTs, points and yards allowed | The "who they're playing" part |
| Opponent offense (for D/ST) | sacks taken, INTs thrown, fumbles, points scored | What a D/ST feeds on |
| Own team | points and yards per game | A good offense means more chances |
| Game | Vegas implied totals, spread, over/under, home, dome, division, rest, temperature, wind, week | Context |
| ESPN | ESPN's own projection for the game, and that minus the baseline | ESPN knows news we don't; see section 11 |
| Sleeper | Sleeper's own projection for the game, and that minus the baseline | A second expert: averaging experts beats any one; see section 11 |

**Vegas lines are a feature, not a cheat.** The implied team total is the betting market's estimate of how many points a team will score. Markets are very good at this because people lose money when they're wrong. That's why "Baseline + Vegas" is a tough benchmark, and why beating it at all matters.

## 3b. Starters, backups and injuries (`roles.py`)

Averages can't tell *why* a player scored. Emanuel Wilson in 2026 is the example that motivated this:

| Week | Wilson pts | Price | Charbonnet | Wilson's expected share |
|---|---|---|---|---|
| 2–3 | 9.2, 1.4 | playing | out | 8–30% |
| 4–7 | 27.0, 13.2, 5.2, 18.5 | **out** | out | 51–62% |
| 8 | **0.0** (0 snaps) | back | back | **33%** |

His average after week 7 said "10 points a game", but most of that came while he was covering. The fix is to give the model the context directly. For each team's **position room** (e.g. Seattle's RBs) in each game:

- **Usual role**: each player's average share of the room's touches (targets + carries; attempts + carries for QBs) and snap % so far this season. If he hasn't played yet this season, last season's role.
- **Teammates out** (`vac_share`): the usual roles of room-mates who played recently but aren't playing today. Work up for grabs.
- **Returning** (`ret_share`): the usual roles of room-mates who *are* playing today but missed some of the last 3 games. This is the Wilson week-8 signal: the backup's recent stats were earned while covering, and that work is about to go back.
- **Expected share** (`exp_share`): my usual role ÷ the sum of usual roles of everyone playing today. My slice of the pie.
- **Depth**: my rank in the room by usual role, among those playing (1 = starter).
- **Injury report**: my own status (Questionable/Doubtful/Out) and whether I missed practice.

**Is "who's playing today" leakage?** For past games we use who actually played. That's known before kickoff, because teams announce inactives 90 minutes before the game, so it's fair. For next week's games the app uses ESPN's live player statuses, then the NFL injury report and roster status (Out, Doubtful, IR, suspended = not playing). ESPN switches players to Out when inactives are announced, so a Questionable starter who sits is caught (the week 9 miss that prompted this: Deshaun Watson sat, and Shedeur Sanders scored 22.7 on a 1.2 projection). On game days the app recomputes projections every 30 minutes; otherwise Questionable players are assumed to play.

**What it bought** (same data, with vs. without these features, 2021–2025): start/sit on close calls went from 61.1% to 63.0%, and the average miss from 4.10 to 3.98 points. It improved every season, and expected share became the model's second most important input after the baseline. Week 9 projects Wilson at 6.8 against a baseline of 8.0, with Charbonnet at 8.7.

**Known gaps**: no week-1 depth information (we only learn roles from games played this season, or last season as a fallback); a backup's "usual role" includes his fill-in games, so it overstates his role a little when the starter returns (the returning feature partly corrects this); and a team's depth chart doesn't distinguish a planned committee from an injury fill-in.

## 3c. An experiment that didn't help: run/pass tendencies

The question: do teams run more against some defenses and throw more against others, and does knowing that help? `team_style()` builds, from team box scores (all as-of, earlier games only):

- **Own tendencies**: the offense's run rate (carries ÷ all plays), yards per carry, and yards per dropback.
- **Run funnel**: how much more often offenses run against this defense *than those same offenses usually do*. Comparing against each offense's own rate matters; otherwise a defense that happened to play run-heavy teams looks like one that gets run on.
- **Efficiency allowed**: yards per carry and yards per dropback allowed.
- **Expected run rate**: own run rate + opponent's funnel.

**Result** (same data, 2021–2025): start/sit 62.96% without, 62.85% with. That's slightly worse or tied in every season, and the average miss was unchanged. QB/WR/TE moved +0.2 to +0.3 and kickers −0.9, which is noise. So these features are *not* in the model. They're kept in `EXPERIMENTS` so you can re-test them:

```bash
.venv/bin/python -m fantasy.model backtest --compare "Run/pass"
```

**Why not, if the effect is real?** For RBs with a baseline of 8+ points, the run funnel does correlate with beating the baseline (r = 0.05), but more weakly than points allowed to RBs (0.08), which the model already has. And the funnel correlates 0.41 with that input and 0.38 with the Vegas spread. A defense that gets run on is usually one that allows RB points, or one whose team trails (and opponents run out the clock), and the model already knows both. New information has to be *new*, not just true.

That's a normal outcome. Most ideas don't survive an honest backtest, and keeping a feature that doesn't help only adds noise and a way to overfit. Ideas that would add genuinely new information here: neutral-situation pass rate from play-by-play (play-calling apart from game script), and pass-rush vs. pass-block matchups.

## 4. The algorithm: gradient-boosted trees

We use scikit-learn's `HistGradientBoostingRegressor`, the same family as LightGBM and XGBoost.

**A decision tree** asks a series of yes/no questions: "Is the implied total above 24.5? Is the opponent's points allowed to RBs above 1.1× league average?" Each leaf holds a prediction (e.g. "+1.8 points over baseline"). One tree is crude.

**Boosting** builds trees one after another. Tree 1 makes rough predictions. Tree 2 is trained on tree 1's *mistakes*, tree 3 on what's still wrong, and so on, 300 times (`max_iter`). Each tree only nudges the answer a little (`learning_rate=0.05`), so no single tree dominates. The sum is a flexible model that handles interactions ("high implied total matters more for QBs than for TEs") without you specifying them.

Why trees and not a neural network? On tables of mixed numbers with ~100k rows, boosted trees are typically as good or better, train in seconds, handle missing values natively (rookies have no "last season"), and don't need features scaled.

**Settings that control overfitting** (fitting noise instead of signal), in `HGB_PARAMS`:
- `min_samples_leaf=200`: a leaf must contain at least 200 games, so the model can't memorize one weird week.
- `max_leaf_nodes=31`: caps how complicated each tree gets.
- `l2_regularization=1.0`: shrinks extreme leaf values.

**Bagging** (`Bag`, `BAG = 5`). The projection is the average of five copies of the trees that differ only in their random seed, and each split only considers a random 60% of the inputs (`max_features`). Each copy makes slightly different mistakes, and averaging cancels some of them out. Worth about +0.14 on start/sit (section 11).

**Separate models per group** (`GROUPS`). The first version used one model for everyone. In the backtest, D/STs and kickers did slightly *worse* than the simple Vegas line, because 85% of the rows were skill players and the shared trees mostly served them. Splitting into Skill / K / D/ST (with smaller trees for the small groups) fixed it. This is the normal loop: build, measure, find the weak spot, change one thing, measure again.

## 5. Floors and ceilings: quantile loss

The projection model minimizes squared error, so it predicts the *average* outcome. For start/sit you also want risk.

**Quantile loss** trains a model to predict a percentile instead. With `quantile=0.2`, the loss penalizes predictions that are too high 4× less than predictions that are too low, which pushes the answer down to the point where 20% of outcomes fall below it. We train one for the 20th percentile (floor) and one for the 80th (ceiling), so **6 in 10 weeks should land between them**.

You can check whether they're honest: in the backtest, 21% of actual scores fell below the floor and 20% above the ceiling. That's called **calibration**, and it's good.

## 6. Testing it honestly: walk-forward validation

You can't test a model on games it trained on. You also can't shuffle all games randomly into train and test, because then 2023 week 5 is in training while 2023 week 4 is in testing, and the model quietly learns things about the future.

**Walk-forward** (`backtest`): to test 2023, train only on 2012–2022, then predict all of 2023. Repeat for 2021–2025. This mimics exactly how you'll use it: trained on the past, predicting next week.

**Competitors.** A model is only good relative to something simpler:
1. **Baseline**: the player's blended average.
2. **Baseline + Vegas**: a straight-line regression on baseline and implied totals (`_vegas_baseline`).

**Metrics** (`evaluate`):
- **MAE** (mean absolute error): average miss in points. Easy to read, but it rewards safe middle-of-the-road guesses.
- **Rank correlation**: within each position and week, does the model order players the same way they actually finished?
- **Start/sit accuracy** (`_pair_accuracy`): the one that matches your use. Take pairs of players at the same position in the same week whose baselines are within 3 points (the hard calls), and count how often the model picks the one who actually scored more. 50% is a coin flip. If a projection ties two players exactly, that counts as half right: a coin flip, not a miss. (This matters for ESPN, which projects many players at exactly 0. Counting ties as misses cost it about 0.8 points.)

## 7. Results (PPR, 2021–2025 average)

The current model (ESPN input, bagged trees, sequence model for QB/RB/WR/TE). Graded on the players ESPN projected (all but about 0.2%), so all four are compared on exactly the same rows:

| | Avg miss | Start/sit |
|---|---|---|
| Baseline | 4.19 | 58.0% |
| Baseline + Vegas | 4.22 | 59.7% |
| ESPN | 3.92 | 63.6% |
| **Model** | **3.90** | **64.6%** |

By position, start/sit (model vs ESPN): QB 63.8 vs 61.9, RB 68.4 vs 67.7, WR 65.7 vs 64.7, TE 68.8 vs 67.4, K 54.8 vs 53.5, D/ST 62.6 vs 61.5 (the Vegas line gets 62.9 there). Floor/ceiling calibration: 20% of scores fell below the floor and 20% above the ceiling.

2024 and 2025 appear here, but they were never used to choose anything. Section 11 has the stricter numbers: chosen on 2019–2023, then tested once on 2024–2026.

The version before ESPN (the role features from section 3b, single trees, ties counted as misses) got 63.0% and 3.98 here; it lost to ESPN by about 1.4 points.

(These numbers are on the dataset with 0-point games included, so they aren't directly comparable to the first version's 59.8%. Those quiet games add easy calls, like "the RB4 will score less than the RB1".)

How to read this:
- **The gains are real but modest**, which is what honest fantasy models look like. Weekly scores are mostly noise: a 2-yard touchdown is a coin flip the model can't see.
- **59.8% vs 56.4% on close calls** means that out of 100 tough start/sit decisions, the model gets about 3–4 more right than going by average. Over a season of lineup and waiver decisions, that adds up.
- **QBs gain the most** from the matchup, kickers the least. Kicking is close to random week to week.
- **It beats Vegas** in every season tested, so it's learning something beyond the betting line, mostly usage and opponent-by-position effects.

## 8. What it pays attention to

The Model tab shows **permutation importance**: shuffle one input's values across rows (destroying its information), and measure how much worse the predictions get. Big drop = the model relies on it.

For skill players, the top inputs are the baseline itself, recent averages, position, target share, carry share and the Vegas implied total. The baseline ranks first because the model learned to *correct* it: very high baselines tend to come down (a hot streak regresses) and low ones tend to come up. That's why "Model adj" in the app mixes matchup with regression to the mean.

Caution: importance shows what the model *uses*, not what *causes* points. Correlated inputs (implied total and over/under) split credit between them.

## 9. Using it every week

```bash
.venv/bin/python -m fantasy.model backtest            # re-evaluate (about 10 minutes; longer without a GPU)
.venv/bin/python -m fantasy.model backtest --compare  # also run without role features, to see what they add
.venv/bin/python -m fantasy.model train               # refit PPR, Half PPR and Standard (about 10 minutes)
```

The sequence model needs PyTorch (`pip install torch`). Without it everything still works, with trees only: about 0.2 points worse on start/sit. Its weights are saved apart from the trees (`data/model/gru_*.pt`), so the trees load either way. The saved models are pickled with scikit-learn 1.9.1, which `requirements.txt` pins. Keep the version matched wherever the app loads them.

Or click **Retrain** on the Model tab after Monday night's game. The app scores next week's games automatically (`predict_upcoming`), and My Team uses the projections for lineup suggestions and the "This week (model)" free-agent ranking.

**Grading it live.** The Model tab's **How it did** section compares each week's projections with what happened (`tracking.py`). Projections are saved whenever they're computed, and a game's rows freeze at kickoff, so you grade what the model said before the game. To be sure a week is captured, open the app (or run `.venv/bin/python -m fantasy.tracking snapshot`) on Sunday morning, after the injury reports are final. Weeks with nothing saved can be **reconstructed** by a model trained only on earlier weeks. A single week is a small sample, so judge it over several weeks, the same way the backtest uses five seasons.

`upcoming_rows` creates placeholder rows for next week's games with no stats, then runs the exact same feature code. Because every feature only looks at earlier games, the placeholders get the same inputs a real game would have had, so the model is applied exactly as it was tested.

## 10. Exercises and next steps

Ordered by how much I'd expect each to help:

1. ~~Injury and depth chart context~~ and ~~snap counts~~: done, see section 3b. Ideas to push it further: weight the usual role toward recent games, use last season's team depth for week 1, or add nflverse's weekly depth charts (`load_depth_charts`).
2. ~~Play-by-play features~~, ~~tuning the settings~~ and ~~ablation~~: done on the DGX Spark, see section 11. Play-by-play and tuning didn't help.
3. **Kickers and D/ST.** The plain Vegas line is as good as anything here. Try blending it in for those two groups only.
4. **Grade the live weeks.** The backtests say the model beats ESPN. Only projections saved before kickoff (section 9) can show it holds up in real use.

Good habits while experimenting: change one thing at a time, always compare against both baselines, and be suspicious of any big jump. A big jump is usually leakage.

## 11. Beating ESPN (the DGX Spark experiments)

The plan is in [TRAINING_PLAN.md](TRAINING_PLAN.md). Everything below is in `experiments/`, and every run is logged to `experiments/results.csv`, one row per experiment, test season, position and predictor.

### The benchmark

ESPN's public API still serves its weekly projections for past weeks (`fantasy/espn_proj.py`). Before trusting them as a benchmark we checked three things:

- **Were these the numbers ESPN showed before kickoff?** If ESPN had revised them after the games, they'd know about injuries that happened during a game. So we looked at regular starters who left a game early. ESPN projected them at 0.86× their baseline; our model, which can only see pre-game information, projected them at 0.88×. Both are a bit low because these players were more often on the injury report. The actual score was 0.09×. A projection revised after the fact would sit near that. It doesn't.
- **Byes and inactive players** get a projection of 0. Everything is graded only on players who played.
- **Coverage:** 99.8% of graded player-games have an ESPN projection.

The result: **ESPN beat our model**, 62.9% to 62.2% on close calls (2018–2023), mostly at RB, WR and TE.

### ESPN's projection as an input

ESPN knows things we don't: news, practice reports, depth-chart chatter, its analysts' judgment. So the model now gets ESPN's projection as an input, the same way it gets the Vegas lines. It doesn't have to beat ESPN from scratch; it learns *where ESPN is reliably off*.

Change one thing at a time (walk-forward, 2019–2023):

| Change | Start/sit vs ESPN |
|---|---|
| Old model | −0.56 |
| Train only on 2018+ (the years ESPN data exists) | −1.62 |
| …plus ESPN's projection | −0.22 |
| ESPN's projection, trained on all years from 2012 (ESPN left blank before 2018) | **+0.81** |
| Using ESPN as the baseline instead of ours | about the same as above |
| Adding ESPN's projected stat line (attempts, targets, TDs) | about the same as above |

Two lessons. Fewer training years cost about a point, with or without ESPN; the trees handle a blank input fine, so it was better to keep all the history. And the lead held up under every check we tried: different seeds, every close pair instead of a sample, dropping the players ESPN projected at 0. A placebo with *last week's* ESPN number lost the gain, so it comes from ESPN's current information, not something leaking in.

### What else was tried

The rule: choose settings on 2019–2021, then check the choice on 2022–2023. Out of hundreds of tries, the best one on any set of seasons is partly luck, so it has to hold up on seasons it wasn't chosen on.

- **Tuning the trees** (1,200 configurations for skill players, 300 each for K and D/ST, run in parallel on the Spark's CPU cores): the best configurations gained 0.2 to 2 points on 2019–2021 and 0.0 to 0.2 on 2022–2023. That's luck, not skill. The original settings stay. (XGBoost on the GPU was slower than scikit-learn on the CPU at this data size, and slightly worse.)
- **Play-by-play features** (red-zone and inside-10 shares, air-yard share, average depth of target, neutral-situation pass rate over expected, pace, pressure rate vs pass blocking, EPA allowed): −0.08. The same lesson as section 3c: target share and ESPN's projection already carry this information.
- **Baseline blend weights and `SHRINK_GAMES`** (1–6): all within ±0.12 of the current values.
- **Ablation** (remove one group of inputs): ESPN −1.75, player history −0.42, role and health −0.42, game context −0.34. The opponent group now adds nothing (+0.03) because ESPN's projection already prices in the matchup, but it still helps D/ST, so it stays.

### The sequence model (`fantasy/seq.py`)

Trees see each player through summary numbers: last-3 average, season average, target share. A **GRU** (a kind of recurrent neural network) reads the player's last 10 games one at a time, in order: points, targets, carries, yards, snap share, Vegas total, how long ago each game was. It also gets the same inputs as the trees for the game being predicted. It learns its own summaries, like "his targets have climbed three weeks in a row".

On its own it's no better than the trees (+0.11, within noise). The point is the **blend**: averaged 50/50 with the trees it gains +0.30, better in all five seasons. Two models that make *different* mistakes cancel some of them out. As a control, averaging five tree models gained only +0.14. A GRU reading the game history differs more from the trees than one tree model differs from another, so its errors are less alike.

How the network is trained without peeking: to predict season S it trains on seasons before S. The number of training passes (epochs) is chosen by training on seasons before S−1 and stopping when season S−1 stops improving. Inputs are scaled with numbers from the training seasons only. A test changed the points of 2,000 random games and confirmed that only *later* games' inputs moved.

### The one-time test

With everything chosen on 2019–2023, the final recipe was run **once** on 2024, 2025 and 2026 (weeks 1–13):

| Close start/sit calls | 2024–26 | 2024 | 2025 | 2026 |
|---|---|---|---|---|
| ESPN | 65.76 | 66.32 | 65.41 | 65.42 |
| Old model | 64.35 | 64.93 | 64.25 | 63.60 |
| **Model** | **66.40** | **66.83** | **66.29** | **65.90** |

(These count every close pair, so they're about 1.5 points higher than section 7's capped sample.)

The model is ahead by +0.64 (standard error 0.14). It's ahead in every season and at every position, though at QB, K and D/ST the lead is within noise. When the model and ESPN order a pair differently, the model is right 52.4% of the time. ESPN still has a slightly lower average miss (3.89 vs 3.91), the secondary metric.

The edge was +1.02 on the tuning seasons and +0.64 here. Expect that kind of shrinkage whenever you pick the best of many tries: part of any winner's margin is luck.

**Still to prove:** live weeks. The model uses ESPN's projection fetched just before it projects, so the saved pre-kickoff snapshots (section 9) are the real test from week 14 of 2026 on.

### More data: every other nflverse source, and older seasons

To check whether the model is missing useful history, every nflverse dataset it didn't use was downloaded (`experiments/extra_data.py`, saved under `data/extra/`). Each was turned into pre-game inputs and correlated with points and with what E3 still misses (`experiments/correlations.py`, 2012–2023 only).

| Source | Seasons | Strongest link to points | Link to E3's misses |
|---|---|---|---|
| FantasyPros weekly expert rank | 2020+ (Fridays, ~15 weeks a year) | −0.67 to −0.73 (RB/WR/TE) | ~0 |
| Expected fantasy points (ffverse `ff_opportunity`) | 2006+ | 0.47–0.63 | +0.04 to +0.05 for points *over* expected (RB, WR) |
| Box score extras (EPA, air yards, first downs, WOPR, ...) | 1999+ | 0.6 for target and carry volume | +0.04 for receiving/rushing EPA |
| Routes-run stand-in (on field for dropbacks; participation) | 2016–2025 | 0.60 (TE) | ~0 |
| Depth charts | 2001–2024 | −0.49 (QB) | ~0 (timing of each chart unknown) |
| Next Gen Stats, PFR advanced | 2016+, 2018+ | small | none above noise |
| Age, draft pick, combine | all | −0.2 to −0.37 for draft pick | none above noise |

For points, correlations are rank (Spearman). For E3's misses, they're Pearson: misses are skewed, so a rank correlation picks up the skew instead of bias. E3's *average* miss is about 0 at every projection level.

Two things were then tested in the model, both against E3's bagged trees with E's inputs, walk-forward on 2019–2023, all close pairs:

- **Expected points and points over expected** (last 3 and last 8 games), with and without EPA: **+0.02 (SE 0.04)** and +0.01 (SE 0.04). No gain. Volume and ESPN's projection already carry the opportunity side, and points over expected is mostly noise that the model rightly ignores.
- **Training from 2006 or 1999 instead of 2012:** +0.05 (SE 0.05) and +0.04 (SE 0.05). Not a real gain. The step-2 loss from cutting training to 2018+ (−1.05) came from losing six seasons of the *same* kind of data. The added 1999–2011 seasons have no snap counts or ESPN projection, and no injury reports before 2009 (those rows read "not on the report" rather than "unknown"). By position, K (+1.0) and QB (+0.4) leaned positive, but neither clears its noise, and picking positions after seeing the results would be fitting the luck.

**Conclusion:** the model already uses the history that matters. Seasons before 2012 and the extra sources add rows and columns but no information E3 doesn't already have. The GRU got the same test, since sequence models often gain more from extra data than trees do (`experiments/more_seasons_gru.py`, skill positions). Snap share, missing before 2013, was filled with the position's 2013–2018 average so older games don't read as 0% snaps. Training from 1999 instead of 2012 gave **+0.07 (SE 0.05)** for the GRU alone and **+0.02 (SE 0.04)** for E3's 50/50 blend with the trees; from 2006, −0.02 and +0.00. Nothing there either.

### Teammates, the QB, game script, and per-position models

Four more ideas, each added on its own to E3's trees and graded on 2019–2023, all close pairs (`experiments/step4_context.py`, features in `experiments/context_features.py`):

| Change | vs E trees | SE |
|---|---|---|
| **QB fingerprint**: this game's starter's depth of throw, deep-ball rate, CPOE, EPA, yards/attempt, TD/INT/sack/scramble rates, where his targets go (WR/TE/RB), designed runs, experience; a QB-change flag; the receiver's fit (his depth of target vs the QB's, the QB's share to his position) and his share and points with this QB before | −0.01 | 0.05 |
| **Game script**: each player's share of the team's targets and carries when leading by 8+, trailing by 8+, or close; lead-minus-trail tilt × this game's spread; garbage-time and second-half shares | −0.03 | 0.03 |
| **Team context**: team dropbacks, runs, passing and rushing yards, TDs, red-zone trips and plays per game; how concentrated targets and carries are; biggest teammate's target share | −0.05 | 0.03 |
| **Separate QB / RB / WR / TE models** instead of one shared skill model | **−0.29** | 0.07 |

None of the three feature sets helps, not even for receivers in weeks their team's starting QB changed, where the QB fingerprint should matter most: 66.82% with it vs 66.83% without. The QB's quality is already in the Vegas total and ESPN's projection, both set after the QB news, and the receiver's own recent target share already reflects his role.

Separate per-position models are clearly worse. Each one sees a quarter of the data, and the shared model can already split on position (or on target share, attempts and carries, which identify the role) wherever the positions really differ. That's why its rules for a WR and an RB can differ without being separate models.

The "starting QB" is who actually started. He was ESPN's highest-projected QB on his team in 98.9% of 2018–2023 team-games and 95.3% of QB-change weeks (several of the misses are weeks where ESPN's saved projections are 0), so that leaks very little.

### Training windows: refit every week

Does the model gain from training only on the games right before each test week? Here each 2019–2023 test week got its own models, fitted only on games before that week (269 fits, `experiments/window_test.py`). E3's bagged trees, all close pairs, compared with one model per season:

| Training data for each test week | vs one model per season | SE |
|---|---|---|
| Every game before the week (adds the season's earlier weeks, as the app does) | +0.04 | 0.04 |
| Only the 3 seasons before the week | **−0.24** | 0.07 |
| Every game before, each season back weighted half as much | **−0.25** | 0.08 |

Adding the current season's earlier weeks changes nothing, even late in the season (weeks 13–18: +0.00). Dropping or down-weighting older seasons clearly hurts, at every stage of the season. So season-to-season drift isn't what limits the model: its inputs (shares, Vegas lines, ESPN's projection) already adjust to each season, and the older games still teach it how those inputs relate to points. The app's habit of retraining through the latest week is fine, and there's no reason to drop old seasons.

### Where the model loses, weather, predicting the parts, ranking, and other experts

**Error analysis** (`experiments/error_analysis.py`, diagnostic only). E3's 2019–2023 predictions were split into 30 segments: week of the season, rookies, first game back, injury report, teammates out, QB change, spread and total, wind, rain/snow, cold, projection size, and position. The model beats ESPN in every segment, and in both 2019–21 and 2022–23 separately, so there's no weak spot to target. **FLEX calls** (RB vs WR vs TE pairs within 3 points of baseline) are as good as same-position calls: +1.0 over ESPN (SE 0.13), in both halves. The one consistent bias: in rain or snow both the model and ESPN project about 0.5 points too high.

Then, each tested against E3's bagged trees on 2019–2023, every close pair:

| Change | vs trees | SE |
|---|---|---|
| Temperature and wind removed | −0.04 | 0.03 |
| Play-by-play game weather (temperature, wind, rain/snow) instead of the schedule's | −0.02 | 0.03 |
| ... plus each player's and his QB's results in earlier bad-weather games | −0.03 | 0.03 |
| Predicted targets, carries, yards, TDs, INTs and team points as inputs (stacked, out of time) | +0.02 | 0.03 |
| Predicted team points only | +0.03 | 0.02 |
| The parts combined through PPR scoring, alone | −0.58 | 0.08 |
| Pairwise ranking objective (XGBoost rank:pairwise), alone | −0.48 | 0.08 |
| Ranker averaged with the trees | −0.04 | 0.04 |
| + FantasyPros weekly expert consensus rank (2020 on) | +0.01 | 0.02 |
| **+ Sleeper's weekly projection** | **+0.21** | **0.05** |

- **Weather.** Better weather data trims the rain/snow bias (−0.26 to −0.18 points in bad-weather games) but doesn't change how close pairs are ordered: bad weather hits both players in a pair, and the Vegas total already prices it in. Note that the schedule's temperature and wind are recorded after the game (upcoming outdoor games are blank). That mismatch between training and live use costs nothing measurable.
- **Predicting the parts.** The parts combined through scoring correlate 0.70 with points, a shade better than ESPN, but as inputs they add nothing the model doesn't already see. Our own team-points prediction correlates 0.31 with actual team points, and the Vegas implied total 0.40.
- **Ranking.** Learning the order directly from every pair in a position-week is noisier than predicting points.
- **Sleeper** ([its public API](https://api.sleeper.app), weekly projections back to 2018; `experiments/sleeper_proj.py`) passed the same revision checks as ESPN. Its accuracy alone is about ESPN's (correlation 0.663 vs 0.666). For starters who left a game early, it projected 0.98× their baseline (ESPN 0.97×, actual 0.22×). Its archive drops players ruled out before kickoff exactly as ESPN's does. Averaging ESPN and Sleeper beats ESPN alone by 0.73, the classic gain from combining experts.

**E3 + Sleeper** (`experiments/e3_sleeper.py`): the full recipe (trees + GRU) rebuilt with Sleeper's two inputs, against E3 rebuilt in the same run: **+0.19 (SE 0.05)**. It's ahead in all five seasons, by 0.01 to 0.32, and in both halves (+0.12, +0.28). Most of the gain comes through the trees (+0.15 with Sleeper in the trees only). This is the first change since E3 to clear the bar (more than 2 SEs, and not losing in most seasons).

**Shipped** (`fantasy/sleeper_proj.py`): Sleeper's projection is now a model input in all three scorings (Sleeper gives Half PPR and Standard points directly), fetched live for the upcoming week like ESPN's, and shown next to ESPN's in the projections table. 2024–2026 was the one-time test and has been used, so this gain is measured on the tuning seasons only; the saved pre-kickoff snapshots from week 15 of 2026 on are its live record.
