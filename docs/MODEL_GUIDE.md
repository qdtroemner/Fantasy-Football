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
- **Start/sit accuracy** (`_pair_accuracy`): the one that matches your use. Take pairs of players at the same position in the same week whose baselines are within 3 points (the hard calls), and count how often the model picks the one who actually scored more. 50% is a coin flip.

## 7. Results (PPR, 2021–2025 average)

| | Avg miss | Start/sit |
|---|---|---|
| Baseline | 4.17 | 57.8% |
| Baseline + Vegas | 4.21 | 59.6% |
| Model without role features | 4.10 | 61.1% |
| **Model** | **3.98** | **63.0%** |

By position, start/sit: QB 62.2% (vs 54.2% baseline), RB 65.8%, WR 63.3%, TE 66.7%, D/ST 62.4% (Vegas line 62.9%, a tie), K 54.9%. Floor/ceiling calibration: 21% of scores fell below the floor and 19% above the ceiling.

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
.venv/bin/python -m fantasy.model backtest            # re-evaluate (about 2 minutes)
.venv/bin/python -m fantasy.model backtest --compare  # also run without role features, to see what they add
.venv/bin/python -m fantasy.model train               # refit PPR, Half PPR and Standard (about 4 minutes)
```

Or click **Retrain** on the Model tab after Monday night's game. The app scores next week's games automatically (`predict_upcoming`), and My Team uses the projections for lineup suggestions and the "This week (model)" free-agent ranking.

**Grading it live.** The Model tab's **How it did** section compares each week's projections with what happened (`tracking.py`). Projections are saved whenever they're computed, and a game's rows freeze at kickoff, so you grade what the model said before the game. To be sure a week is captured, open the app (or run `.venv/bin/python -m fantasy.tracking snapshot`) on Sunday morning, after the injury reports are final. Weeks with nothing saved can be **reconstructed** by a model trained only on earlier weeks. A single week is a small sample, so judge it over several weeks, the same way the backtest uses five seasons.

`upcoming_rows` creates placeholder rows for next week's games with no stats, then runs the exact same feature code. Because every feature only looks at earlier games, the placeholders get the same inputs a real game would have had, so the model is applied exactly as it was tested.

## 10. Exercises and next steps

Ordered by how much I'd expect each to help:

1. ~~Injury and depth chart context~~ and ~~snap counts~~: done, see section 3b. Ideas to push it further: weight the usual role toward recent games, use last season's team depth for week 1, or add nflverse's weekly depth charts (`load_depth_charts`).
2. **Play-by-play features** (`load_pbp`): opponent pressure rate, coverage tendencies, red-zone usage. This is where the DGX Spark starts to help: play-by-play is millions of rows.
3. **Tune the settings.** Try `min_samples_leaf` in 50–400, `learning_rate` 0.02–0.1, `SHRINK_GAMES` 1–6, and keep whatever wins on start/sit across seasons. Tuning on one season only overfits to that season. The DGX can run hundreds of these backtests at once.
4. **Ablation.** `backtest --compare` already does this for the role features. Remove one feature group at a time and re-run the backtest. If accuracy doesn't drop, the group isn't pulling its weight. This is the best way to build intuition for what matters.

Good habits while experimenting: change one thing at a time, always compare against both baselines, and be suspicious of any big jump. A big jump is usually leakage.
