# Fantasy Splits

Situational fantasy football splits: how players score against tough or soft defenses, at home or away, as favorites or underdogs, and how much their weekly positional finish swings from game to game.

## Run

```bash
uv venv .venv && uv pip install --python .venv -r requirements.txt
.venv/bin/streamlit run app.py
```

### ESPN league (optional)

Put your league's defaults in `.streamlit/secrets.toml` (git-ignored):

```toml
[espn]
league_id = 123456
espn_s2 = "..."   # private leagues only: browser dev tools → Application → Cookies → espn.com
swid = "{...}"    # private leagues only; also used to find your own team
```

You can switch leagues in the sidebar's "ESPN league" section. Player tables then get a "Fantasy team" column (FA = free agent, ★ = your team), and "Show players" filters them. Rosters refresh every 15 minutes.

Data comes from [nflverse](https://github.com/nflverse) via `nflreadpy` and is cached as parquet files in `data/`. The current season re-downloads every 6 hours.

## Definitions

- **Finish**: the player's rank among all players at the same position that week (1 = top scorer).
- **Opponent rank**: the opposing defense's rank by fantasy points allowed per game to that position (1 = allows the fewest = toughest). It can use the full season (hindsight) or only the games before that week.
- **Tiers**: Tough is 1–10, Average is 11–22, Soft is 23–32.
- **Avg rank jump**: the average absolute change in finish between one game and the next. Low means steady, high means boom or bust.
- **Team QB**: the team's starting QB in that game, from nflverse schedules. Dotted lines on the Player charts mark QB changes.
- **Offensive coordinator / play-caller**: from `fantasy/coordinators.csv`, compiled from Wikipedia team-season pages and ESPN's yearly play-caller articles. Each row applies from `start_week` until the team's next row. Edit it when a team changes coordinators mid-season.
- **Kicker scoring** (ESPN default): FG 0–39 = 3, 40–49 = 4, 50+ = 5, any missed FG = −1, XP = 1, missed XP = −1.
- **D/ST scoring** (ESPN default): sack 1, INT 2, fumble recovery 2, TD 6, safety 2, blocked kick 2, plus points-allowed and yards-allowed tiers (see `fantasy/data.py`). Points allowed is the opponent's final score.
- **D/ST opponent tier**: offenses ranked by the D/ST points they give up (1 = toughest offense to face).
- **Target share**: a player's targets divided by all of the team's targets. "Share when active" only counts games the player appeared in. The Team tab can filter by starting QB and to games a given player played.
- **Rising floor** (Leaderboards): floor = mean − standard deviation of a player's points over their last N games (default 4). Players are ranked by the slope of that floor across the season; "Steadiness R²" shows how straight the climb is and "Weeks up %" how often it rose. Needs N + 2 games.
- **My Team** (needs an ESPN league): Value = average of season and last-3 points per game. Proj = Value scaled up to ±20% by how many points the next opponent allows to the position, 0 on a bye or when ESPN lists the player OUT, Doubtful, IR or suspended. The best lineup fills your league's starting slots by Proj, dedicated positions first and flex spots last. Free agent upgrades compare Value against your weakest healthy, non-IR player at each position.
- **Team tab**: the League overview ranks every team's offense or defense by box-score stats (totals or per game). Click a row to open the team. “Who accounts for each stat” splits any of those stats across that team's players. Yds allowed = opponents' passing yards minus sack yards plus rushing yards.
- **Matchup model** (Model tab): gradient-boosted trees (five averaged) that predict how far each player will beat or miss their baseline, with 20th and 80th percentile floor and ceiling. ESPN's and Sleeper's own weekly projections are inputs (both fetched live before each projection, no league or login needed), and for QB/RB/WR/TE the trees are averaged with a sequence model (a GRU over the player's last 10 games; needs PyTorch, otherwise trees only). Tested once on 2024–2026, it beat ESPN on close start/sit calls, 66.4% to 65.8%. The backtest and How it did sections grade ESPN alongside the model. It accounts for starter vs. backup and injuries (snap counts, teammates out or returning, the weekly injury report), and players listed Out, Doubtful or on IR project to 0. Train with `.venv/bin/python -m fantasy.model train` (or the Retrain button) and evaluate with `.venv/bin/python -m fantasy.model backtest`. When trained, My Team uses its projections. The Model tab's **How it did** section grades each week's projections against actual points: projections are saved automatically before kickoff whenever they're computed, and **Reconstruct past weeks** fills earlier weeks. See `docs/MODEL_GUIDE.md`.
- **Scouting report** (Player tab, bottom): plain-language findings plus tabs for this week's situation (his own average at home/away, favored/underdog and against defenses similar to the next opponent (within ±0.5 SD of its points allowed to the position, widening to ±1.25 until it holds 5 games, blended with the league-wide matchup effect and replaced by it when he has too few games against defenses that extreme), with his current team only, plus a five-band defense breakdown, each split shrunk toward his average when it rests on few games, plus look-alike games matching two of the three), role trend (snap %, target and carry share, earlier games vs last 3), big vs bad weeks (best third of games vs worst third on targets, snaps, TDs, pass volume, opponent rank, Vegas), game script (target and carry share when trailing by 8+, within 7, leading by 8+), points by quarter, target competition, a split check (median, average without the best game, and ranks known at the time) and defense vs. position split into rushing and receiving for any defense, season and week range. Game script and quarters come from nflverse play-by-play.
- **Bust %**: weeks finishing worse than QB24, RB36, WR36 or TE24.

## Layout

- `fantasy/data.py`: loads stats and schedules and joins them (venue, spread, implied total, result, roof).
- `fantasy/analysis.py`: defense ranks, weekly finishes, splits, volatility metrics and leaderboards.
- `fantasy/model.py`: matchup model features, training, walk-forward backtest and weekly scoring.
- `fantasy/tracking.py`: saves each week's projections before kickoff, reconstructs past weeks, and grades them (Model tab, How it did).
- `fantasy/roles.py`: starter/backup and availability features from snap counts, injury reports and roster status.
- `docs/MODEL_GUIDE.md`: how the model works, written to teach.
- `docs/TRAINING_PLAN.md`: the plan for beating ESPN's weekly projections (benchmark, ESPN as an input, DGX Spark experiments).
- `fantasy/scouting.py`: the Player tab's scouting report (usage trend, big vs bad weeks, game script, points by quarter, split check, defense rushing/receiving splits, injury history).
- `fantasy/myteam.py`: projections, best lineup, league position strength and free-agent upgrades.
- `fantasy/espn.py`: fetches ESPN league rosters and maps them to nflverse player IDs.
- `fantasy/espn_proj.py`: ESPN's weekly projections (2018 on), cached as `data/espn_proj_{season}.parquet`; the upcoming week is re-fetched live.
- `fantasy/sleeper_proj.py`: Sleeper's weekly projections (2018 on, public API), cached as `data/sleeper_proj_{season}.parquet`; the upcoming week is re-fetched live.
- `fantasy/seq.py`: the sequence model (GRU) blended with the trees for QB/RB/WR/TE.
- `experiments/`: the DGX Spark experiments behind the current model (benchmark against ESPN, ESPN as an input, sweeps, play-by-play features, sequence model, ablation, the one-time 2024–2026 test). Every run is logged in `experiments/results.csv`; see MODEL_GUIDE section 11.
- `fantasy/coordinators.csv`: offensive coordinators and play-callers by team, season and week (2018–2026).
- `app.py`: Streamlit UI with the My Team, Model, Player, Compare, Team, Rankings, Kickers, D/ST, Leaderboards and Defense vs. position tabs.
