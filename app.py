"""Fantasy football situational-splits explorer. Run with: streamlit run app.py"""

from datetime import date

import json
from concurrent.futures import Future, ThreadPoolExecutor

import matplotlib.colors
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fantasy import analysis as an
from fantasy import data
from fantasy import espn
from fantasy import model
from fantasy import myteam
from fantasy import roles
from fantasy import scouting
from fantasy import tracking

st.set_page_config(page_title="Fantasy Splits", page_icon="🏈", layout="wide")

today = date.today()
CURRENT_SEASON = today.year if today.month >= 9 else today.year - 1
PLAYER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, fixed order
TIER_COLORS = {"Tough (1-10)": "#e34948", "Average (11-22)": "#a3a29c", "Soft (23-32)": "#2a78d6", "Unknown": "#d6d5cf"}


@st.cache_data(show_spinner="Loading nflverse data…")
def load(seasons: tuple[int, ...]) -> pd.DataFrame:
    return data.load_all(list(seasons), CURRENT_SEASON)


@st.cache_data
def prepare(seasons: tuple[int, ...], scoring: str, as_of: bool, playoffs: bool) -> pd.DataFrame:
    log = load(seasons)
    if not playoffs:
        log = log[log["season_type"] == "REG"]
    return an.enrich(log, data.SCORING[scoring], as_of)


@st.cache_data(ttl=900, show_spinner="Loading league rosters…")
def load_league(league_id: str, espn_s2: str, swid: str) -> dict:
    """League name, rosters, teams, lineup slots and scoring. Errors come back as text so a bad cookie
    doesn't stop the app."""
    empty = {"name": "", "roster": pd.DataFrame(), "teams": pd.DataFrame(), "slots": {}, "rec_pts": None, "error": ""}
    if not league_id.strip():
        return empty
    try:
        league = espn.fetch_league(league_id, CURRENT_SEASON, espn_s2, swid)
    except espn.LeagueError as e:
        return empty | {"error": str(e)}
    return {"name": espn.league_name(league), "roster": espn.rosters(league, swid), "teams": espn.teams(league, swid),
            "slots": espn.lineup_slots(league), "rec_pts": espn.reception_points(league), "error": ""}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    seasons = st.multiselect("Seasons", list(range(CURRENT_SEASON, 2017, -1)), default=[CURRENT_SEASON, CURRENT_SEASON - 1])
    scoring = st.radio("Scoring", list(data.SCORING), horizontal=True)
    rank_mode = st.radio(
        "Opponent rank based on",
        ["Full season (hindsight)", "Games before that week"],
        help="Opponent rank = fantasy points that defense allows per game to the player's position "
             "(1 = allows the fewest = toughest). 'Games before that week' uses only what was known at "
             "the time, so week 1 games are 'Unknown'.",
    )
    playoffs = st.checkbox("Include playoffs", value=False)

    try:  # .streamlit/secrets.toml is optional
        defaults = st.secrets.get("espn", {})
    except Exception:
        defaults = {}
    with st.expander("ESPN league", expanded=False):
        league_id = st.text_input("League ID", str(defaults.get("league_id", "")), key="league_id",
                                  help="The leagueId= number in your ESPN league URL")
        espn_s2 = st.text_input("espn_s2", defaults.get("espn_s2", ""), key="espn_s2", type="password",
                                help="Private leagues only. Browser dev tools → Application → Cookies → espn.com")
        swid = st.text_input("SWID", defaults.get("swid", ""), key="swid", type="password",
                             help="Private leagues only. Includes the curly braces. Also used to find your team.")
    show = st.radio("Show players", ["All", "Free agents", "My team", "Rostered"], horizontal=True, key="show",
                    help="Applies to the player tables. Rosters are this season's, from your ESPN league.")
    league = load_league(league_id, espn_s2, swid)
    league_roster = league["roster"]
    if league["error"]:
        st.warning(league["error"])
    elif league["name"]:
        st.caption(f"League: **{league['name']}** · {len(league['teams'])} teams · refreshes every 15 min")
    st.caption("Data: nflverse (refreshes every 6h for the current season).")

if not seasons:
    st.info("Pick at least one season.")
    st.stop()

full = prepare(tuple(sorted(seasons)), scoring, rank_mode.startswith("Games"), playoffs)
df = full[full["position"].isin(data.FANTASY_POSITIONS)]
kdf = full[full["position"] == data.KICKER]
dstdf = full[full["position"] == data.DST]
players = an.player_index(df)
avg_pts = df.groupby("player_id")["pts"].mean()
players = players.assign(avg=avg_pts).sort_values("avg", ascending=False)
owners = espn.ownership(league_roster, an.player_index(full))
have_league = not owners.empty


def owner_label(pid: str) -> str:
    if not have_league:
        return ""
    if pid not in owners.index:
        return espn.FREE_AGENT
    o = owners.loc[pid]
    return f"★ {o['fantasy_team']}" if o["mine"] else o["fantasy_team"]


def with_owner(label: str, pid: str) -> str:
    return f"{label} · {owner_label(pid)}" if have_league else label


def mark(table: pd.DataFrame, ids=None) -> pd.DataFrame:
    """Add a 'Fantasy team' column (FA = free agent, ★ = yours) and apply the sidebar's Show filter.

    `ids` maps each row to a player_id; by default the table's index is the player_id.
    """
    if not have_league:
        return table
    ids = pd.Series(table.index if ids is None else list(ids), index=table.index)
    col = ids.map(owner_label)
    table = table.copy()
    table.insert(1 if "Player" in table.columns else 0, "Fantasy team", col)
    rostered = ids.isin(owners.index)
    mine = ids.map(owners["mine"]).fillna(False).astype(bool)
    keep = {"All": slice(None), "Free agents": ~rostered, "My team": mine, "Rostered": rostered}[show]
    return table[keep]


labels = {pid: with_owner(lbl, pid) for pid, lbl in players["label"].items()}

st.title("🏈 Fantasy Splits")
st.caption(f"{len(df):,} player-games · seasons {', '.join(map(str, sorted(seasons)))} · {scoring} scoring · "
           "“finish” = weekly rank at the player's position (1 = best that week)")

tab_my, tab_model, tab_player, tab_compare, tab_team, tab_rank, tab_k, tab_dst, tab_leaders, tab_def = st.tabs(
    ["My Team", "Model", "Player", "Compare", "Team", "Rankings", "Kickers", "D/ST", "Leaderboards", "Defense vs. position"])


@st.cache_data(ttl=3600)
def upcoming() -> pd.DataFrame:
    """Each team's next game this season (empty once the regular season is over)."""
    return an.next_games(data.load_schedule(CURRENT_SEASON, CURRENT_SEASON))


def matchup_ranks(position: str) -> pd.DataFrame:
    """This season's ranks of every opponent against `position`, indexed by opponent (1 = toughest)."""
    cur = full[full["season"] == CURRENT_SEASON]
    if cur.empty:
        return pd.DataFrame(columns=["opp_rank", "allowed_pg"])
    r = an.defense_ranks(cur, "pts", as_of_week=False)
    return r[r["position"] == position].set_index("defense")[["opp_rank", "allowed_pg"]]


def next_game_note(team: str, position: str, what: str) -> None:
    nxt = upcoming()
    if CURRENT_SEASON not in seasons or team not in nxt.index:
        return
    g = nxt.loc[team]
    ranks = matchup_ranks(position)
    rank = f"#{int(ranks.loc[g['opp'], 'opp_rank'])} ({an._tier(ranks.loc[g['opp'], 'opp_rank'])})" if g["opp"] in ranks.index else "n/a"
    allowed = f"{ranks.loc[g['opp'], 'allowed_pg']:.1f}" if g["opp"] in ranks.index else "n/a"
    lines = f" · {team} implied total {g['implied_total']:.1f}, {g['opp']} {g['opp_implied_total']:.1f}" if pd.notna(g["total_line"]) else ""
    st.info(f"**Next: week {g['week']} {'vs' if g['venue'] == 'Home' else '@'} {g['opp']}** ({g['gameday']}). "
            f"{g['opp']} {what} {allowed} pts/game, rank {rank}{lines}")


def remember(key: str, options, fallback):
    """Seed a widget from a saved copy of its last value so it survives option changes (e.g. new seasons).

    Saved picks missing from the current options are hidden, not forgotten, so they return if
    their season is re-added. Returns the on_change callback to pass to the widget.
    """
    saved = st.session_state.get(f"saved_{key}", fallback)
    if isinstance(saved, list):
        st.session_state[key] = [p for p in saved if p in options]
    else:
        st.session_state[key] = saved if saved in options else fallback
    return lambda: st.session_state.update({f"saved_{key}": st.session_state[key]})


def finish_chart(plog: pd.DataFrame) -> go.Figure:
    plog = plog.assign(game=plog["season"].astype(str) + " W" + plog["week"].astype(str))
    fig = go.Figure(go.Scatter(x=plog["game"], y=plog["finish"], mode="lines",
                               line=dict(color="#a3a29c", width=2), opacity=0.45, hoverinfo="skip", showlegend=False))
    for tier in an.TIER_ORDER:
        t = plog[plog["opp_tier"] == tier]
        if t.empty:
            continue
        fig.add_scatter(
            x=t["game"], y=t["finish"], mode="markers", name=tier,
            marker=dict(size=11, color=TIER_COLORS[tier], line=dict(width=2, color="white")),
            customdata=t[["opp", "venue", "opp_rank", "pts", "team_qb"]],
            hovertemplate="%{x} vs %{customdata[0]} (%{customdata[1]})<br>Finish: #%{y}<br>"
                          "Opp rank: %{customdata[2]}<br>Points: %{customdata[3]:.1f}<br>"
                          "QB: %{customdata[4]}<extra></extra>",
        )
    fig.update_yaxes(autorange="reversed", title="Weekly finish (1 = best)")
    fig.update_xaxes(title=None, type="category")
    fig.update_layout(height=340, margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.12, title="Opponent:"))
    mark_qb_changes(fig, plog)
    return fig


def mark_qb_changes(fig: go.Figure, plog: pd.DataFrame) -> None:
    """Dotted line wherever the player's team started a different QB than in their previous game."""
    if plog["position"].iloc[-1] == "QB":
        return
    games = plog["season"].astype(str) + " W" + plog["week"].astype(str)
    changed = plog["team_qb"] != plog["team_qb"].shift()
    for i, (game, qb) in enumerate(zip(games[changed], plog.loc[changed, "team_qb"])):
        if i == 0 and len(plog["team_qb"].unique()) == 1:
            return
        fig.add_vline(x=game, line_dash="dot", line_width=1, line_color="#a3a29c")
        # Vertical labels along each line so back-to-back changes don't overlap
        fig.add_annotation(x=game, y=1, yref="paper", text=f"QB: {qb}", showarrow=False, textangle=-90,
                           xanchor="right", yanchor="top", xshift=-2, font=dict(size=10, color="#a3a29c"))


SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # categorical slots 1-6


def stacked_chart(log: pd.DataFrame, groups: pd.DataFrame, total_hover: str, hover_cols: list[str],
                  y_title: str = "Fantasy points", totals: pd.Series | None = None) -> go.Figure:
    """Stacked bar per game, one series per column of `groups` (colors follow column order), total on top."""
    games = log["season"].astype(str) + " W" + log["week"].astype(str)
    totals = log["pts"] if totals is None else totals
    fig = go.Figure()
    for color, group in zip(SERIES_COLORS, groups.columns):
        if not groups[group].any():
            continue
        fig.add_bar(x=games, y=groups[group], name=group, marker_color=color,
                    hovertemplate=f"{group}: %{{y:.1f}}<extra></extra>")
    fig.add_scatter(x=games, y=totals, mode="text", text=totals.map("{:g}".format),
                    textposition="top center", showlegend=False, customdata=log[hover_cols],
                    hovertemplate=total_hover + "<extra></extra>")
    fig.update_layout(barmode="relative", height=360, margin=dict(t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, title=None), bargap=0.25)
    fig.update_xaxes(title=None, type="category")
    fig.update_yaxes(title=y_title)
    return fig


def breakdown_chart(plog: pd.DataFrame, comp: pd.DataFrame) -> go.Figure:
    groups = pd.DataFrame({g: comp[cols].sum(axis=1) for g, cols in an.COMPONENT_GROUPS.items()})
    fig = stacked_chart(plog, groups, "Total: %{y:.1f} vs %{customdata[0]}<br>QB: %{customdata[1]}", ["opp", "team_qb"])
    mark_qb_changes(fig, plog)
    return fig


def splits_bar(log: pd.DataFrame, splits: dict[str, str], key: str) -> pd.DataFrame:
    """Split selector + horizontal bar of avg pts per split value. Returns the full split table."""
    table = an.split_table(log, splits)
    split_name = st.radio("Split", list(splits), horizontal=True, key=key)
    s = table[table["Split"] == split_name]
    fig = px.bar(s, x="Avg pts", y="Value", orientation="h", text=s["Games"].map(lambda g: f"{g} G"),
                 hover_data={"Games": True, "Median pts": ":.1f", "Avg finish": ":.1f", "Top-12 %": ":.0f", "Value": False})
    fig.update_traces(marker_color=PLAYER_COLORS[0], textposition="outside", cliponaxis=False)
    fig.add_vline(x=log["pts"].mean(), line_dash="dot", line_color="#a3a29c",
                  annotation_text=f"overall {log['pts'].mean():.1f}", annotation_position="top")
    fig.update_layout(height=80 + 50 * len(s), margin=dict(t=30, b=10), yaxis_title=None)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    return table


def ranked_index(log: pd.DataFrame) -> pd.DataFrame:
    idx = an.player_index(log)
    return idx.assign(total=log.groupby("player_id")["pts"].sum()).sort_values("total", ascending=False)


@st.cache_data(ttl=3600, show_spinner="Projecting this week…")
def season_projections(scoring: str, playoffs: bool) -> pd.DataFrame:
    return myteam.projections(prepare((CURRENT_SEASON,), scoring, False, playoffs), upcoming())


def _run_predictions(scoring: str, creds: tuple[str, str, str]) -> pd.DataFrame:
    models, _ = model.load_models(scoring)
    if models is None:
        return pd.DataFrame()
    live = None
    if creds[0]:
        try:  # ESPN's live statuses catch game-day inactives; the NFL injury report alone still works without them
            live = espn.player_statuses(creds[0], CURRENT_SEASON, creds[1], creds[2])
        except espn.LeagueError:
            pass
    preds = model.predict_upcoming(models, scoring, CURRENT_SEASON, live)
    preds.attrs["espn_status"] = live is not None
    tracking.save_snapshot(preds, scoring, CURRENT_SEASON)  # keep the latest pre-kickoff projection for grading
    return preds


def refresh_bucket() -> str:
    """How often projections are recomputed: every 30 minutes on a day with games (statuses change up to kickoff,
    and inactives come out 90 minutes before), every 6 hours otherwise."""
    now = pd.Timestamp.now(tz=tracking.EASTERN)
    sch = data.load_schedule(CURRENT_SEASON, CURRENT_SEASON)
    game_day = (sch["gameday"] == now.strftime("%Y-%m-%d")).any()
    return str(now.floor("30min" if game_day else "6h"))


@st.cache_resource(max_entries=6, show_spinner=False)
def prediction_job(scoring: str, creds: tuple[str, str, str], bucket: str) -> Future:
    """Start next week's model projections in a background thread (about a minute), so the app stays usable."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="predict").submit(_run_predictions, scoring, creds)


@st.cache_resource(show_spinner=False)
def last_predictions() -> dict:
    """Most recent finished projections per scoring, shown while a refresh runs."""
    return {}


def current_job(scoring: str) -> Future:
    return prediction_job(scoring, (league_id.strip(), espn_s2.strip(), swid.strip()), refresh_bucket())


def read_model_meta(scoring: str) -> dict:
    path = model.MODEL_DIR / f"meta_{scoring.replace(' ', '_')}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def model_predictions(scoring: str) -> tuple[pd.DataFrame, dict, bool]:
    """(projections, model metadata, ready). Projections are empty until the background run finishes, or if no
    model has been trained for this scoring."""
    meta = read_model_meta(scoring)
    if not meta:
        return pd.DataFrame(), {}, True
    job = current_job(scoring)
    last = last_predictions()
    if not job.done():
        # A scheduled refresh keeps showing the previous projections until the new ones are ready
        return (last[scoring], meta, True) if scoring in last else (pd.DataFrame(), meta, False)
    if job.exception() is not None:
        st.error(f"The matchup model failed: {job.exception()}")
        prediction_job.clear()
        return pd.DataFrame(), meta, True
    last[scoring] = job.result()
    return job.result(), meta, True


@st.fragment(run_every=3)
def wait_for_model(scoring: str, what: str) -> None:
    """Placeholder while the model runs; reruns the app once projections are ready."""
    if current_job(scoring).done():
        st.rerun()
    st.info(f"⏳ Running the matchup model in the background (about a minute). {what} Other tabs work in the meantime.")


@st.cache_data(ttl=600, show_spinner="Grading past projections…")
def graded_projections(scoring: str) -> pd.DataFrame:
    """Saved and reconstructed projections for this season joined to actual points."""
    snaps = tracking.load(scoring, CURRENT_SEASON)
    if snaps.empty:
        return snaps
    log = data.load_all([CURRENT_SEASON], CURRENT_SEASON)
    return tracking.grade(snaps, log, data.SCORING[scoring], CURRENT_SEASON)


def with_model(proj: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Swap the simple projection for the model's where it has one, and add its floor (Low) and ceiling (High)."""
    if preds.empty or proj.empty:
        return proj
    proj = proj.copy()
    hit = proj.index.intersection(preds.index)
    proj.loc[hit, "Proj"] = preds.loc[hit, "proj"]
    proj["Low"] = preds["floor"].reindex(proj.index)
    proj["High"] = preds["ceiling"].reindex(proj.index)
    proj.loc[proj["Opp"] == "BYE", ["Low", "High"]] = 0.0
    proj["Role"] = role_label(preds).reindex(proj.index)
    proj["Status"] = preds["status"].reindex(proj.index)
    return proj


def lock_started(proj: pd.DataFrame, scoring: str) -> pd.DataFrame:
    """During a week's games, mark players whose game has kicked off as locked and value them at what they scored.

    Locked players can't be moved in ESPN, so lineup suggestions leave them alone. Their Proj becomes actual points
    once the box score is in, or the projection saved before kickoff while the game is live or stats are pending.
    Players whose team has already played would otherwise show as a bye.
    """
    proj = proj.assign(locked=False)
    sch = data.load_schedule(CURRENT_SEASON, CURRENT_SEASON)
    reg = sch[sch["game_type"] == "REG"]
    if reg["result"].notna().all() or proj.empty:
        return proj
    week = int(reg.loc[reg["result"].isna(), "week"].min())
    kick = tracking.kickoffs(CURRENT_SEASON)
    now = pd.Timestamp.now(tz=tracking.EASTERN)
    games = reg[reg["week"] == week]
    side = pd.concat([games.assign(team=games["home_team"], opp_lbl="vs " + games["away_team"]),
                      games.assign(team=games["away_team"], opp_lbl="@" + games["home_team"])]).set_index("team")
    side = side[side["game_id"].map(kick) <= now]
    if side.empty:
        return proj
    hit = proj["Team"].isin(side.index)
    teams = proj.loc[hit, "Team"]
    final = teams.map(side["result"]).notna()
    cur = prepare((CURRENT_SEASON,), scoring, False, False)
    actual = cur[(cur["season"] == CURRENT_SEASON) & (cur["week"] == week)].groupby("player_id")["pts"].sum()
    snaps = tracking.load(scoring, CURRENT_SEASON)
    saved = (snaps[snaps["week"] == week].drop_duplicates("player_id", keep="last").set_index("player_id")
             if not snaps.empty else pd.DataFrame(columns=["proj", "floor", "ceiling"]))
    ids = proj.index[hit]
    scored = actual.reindex(ids)
    # Final with a box score: actual points (0 if he didn't record a stat). Otherwise the pre-kickoff projection.
    have_box = final.to_numpy() & teams.isin(cur.loc[cur["week"] == week, "team"]).to_numpy()
    value = np.where(have_box, scored.fillna(0.0).to_numpy(),
                     saved["proj"].reindex(ids).fillna(proj.loc[ids, "Proj"]).to_numpy())
    proj.loc[ids, "Proj"] = value
    if "Low" in proj.columns:
        proj.loc[ids, "Low"] = np.where(have_box, value, saved["floor"].reindex(ids).fillna(proj.loc[ids, "Low"]).to_numpy())
        proj.loc[ids, "High"] = np.where(have_box, value, saved["ceiling"].reindex(ids).fillna(proj.loc[ids, "High"]).to_numpy())
    status = np.where(have_box, "final", np.where(final.to_numpy(), "final, stats pending", "live"))
    proj.loc[ids, "Opp"] = teams.map(side["opp_lbl"]).to_numpy() + " (" + status + ")"
    if "Matchup" in proj.columns:
        proj.loc[ids, "Matchup"] = ""
    proj.loc[ids, "locked"] = True
    return proj


def league_shape() -> tuple[dict[str, int], int]:
    """Starting slots and team count of the loaded ESPN league, or ESPN's 10-team default."""
    if have_league and league.get("slots"):
        return league["slots"], len(lteams)
    return myteam.DEFAULT_SLOTS, 10


def add_vs_starter(table: pd.DataFrame, base: pd.DataFrame, after: str = "Avg pts") -> pd.DataFrame:
    """Insert 'vs starter' (Avg pts minus the average starter at the player's position) after `after`."""
    table = table.copy()
    table.insert(table.columns.get_loc(after) + 1, "vs starter", table["Avg pts"] - table["Pos"].map(base["avg_starter"]))
    return table


def role_label(preds: pd.DataFrame) -> pd.Series:
    """Depth label like "RB2" from the model's depth (rank in the position room among players expected to play)."""
    depth = preds["depth"]
    return (preds["position"] + depth.fillna(0).astype(int).astype(str)).where(depth.notna(), "")


INJURY_LABELS = {"ACTIVE": "", "NORMAL": "", "QUESTIONABLE": "Q", "DOUBTFUL": "D", "OUT": "OUT",
                 "INJURY_RESERVE": "IR", "SUSPENSION": "SUSP"}

# ---------------------------------------------------------------- my team
with tab_my:
    lteams = league["teams"]
    if lteams.empty:
        st.info("Add your ESPN league in the sidebar (“ESPN league”) to see your roster here."
                + (f" Error: {league['error']}" if league["error"] else ""))
    else:
        preds, model_meta, ready = model_predictions(scoring)
        if not ready:
            wait_for_model(scoring, "Showing simple projections (form × matchup) until it's done.")
        proj = lock_started(myteam.available(with_model(season_projections(scoring, playoffs), preds), owners["injury"]),
                            scoring)
        locked = proj.index[proj["locked"]]
        my_slots, my_teams = league_shape()
        my_base = myteam.starter_baselines(prepare((CURRENT_SEASON,), scoring, False, playoffs), my_slots, my_teams)
        proj["vs starter"] = proj["Avg pts"] - proj["Pos"].map(my_base["avg_starter"])
        has_model = "Low" in proj.columns
        team_ids = lteams.index.tolist()
        my_id = lteams.index[lteams["mine"]][0] if lteams["mine"].any() else team_ids[0]
        team_name = lambda t: ("★ " if lteams.loc[t, "mine"] else "") + lteams.loc[t, "Team"]
        c = st.columns([2, 3])
        tid = c[0].selectbox("Team", team_ids, index=team_ids.index(my_id), format_func=team_name, key="myteam",
                             help="Defaults to your team (found from your SWID). Pick another to scout an opponent.")
        if league["rec_pts"] is not None and league["rec_pts"] != data.REC_PTS[scoring]:
            league_fmt = {v: k for k, v in data.REC_PTS.items()}.get(league["rec_pts"], f"{league['rec_pts']} per catch")
            c[1].warning(f"Your league scores {league_fmt}; the sidebar is set to {scoring}.")

        team_pids = {t: owners.index[owners["team_id"] == t] for t in team_ids}
        def fixed_starters(p):
            on = owners.loc[p.intersection(locked)]
            return on.loc[~on["slot"].isin(espn.BENCH_SLOTS), "slot"]
        lineups = {t: myteam.best_lineup(proj.loc[proj.index.intersection(p)], league["slots"], fixed_starters(p), locked)
                   for t, p in team_pids.items()}
        strength = myteam.position_strength(lineups, proj)
        set_proj = {t: proj["Proj"].reindex(p[~owners.loc[p, "slot"].isin(espn.BENCH_SLOTS).values]).sum()
                    for t, p in team_pids.items()}

        tm = lteams.loc[tid]
        opp_id = tm["opp_id"]
        pf_rank = int(lteams["PF"].rank(ascending=False, method="min")[tid])
        m = st.columns(5)
        m[0].metric("Record", f"{tm['W']}-{tm['L']}" + (f"-{tm['T']}" if tm["T"] else ""),
                    help="Playoff seed " + str(tm["Seed"]) if pd.notna(tm["Seed"]) else None)
        m[1].metric("Points for", f"{tm['PF']:.1f}", help=f"#{pf_rank} of {len(lteams)} in the league")
        m[2].metric("Points against", f"{tm['PA']:.1f}")
        m[3].metric("Projected", f"{set_proj[tid]:.1f}",
                    help="This week, with the lineup currently set in ESPN"
                         + (": actual points for games already played plus projections for the rest" if len(locked) else ""),
                    delta=f"{strength.loc[tid, 'Total'] - set_proj[tid]:+.1f} with best lineup"
                    if strength.loc[tid, "Total"] - set_proj[tid] > 0.05 else None)
        if pd.notna(opp_id) and opp_id in lteams.index:
            m[4].metric("Opponent", f"{set_proj[opp_id]:.1f}",
                        delta=f"{set_proj[tid] - set_proj[opp_id]:+.1f} you", delta_color="normal",
                        help=f"{lteams.loc[opp_id, 'Team']}, projected with their current lineup")

        # Roster table
        mine = owners.loc[team_pids[tid]]
        idx = an.player_index(full)
        roster_tbl = proj.reindex(mine.index)
        roster_tbl["Player"] = roster_tbl["Player"].fillna(idx["player"].reindex(mine.index))
        roster_tbl["Pos"] = roster_tbl["Pos"].fillna(idx["position"].reindex(mine.index))
        roster_tbl["Team"] = roster_tbl["Team"].fillna(idx["team"].reindex(mine.index))
        roster_tbl.insert(0, "Slot", mine["slot"])
        roster_tbl = roster_tbl.drop(columns="Status", errors="ignore")  # ESPN's status is fresher for rostered players
        roster_tbl.insert(2, "Status", mine["injury"].map(INJURY_LABELS).fillna(mine["injury"]))
        best = lineups[tid].dropna(subset=["player_id"]).set_index("player_id")["Slot"]
        roster_tbl["Best slot"] = best.reindex(roster_tbl.index).fillna("Bench")
        roster_tbl.loc[roster_tbl.index.isin(locked), "Best slot"] = "🔒 " + roster_tbl.loc[roster_tbl.index.isin(locked), "Slot"]
        slot_order = {s: i for i, s in enumerate(list(league["slots"]) + ["Bench", "IR"])}
        roster_tbl = roster_tbl.sort_values(["Slot", "Proj"], key=lambda s: s.map(slot_order) if s.name == "Slot" else -s)
        cols = ["Slot", "Player", "Status", "Pos", "Team", "Opp", "Matchup", "Proj", *(["Low", "High", "Role"] if has_model else []),
                "Best slot", "Avg pts", "vs starter", "Last 3", "Floor", "Pos rank", "Avg finish", "Top-12 %", "Bust %",
                "Avg rank jump", "Games"]
        roster_tbl = roster_tbl[cols]

        st.subheader("Roster")
        movable = ~roster_tbl.index.isin(locked)
        moves_in = roster_tbl[movable & roster_tbl["Slot"].isin(espn.BENCH_SLOTS) & ~roster_tbl["Best slot"].isin(espn.BENCH_SLOTS)]
        moves_out = roster_tbl[movable & ~roster_tbl["Slot"].isin(espn.BENCH_SLOTS) & roster_tbl["Best slot"].isin(espn.BENCH_SLOTS)]
        if len(locked):
            st.caption("🔒 = game already started, so ESPN won't let you move the player. Their Proj is actual points "
                       "once the game is final (or the projection saved before kickoff while it's live), and lineup "
                       "suggestions only move players who haven't played yet.")
        if len(moves_in):
            st.info("**Suggested lineup changes:** start " + ", ".join(moves_in["Player"]) +
                    "; bench " + (", ".join(moves_out["Player"]) or "nobody") + ".")
        if has_model:
            st.caption(f"Proj, Low and High come from the matchup model (trained {model_meta.get('trained', '?')} through "
                       f"week {model_meta.get('through_week', '?')}; see the Model tab): Low and High are the 20th and 80th "
                       "percentile outcomes, so 6 in 10 weeks land between them. 0 for byes and players listed OUT, "
                       "Doubtful, IR or suspended. Pos rank = rank by total points at the position this season. "
                       "Floor = average minus std over the last 4 games.")
        else:
            st.caption("Proj = average of season and last-3 points per game, scaled up to ±20% by how many points the "
                       "next opponent allows to that position. 0 for byes and players listed OUT, Doubtful, IR or "
                       "suspended. Train the matchup model (Model tab) for better projections. Pos rank = rank by total "
                       "points at the position this season. Floor = average minus std over the last 4 games.")
        hilite = lambda r: ["background-color: rgba(42,120,214,0.15)" if r["Slot"] != r["Best slot"]
                            and (r["Slot"] in espn.BENCH_SLOTS) != (r["Best slot"] in espn.BENCH_SLOTS) else ""] * len(r)
        st.caption(myteam.baseline_caption(my_base, my_teams))
        st.dataframe(roster_tbl.style.apply(hilite, axis=1).format(
            {c: "{:.1f}" for c in roster_tbl.columns if roster_tbl[c].dtype.kind == "f"}
            | {"Pos rank": "{:.0f}", "Games": "{:.0f}", "Top-12 %": "{:.0f}", "Bust %": "{:.0f}", "vs starter": "{:+.1f}"},
            na_rep="–").background_gradient(subset=["vs starter"], cmap="RdBu", vmin=-8, vmax=8), hide_index=True, width="stretch", height=min(40 + 35 * len(roster_tbl), 700),
            column_config={"Player": st.column_config.TextColumn(pinned=True)})

        # League-wide strength by slot
        st.subheader("How your starters stack up")
        groups = [s for s in strength.columns if s != "Total"]
        avg = strength[groups].mean()
        rank = strength.rank(ascending=False, method="min")
        fig = go.Figure()
        fig.add_bar(x=groups, y=strength.loc[tid, groups], name=lteams.loc[tid, "Team"], marker_color=PLAYER_COLORS[0],
                    text=[f"#{int(rank.loc[tid, g])}" for g in groups], textposition="outside",
                    hovertemplate="%{x}: %{y:.1f} proj pts<extra></extra>")
        fig.add_bar(x=groups, y=avg, name="League average", marker_color="#a3a29c",
                    hovertemplate="League avg %{x}: %{y:.1f}<extra></extra>")
        fig.update_layout(barmode="group", height=340, margin=dict(t=60, b=10), yaxis_title="Projected points (best lineup)",
                          legend=dict(orientation="h", y=1.02, yanchor="bottom", title=None))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Labels show the team's rank in each slot (1 = best of {len(lteams)}), using each team's best "
                   "possible lineup this week.")
        table = strength.assign(Team=[team_name(t) for t in strength.index],
                                Record=[f"{lteams.loc[t, 'W']}-{lteams.loc[t, 'L']}" for t in strength.index])
        table = table[["Team", "Record", "Total"] + groups].sort_values("Total", ascending=False)
        st.dataframe(table.style.format({c: "{:.1f}" for c in ["Total"] + groups})
                     .background_gradient(subset=["Total"] + groups, cmap="Blues"),
                     hide_index=True, width="stretch")

        # Free agents
        st.subheader("Free agent upgrades")
        c = st.columns([2, 3])
        fa_min_games = c[0].slider("FA minimum games this season", 1, 8, 3, key="fa_games")
        modes = {"This week (model)": "Proj", "Rest of season (form)": "Value"} if has_model else {"Rest of season (form)": "Value"}
        fa_by = modes[c[1].radio("Compare on", list(modes), horizontal=True, key="fa_by",
                                 help="This week = next game's projection, for weekly streaming. Rest of season = "
                                      "recent form with no matchup, for longer-term adds.")]
        keepers = mine.index[(mine["slot"] != "IR") & ~mine["injury"].isin(myteam.UNAVAILABLE)]
        fas = proj.index[proj["Games"] >= fa_min_games].difference(owners.index)
        if "Status" in proj.columns:  # skip free agents on IR, cut or on a practice squad
            fas = fas[~proj.loc[fas, "Status"].isin(["IR", "CUT", "DEV", "RET", "SUS", "EXE"])]
        if fa_by == "Proj":  # games already started this week can't be streamed (or compared on actual points)
            keepers, fas = keepers.difference(locked), fas.difference(locked)
        ups = myteam.upgrades(proj, proj.index.intersection(keepers), fas, by=fa_by)
        if ups.empty:
            st.success("No free agent beats the weakest healthy player at any of your positions.")
        else:
            st.caption(("Proj = this week's model projection (Low/High = 20th/80th percentile). Your players on a bye "
                        "count as 0, so a bye shows up as a hole to fill. " if fa_by == "Proj" else
                        "Value = average of season and last-3 points per game, ignoring matchups and byes. ")
                       + "Lists free agents who beat your weakest healthy, non-IR player at their position, biggest "
                       "gain first. Role = depth on their team among players expected to play (RB1 = starter). Free agents' "
                       "Status is from the NFL injury report: Out and Doubtful project to 0 this week, and players on IR "
                       "are left out.")
            st.dataframe(ups.style.format({c: "{:.1f}" for c in ups.columns if ups[c].dtype.kind == "f"}
                                          | {"vs starter": "{:+.1f}"}
                                          | {"Games": "{:.0f}"}),
                         hide_index=True, width="stretch")

        # Trades
        st.subheader("Trades")
        st.caption("A trade is scored by how much it raises each team's best starting lineup, in points per week, "
                   "using rest-of-season form (Value = average of season and last-3 points per game; IR and suspended "
                   "players count 0). That's what makes gap-filling trades work: depth a team can't start is worth "
                   "little to it, but can fill a weak starting spot elsewhere. It ignores byes and schedule.")
        t_value = myteam.trade_values(proj, owners["injury"])
        t_pos = proj["Pos"]
        t_names = proj["Player"].fillna(an.player_index(full)["player"].reindex(proj.index))
        inj_short = owners["injury"].map(INJURY_LABELS).fillna("")
        name = lambda p: t_names.get(p, p) + (f" ({inj_short[p]})" if inj_short.get(p) else "")
        others = [t for t in team_ids if t != tid]
        unavailable = owners.index[owners["injury"].isin(myteam.UNAVAILABLE)]
        # Default partner: the team with the fairest simple (1-for-1) trade available
        fit = {t: myteam.suggest_trades(team_pids[tid], team_pids[t], t_value, t_pos, league["slots"], max_players=1,
                                        unavailable=unavailable)["Fairness"].max() for t in others}
        best_fit = max(others, key=lambda t: -np.inf if pd.isna(fit[t]) else fit[t])
        partner = st.selectbox("Trade partner", others, index=others.index(best_fit), format_func=team_name,
                               key=f"partner_{tid}", help="Defaults to the team with the best simple trade fit.")

        # Where each team is strong or thin
        strength_v = {t: myteam.slot_strength(team_pids[t], t_value, t_pos, league["slots"]) for t in team_ids}
        sv = pd.DataFrame(strength_v).T.fillna(0.0)
        ranks = sv.rank(ascending=False, method="min").astype(int)
        cmp_tbl = pd.DataFrame({"You": sv.loc[tid], "You rank": ranks.loc[tid],
                                lteams.loc[partner, "Team"]: sv.loc[partner], "Their rank": ranks.loc[partner],
                                "League avg": sv.mean()}).rename_axis("Slot")
        cmp_tbl["Gap"] = cmp_tbl["You"] - cmp_tbl[lteams.loc[partner, "Team"]]
        st.dataframe(cmp_tbl.style.format({c: "{:.1f}" for c in cmp_tbl.columns if "rank" not in c} | {"Gap": "{:+.1f}"})
                     .background_gradient(subset=["Gap"], cmap="RdBu", vmin=-15, vmax=15),
                     width="stretch")
        st.caption(f"Starting-lineup value per slot (RB and WR = both starters together). Rank is out of {len(team_ids)}. "
                   "Gap = you minus them: blue where you're stronger (what you can offer), red where they are "
                   "(what you can ask for).")

        sugg = myteam.suggest_trades(team_pids[tid], team_pids[partner], t_value, t_pos, league["slots"],
                                     unavailable=unavailable)
        sugg = sugg[sugg["They gain"] > 0.05] if not sugg.empty else sugg
        c = st.columns([2, 3])
        sort_by = c[0].radio("Rank trades by", ["Fair (both gain)", "Best for you"], horizontal=True, key="trade_sort",
                             help="Fair = the smaller of the two gains, highest first: trades they're most likely to "
                                  "accept. Best for you = your gain, among trades that still help them.")
        if sugg.empty:
            st.info("No trade of up to 2 players for 2 helps both lineups. Your rosters don't fill each other's gaps.")
        else:
            sugg = sugg.sort_values("Fairness" if sort_by.startswith("Fair") else "You gain", ascending=False).head(15)
            trade_tbl = pd.DataFrame({"You give": sugg["give"].map(lambda g: ", ".join(map(name, g))),
                                 "You get": sugg["get"].map(lambda g: ", ".join(map(name, g))),
                                 "You gain/wk": sugg["You gain"], "They gain/wk": sugg["They gain"],
                                 "Value out": sugg["give"].map(lambda g: sum(t_value[p] for p in g)),
                                 "Value in": sugg["get"].map(lambda g: sum(t_value[p] for p in g))})
            st.dataframe(trade_tbl.style.format({c: "{:.1f}" for c in trade_tbl.columns if trade_tbl[c].dtype.kind == "f"})
                         .background_gradient(subset=["You gain/wk", "They gain/wk"], cmap="Blues", vmin=0),
                         hide_index=True, width="stretch")
            st.caption("Gain/wk = change in that team's best starting lineup, points per week. Value out/in = the "
                       "players' own weekly values, which can be lopsided in a trade that still helps both. In an "
                       "uneven trade, the team getting more players drops its least valuable one. Up to 2-for-2, from "
                       "each side's top 10 QB/RB/WR/TE; players out or on IR are left out.")

        # Build your own
        with st.expander("Build a trade"):
            c = st.columns(2)
            mine_opts = [p for p in team_pids[tid] if p in t_names.index]
            their_opts = [p for p in team_pids[partner] if p in t_names.index]
            give = c[0].multiselect("You give", sorted(mine_opts, key=lambda p: -t_value.get(p, 0)), format_func=name,
                                    key=f"tgive_{tid}")
            get = c[1].multiselect(f"You get from {lteams.loc[partner, 'Team']}",
                                   sorted(their_opts, key=lambda p: -t_value.get(p, 0)), format_func=name,
                                   key=f"tget_{tid}_{partner}")
            if give or get:
                g_me, g_them = myteam.evaluate_trade(give, get, team_pids[tid], team_pids[partner], t_value, t_pos,
                                                     league["slots"])
                m = st.columns(2)
                m[0].metric("Your lineup", f"{g_me:+.1f} pts/wk")
                m[1].metric(f"{lteams.loc[partner, 'Team']}'s lineup", f"{g_them:+.1f} pts/wk")
                def lineup_tbl(ids):
                    pool = pd.DataFrame({"Pos": t_pos.reindex(ids), "Proj": t_value.reindex(ids).fillna(0.0)}).dropna(subset=["Pos"])
                    lu = myteam.best_lineup(pool, league["slots"])
                    return lu.assign(Player=lu["player_id"].map(lambda p: name(p) if p else "—"),
                                     Value=lu["player_id"].map(pool["Proj"]))
                before = lineup_tbl(list(team_pids[tid]))
                after = lineup_tbl([p for p in team_pids[tid] if p not in give] + list(get))
                st.dataframe(pd.DataFrame({"Slot": before["Slot"], "Before": before["Player"], "Value before": before["Value"],
                                           "After": after["Player"], "Value after": after["Value"]})
                             .style.format({"Value before": "{:.1f}", "Value after": "{:.1f}"}, na_rep="–"),
                             hide_index=True, width="stretch")
                if g_them < 0:
                    st.warning("This trade makes their starting lineup worse, so they're unlikely to accept it.")


# ---------------------------------------------------------------- model
APPROACH_COLORS = {"Baseline": "#a3a29c", "Baseline + Vegas": "#eb6834", "ESPN": "#c4314b", "Model": "#2a78d6"}

with tab_model:
    preds, model_meta, ready = model_predictions(scoring)
    slug = scoring.replace(" ", "_")
    c = st.columns([3, 1])
    if model_meta:
        c[0].markdown(f"**Matchup model ({scoring})**: trained {model_meta['trained']} on {model_meta['rows']:,} "
                      f"player-games, {model.FIRST_SEASON}–{model_meta['season']} through week {model_meta['through_week']}.")
    else:
        c[0].info(f"No model trained for {scoring} yet. Click **Train model** (about 2–5 minutes).")
    if c[1].button("Train model" if not model_meta else "Retrain", key="train_model",
                   help="Refits on every game played so far. Do this once a week after Monday night."):
        with st.spinner("Training… about 2–5 minutes"):
            model.train_final(scoring, CURRENT_SEASON)
        prediction_job.clear()
        last_predictions().pop(scoring, None)
        st.rerun()
    st.caption("The model predicts how far each player will beat or miss their baseline (a blend of season and "
               "last-3 average) from the matchup, Vegas lines, game conditions, usage and ESPN's own projection. "
               "For QB/RB/WR/TE it averages boosted trees with a sequence model that reads the player's last 10 "
               "games. Floor and ceiling are the 20th and 80th percentile outcomes. docs/MODEL_GUIDE.md explains "
               "how it works.")
    if model_meta and not model_meta.get("sequence_model", False):
        st.caption("Sequence model not in use (PyTorch isn't installed or the model predates it): trees only.")
    if not ready:
        wait_for_model(scoring, "This week's projections will appear below when it's done.")

    bt_path = model.MODEL_DIR / f"backtest_{slug}.parquet"
    st.subheader("How well it would have done")
    if not bt_path.exists():
        st.info(f"No backtest yet. Run `.venv/bin/python -m fantasy.model backtest \"{scoring}\"` in a terminal "
                "(about a minute).")
    else:
        bt = pd.read_parquet(bt_path)
        allp = bt[bt["Position"] == "All"]
        k = st.columns(3)
        means = allp.groupby("Model")[["MAE", "Start/sit %"]].mean()
        ref = "ESPN" if "ESPN" in means.index else "Baseline"
        k[0].metric("Start/sit accuracy", f"{means.loc['Model', 'Start/sit %']:.1f}%",
                    delta=f"{means.loc['Model', 'Start/sit %'] - means.loc[ref, 'Start/sit %']:+.1f} vs {ref}",
                    help="Among pairs of players at the same position and week whose baselines are within 3 points, "
                         "how often the model picks the one who actually scored more. A coin flip is 50%.")
        k[1].metric("Avg miss (pts)", f"{means.loc['Model', 'MAE']:.2f}",
                    delta=f"{means.loc['Model', 'MAE'] - means.loc[ref, 'MAE']:+.2f} vs {ref}", delta_color="inverse",
                    help="Mean absolute error: average gap between projection and actual points.")
        mrow = allp[allp["Model"] == "Model"]
        k[2].metric("Below floor / above ceiling", f"{mrow['Below floor %'].mean():.0f}% / {mrow['Above ceiling %'].mean():.0f}%",
                    help="Both should be about 20%. If they are, the floor and ceiling are honest.")
        fig = go.Figure()
        for name, color in APPROACH_COLORS.items():
            part = allp[allp["Model"] == name]
            fig.add_scatter(x=part["Season"], y=part["Start/sit %"], name=name, mode="lines+markers",
                            line=dict(color=color, width=2), marker=dict(size=8),
                            hovertemplate=f"{name} %{{x}}: %{{y:.1f}}%<extra></extra>")
        fig.update_layout(height=300, margin=dict(t=40, b=10), yaxis_title="Start/sit accuracy (%)",
                          legend=dict(orientation="h", y=1.02, yanchor="bottom", title=None))
        fig.update_xaxes(dtick=1, title=None)
        st.plotly_chart(fig, width="stretch")
        st.caption("Each season was predicted by a model trained only on earlier seasons, the same way it's used now. "
                   "Baseline = the player's blended average. Baseline + Vegas = a straight-line fit of baseline and "
                   "Vegas implied totals, a strong simple competitor. ESPN = ESPN's own weekly projection; all four "
                   "are graded on the same players (those ESPN projected). A tied projection counts as half right.")
        by_pos = bt.groupby(["Position", "Model"])[["Start/sit %", "MAE"]].mean().unstack("Model")
        by_pos.columns = [f"{m}: {stat}" for stat, m in by_pos.columns]
        order = ["All"] + model.POSITIONS
        by_pos = by_pos.reindex([p for p in order if p in by_pos.index])
        st.dataframe(by_pos.style.format("{:.2f}"), width="stretch")

    if model_meta:
        st.subheader("What it pays attention to")
        imp = pd.read_parquet(model.MODEL_DIR / f"importance_{slug}.parquet")
        grp = st.radio("Model", list(imp.columns), horizontal=True, key="imp_group",
                       format_func={"Skill": "QB/RB/WR/TE", "K": "Kickers", "DST": "D/ST"}.get)
        s = imp[grp].dropna().sort_values(ascending=False).head(15).iloc[::-1]
        fig = go.Figure(go.Bar(x=s.values, y=[model.FEATURE_LABELS.get(f, f) for f in s.index], orientation="h",
                               marker_color=PLAYER_COLORS[0], hovertemplate="%{y}: %{x:.3f} pts<extra></extra>"))
        fig.update_layout(height=60 + 26 * len(s), margin=dict(t=10, b=10), xaxis_title="Error increase when shuffled (pts)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Permutation importance: shuffle one input and measure how much worse the predictions get. "
                   "Bigger = the model leans on it more. It shows reliance, not cause and effect.")

    if not preds.empty:
        st.subheader(f"Week {int(preds['week'].iloc[0])} projections")
        c = st.columns([3, 2])
        mpos = c[0].radio("Position", ["All", "QB", "RB", "WR", "TE", "FLEX", "K", "DST"], horizontal=True, key="mpos")
        p = preds if mpos == "All" else preds[preds["position"].isin(["RB", "WR", "TE"] if mpos == "FLEX" else [mpos])]
        table = pd.DataFrame({
            "Player": p["player"], "Pos": p["position"], "Team": p["team"],
            "Opp": np.where(p["venue"] == "Away", "@" + p["opp"], "vs " + p["opp"]),
            "Baseline": p["base"], "Model adj": p["matchup"], "Proj": p["proj"], "Low": p["floor"], "High": p["ceiling"],
            "ESPN": p["espn_proj"] if "espn_proj" in p else np.nan,
            "Sleeper": p["sl_proj"] if "sl_proj" in p else np.nan,
            "Status": p["status"].fillna(""), "Role": role_label(p), "Exp share": p["exp_share"],
            "Teammates out": p["vac_share"], "Returning": p["ret_share"],
            "Implied total": p["implied_total"], "Opp allows to pos": p["opp_pos_allow"],
        }, index=p.index).sort_values("Proj", ascending=False)
        table = mark(table)
        if preds.attrs.get("espn_live") is False:
            st.warning("Couldn't reach ESPN for this week's projections, so the model used its last saved copy (or none).")
        if preds.attrs.get("sleeper_live") is False:
            st.warning("Couldn't reach Sleeper for this week's projections, so the model used its last saved copy (or none).")
        st.caption("ESPN and Sleeper = their own projections, which the model uses as inputs. Model adj = Proj minus Baseline. It mixes the matchup, Vegas lines and pulling unusually hot or "
                   "cold baselines back toward normal. “Opp allows to pos” = points the opponent allows to the position "
                   "relative to league average (1.2 = 20% more). Role = depth among players expected to play. "
                   "Exp share = expected share of the position's touches on his team, given who's playing. "
                   "Teammates out = usual touch share of position-mates who are out (work up for grabs); Returning = "
                   "usual share of position-mates back from injury (work about to go back). Out, Doubtful and IR "
                   "players project to 0. Statuses come from ESPN (live, including game-day inactives) and the NFL "
                   "injury report; on game days projections refresh every 30 minutes. The Show players filter in "
                   "the sidebar applies.")
        st.dataframe(table.style.format({col: "{:.1f}" for col in table.columns if table[col].dtype.kind == "f"}
                                        | {"Opp allows to pos": "{:.2f}", "Exp share": "{:.0%}",
                                           "Teammates out": "{:.0%}", "Returning": "{:.0%}"})
                     .background_gradient(subset=["Model adj"], cmap="RdBu", vmin=-5, vmax=5),
                     hide_index=True, width="stretch", height=520,
                     column_config={"Player": st.column_config.TextColumn(pinned=True)})

    # How did past projections do?
    st.subheader("How it did")
    graded = graded_projections(scoring)
    c = st.columns([3, 1])
    c[0].caption("Each week's projections graded against actual points. **Before kickoff** = the last projection the "
                 "app saved before the game started (saved whenever projections are computed: opening the app, "
                 "Retrain, or `python -m fantasy.tracking snapshot`). **Reconstructed** = a model trained only on "
                 "earlier weeks, run after the fact for games with nothing saved. It knows who was active, so it's "
                 "slightly easier than the real thing.")
    if c[1].button("Reconstruct past weeks", key="reconstruct",
                   help="Fill played games that have no saved projection. About 30–60 seconds per week."):
        with st.status("Reconstructing…") as status:
            done = tracking.reconstruct(scoring, CURRENT_SEASON, progress=status.write)
            status.update(label=f"Filled weeks: {', '.join(map(str, done)) or 'none needed'}", state="complete")
        graded_projections.clear()
        st.rerun()
    if graded.empty:
        st.info("Nothing to grade yet. Click **Reconstruct past weeks** to fill this season so far.")
    else:
        summary = tracking.week_summary(graded)
        tot = graded[(graded["proj"] >= 5) | (graded["base"] >= 5)]
        m = st.columns(5)
        et = tot[tot["espn_proj"].notna()]
        m[0].metric("Model avg miss", f"{np.mean(np.abs(tot['actual'] - tot['proj'])):.2f}",
                    f"{np.mean(np.abs(tot['actual'] - tot['proj'])) - np.mean(np.abs(tot['actual'] - tot['base'])):+.2f} vs baseline",
                    delta_color="inverse")
        m[1].metric("Baseline avg miss", f"{np.mean(np.abs(tot['actual'] - tot['base'])):.2f}")
        if len(et):
            ss_m = 100 * model._pair_accuracy(et.rename(columns={"actual": "y"}), "proj")
            ss_e = 100 * model._pair_accuracy(et.rename(columns={"actual": "y"}), "espn_proj")
            m[2].metric("Start/sit vs ESPN", f"{ss_m:.1f}%", f"{ss_m - ss_e:+.1f} vs ESPN's {ss_e:.1f}%",
                        help="Close calls (baselines within 3 points) over every graded week, on players ESPN projected.")
        m[3].metric("Inside Low–High", f"{100 * tot['in_range'].mean():.0f}%", "target 60%", delta_color="off")
        m[4].metric("Weeks graded", len(summary))
        fig = go.Figure()
        for name, col, color in (("Baseline", "Baseline miss", APPROACH_COLORS["Baseline"]),
                                 ("ESPN", "ESPN miss", APPROACH_COLORS["ESPN"]),
                                 ("Model", "Model miss", APPROACH_COLORS["Model"])):
            fig.add_scatter(x=summary["Week"], y=summary[col], name=name, mode="lines+markers",
                            line=dict(color=color, width=2.5))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Avg miss (pts)",
                          xaxis=dict(title="Week", dtick=1), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(summary.style.format({c: "{:.1f}" for c in summary.columns if summary[c].dtype.kind == "f"}
                                          | {"Model miss": "{:.2f}", "Baseline miss": "{:.2f}", "ESPN miss": "{:.2f}"}),
                     hide_index=True, width="stretch")
        st.caption("Over fantasy-relevant players (projected or averaging 5+ points). Start/sit % = close calls "
                   "(baselines within 3 points) the model got right; one week is a small sample, so expect swings. "
                   "ESPN columns use the players ESPN projected; “Model start/sit % (ESPN rows)” grades the model on "
                   "those same players. Weeks before the model used ESPN were graded with ESPN's stored projection.")

        weeks = sorted(graded["week"].unique())
        c = st.columns([1, 2, 2])
        wk = c[0].selectbox("Week", weeks, index=len(weeks) - 1, key="grade_week")
        gpos = c[1].radio("Position", ["All", "QB", "RB", "WR", "TE", "K", "DST"], horizontal=True, key="grade_pos")
        relevant = c[2].toggle("Only projected or averaging 5+", value=True, key="grade_relevant")
        g = graded[graded["week"] == wk]
        if gpos != "All":
            g = g[g["position"] == gpos]
        if relevant:
            g = g[(g["proj"] >= 5) | (g["base"] >= 5)]
        gt = pd.DataFrame({
            "Player": g["player"].to_numpy(), "Pos": g["position"].to_numpy(), "Team": g["team"].to_numpy(),
            "Opp": np.where(g["venue"] == "Away", "@" + g["opp"], "vs " + g["opp"]),
            "Baseline": g["base"].to_numpy(), "Proj": g["proj"].to_numpy(), "ESPN": g["espn_proj"].to_numpy(),
            "Low": g["floor"].to_numpy(),
            "High": g["ceiling"].to_numpy(), "Actual": g["actual"].to_numpy(), "Miss": g["miss"].to_numpy(),
            "In range": np.where(g["in_range"], "✓", ""), "Source": g["source"].to_numpy(),
        }, index=g["player_id"].to_numpy()).sort_values("Proj", ascending=False)
        gt = mark(gt)
        st.dataframe(gt.style.format({col: "{:.1f}" for col in gt.columns if gt[col].dtype.kind == "f"})
                     .background_gradient(subset=["Miss"], cmap="RdBu", vmin=-12, vmax=12),
                     hide_index=True, width="stretch", height=480,
                     column_config={"Player": st.column_config.TextColumn(pinned=True)})
        st.caption("Miss = actual minus projected (blue = beat the projection, red = fell short). A projected player "
                   "who didn't play counts as 0.")


# ---------------------------------------------------------------- scouting report
@st.cache_data(ttl=3600, show_spinner="Loading play-by-play…")
def scouting_pbp(season: int) -> pd.DataFrame:
    return scouting.load_pbp(season, CURRENT_SEASON)


@st.cache_data(ttl=3600, show_spinner="Loading snap counts…")
def scouting_snaps(season: int) -> pd.DataFrame:
    return roles.load_snaps([season], CURRENT_SEASON, load((season,)))


@st.cache_data(ttl=3600, show_spinner="Loading injury reports…")
def scouting_injuries(season: int) -> pd.DataFrame:
    return scouting.load_injury_reports(season, CURRENT_SEASON)


PCT = "{:.0%}"


def situation_tab(pid: str, team: str, position: str, p_full: pd.DataFrame) -> None:
    """His own record in games like his next one (venue, favored or not, similar defense), with his current team."""
    nxt = upcoming()
    if CURRENT_SEASON not in seasons or team not in nxt.index:
        st.info("No upcoming game this season.")
        return
    g = nxt.loc[team]
    strength = scouting.defense_strength(p_full)
    hist = scouting.with_strength(p_full[(p_full["player_id"] == pid) & (p_full["team"] == team)], strength)
    if hist.empty:
        st.info(f"No games with {team} in the seasons picked.")
        return
    spread = g["team_spread"]
    fav = None if pd.isna(spread) else ("Favored" if spread > 0 else ("Underdog" if spread < 0 else "Pick'em"))
    conditions = {g["venue"]: hist["venue"] == g["venue"]}
    if fav:
        conditions[fav] = hist["favorite"] == fav
    opp = strength[(strength["season"] == CURRENT_SEASON) & (strength["opp"] == g["opp"])
                   & (strength["position"] == position)]
    z = opp["opp_z"].iloc[0] if len(opp) else np.nan
    priors, league_only, league_note = {}, set(), ""
    if pd.notna(z):
        mask, w, enough = scouting.similar_defense(hist, z)
        label = f"Similar defense (±{w:g} SD)"
        conditions[label] = mask
        all_log = scouting.with_strength(p_full, strength)
        effect, n_league = scouting.league_matchup_effect(all_log, position, z, hist["pts"].mean())
        priors[label] = effect
        if not enough:
            league_only.add(label)
        league_note = (f" Against defenses like {g['opp']}, comparable {position}s score {effect:+.1f} vs their "
                       f"average ({n_league} games league-wide).")
        if not enough:
            league_note += (f" He has only {int(mask.sum())} game{'s' if mask.sum() != 1 else ''} even at ±{w:g} SD, so the estimate uses the "
                            "league-wide number.")
    table, alike, sm = scouting.situation_match(hist, conditions, priors, league_only)

    line = f", {'favored by' if spread > 0 else 'underdog by'} {abs(spread):g}" if fav and spread else ""
    opp_txt = (f"{g['opp']} ranks #{int(opp['opp_rank'].iloc[0])} against {position}s, {z:+.2f} SD "
               f"({scouting.band(z).lower()})" if pd.notna(z) else "")
    st.markdown(f"**Week {g['week']} {'vs' if g['venue'] == 'Home' else '@'} {g['opp']}**{line}. {opp_txt}.{league_note}")
    c = st.columns(4)
    c[0].metric(f"Avg with {team}", f"{sm['base']:.1f}", help=f"{sm['games']} games in the seasons picked")
    c[1].metric("Situation estimate", f"{sm['estimate']:.1f}", f"{sm['estimate'] - sm['base']:+.1f}",
                help="His average plus each condition's difference, shrunk toward zero when it rests on few games")
    c[2].metric("Look-alike games avg / median", f"{sm['alike_avg']:.1f} / {sm['alike_median']:.1f}"
                if sm["alike_n"] else "–", help="Games matching at least two of the conditions")
    c[3].metric("Look-alikes with 10+ pts", f"{sm['alike_10']:.0%}" if sm["alike_n"] else "–",
                help=f"{sm['alike_n']} look-alike games")
    st.dataframe(table.style.format("{:.1f}", subset=["Avg pts", "Median pts"], na_rep="–")
                 .format("{:+.1f}", subset=["Difference", "League-wide", "Counted"], na_rep="–"),
                 hide_index=True, width="stretch")
    cols = ["season", "week", "opp", "venue", "favorite", "opp_z", "result", "targets", "carries", "pts", "Matches"]
    with st.expander("By defense strength (five bands)"):
        st.dataframe(scouting.band_table(hist).style.format("{:.1f}", subset=["Avg pts", "Median pts"], na_rep="–"),
                     width="stretch")
        st.caption("Bands by points allowed to the position, in standard deviations from that season's average: "
                   "very tough < −1, tough −1 to −0.35, average ±0.35, soft 0.35 to 1, very soft > 1.")
    if not alike.empty:
        with st.expander(f"Look-alike games ({len(alike)})"):
            st.dataframe(alike[[c for c in cols if c in alike.columns]].round(2), hide_index=True, width="stretch")
    st.caption(f"Only games with {team}, since a split reflects how his team plays in that spot. “Similar defense” "
               f"compares games against defenses within ±{scouting.SIMILAR_SD:g} SD of this opponent's points allowed, "
               f"widening up to ±{scouting.WIDEN[-1]:g} until it holds {scouting.MIN_SIMILAR} games, so there's no tier "
               f"border. “Counted” blends his split with the usual value, n/(n+{scouting.SHRINK}) his: the league-wide "
               "matchup effect for the defense, zero for the others. If even the widest window is short, the defense "
               "row uses the league-wide effect alone. Pick more seasons in the sidebar for a bigger sample.")


def scouting_report(pid: str, plog: pd.DataFrame) -> None:
    """Why the player scores what he scores: role trend, big vs bad weeks, game script, quarters, matchup, injuries."""
    st.subheader("Scouting report")
    sea = int(plog["season"].max())
    position = plog["position"].iloc[-1]
    team_log = prepare((sea,), scoring, False, False)
    cur = team_log[team_log["player_id"] == pid].sort_values("week")
    if cur.empty:
        st.info(f"No regular-season games in {sea}.")
        return
    rec_pts = data.REC_PTS[scoring]
    trend = scouting.usage_trend(cur, team_log, scouting_snaps(sea))
    summary = scouting.usage_summary(trend)
    bb = scouting.boom_bust(trend, cur)
    pbp = scouting_pbp(sea)
    quarters = scouting.quarter_points(pbp, pid, cur["game_id"].tolist(), rec_pts)
    script = scouting.game_script(pbp, pid, cur.set_index("game_id")["team"], rec_pts)
    split_seasons = tuple(sorted(seasons))
    p_full = prepare(split_seasons, scoring, False, playoffs)
    p_asof = prepare(split_seasons, scoring, True, playoffs)
    check = scouting.split_check(p_full[p_full["player_id"] == pid], "opp_tier", p_asof[p_asof["player_id"] == pid])

    st.caption(f"{sea} regular season. Role, game script and quarters use this season only; the split check uses "
               f"every season picked in the sidebar.")
    notes = scouting.findings(position, summary, bb, script, quarters, check)
    if notes:
        st.markdown("\n".join(f"- {n}" for n in notes))

    t_week, t_role, t_bb, t_script, t_q, t_team, t_split, t_def, t_inj = st.tabs(
        ["This week's situation", "Role", "Big vs bad weeks", "Game script", "By quarter", "Target competition",
         "Split check", "Defense vs. position", "Injury report"])
    with t_week:
        situation_tab(pid, cur["team"].iloc[-1], position, p_full)
    with t_role:
        if not summary.empty:
            st.dataframe(summary.style.format({c: "{:.1f}" for c in summary.columns[1:]})
                         .format(PCT, subset=pd.IndexSlice[summary["Measure"].isin(["Snap %", "Target share", "Carry share"]),
                                                           summary.columns[1:]]),
                         hide_index=True, width="stretch")
        games = trend["season"].astype(str) + " W" + trend["week"].astype(str)
        fig = go.Figure()
        for color, (col, name) in zip(SERIES_COLORS, [("snap", "Snap %"), ("tgt_share", "Target share"),
                                                       ("carry_share", "Carry share")]):
            if trend[col].fillna(0).sum() > 0:
                fig.add_scatter(x=games, y=trend[col], mode="lines+markers", name=name, line=dict(color=color))
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_xaxes(type="category")
        fig.update_layout(height=300, margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
        st.caption("Shares are of the team's targets and carries that game. Snap % is offensive snaps.")
    with t_bb:
        if bb.empty:
            st.info("Needs at least 6 games.")
        else:
            n = bb.attrs["n"]
            st.markdown(f"His best {n} games averaged **{bb.attrs['boom_pts']:.1f}** pts, his worst {n} "
                        f"**{bb.attrs['bust_pts']:.1f}**. Factors are sorted by how much they differ.")
            vals = [f"Best {n} games", f"Worst {n} games"]
            pct_rows = bb["key"].isin(["snap", "tgt_share"])
            st.dataframe(bb.drop(columns="key").style.format("{:.1f}", subset=vals)
                         .format(PCT, subset=pd.IndexSlice[pct_rows.values, vals])
                         .format("{:+.1f}", subset=["Gap"]), hide_index=True, width="stretch")
            st.caption("Gap = difference in standard deviations (above ±1 is large). It shows what goes with big "
                       "weeks, not what causes them.")
    with t_script:
        st.dataframe(script.style.format(PCT, subset=["Share of team plays", "Team pass rate", "Target share",
                                                      "Carry share"], na_rep="–")
                     .format("{:.2f}", subset=["Pts per 10 team plays"], na_rep="–"), width="stretch")
        st.caption("Game state is the score when each play starts, from his team's side. Useful when you know "
                   "the spread: a big underdog spends more time trailing.")
    with t_q:
        q = quarters.copy()
        q.index = cur.set_index("game_id").loc[q.index].apply(lambda r: f"W{r['week']} {r['opp']}", axis=1)
        avg = q.mean()
        share = (avg[scouting.QUARTERS] / avg["Total"]) if avg["Total"] else avg[scouting.QUARTERS] * 0
        st.dataframe(pd.DataFrame({"Avg pts": avg[scouting.QUARTERS], "Share of points": share})
                     .style.format({"Avg pts": "{:.1f}", "Share of points": PCT}), width="stretch")
        with st.expander("Game by game"):
            st.dataframe(q.round(1), width="stretch")
        st.caption("Rebuilt from play-by-play; totals can differ from the box score by a few tenths.")
    with t_team:
        st.dataframe(scouting.target_competition(team_log, cur["team"].iloc[-1]), width="stretch")
        st.caption(f"Targets for {cur['team'].iloc[-1]}'s leading pass-catchers over its last 6 games.")
    with t_split:
        st.dataframe(check.style.format({c: "{:.1f}" for c in check.columns if "pts" in c.lower() or "Avg" in c}),
                     hide_index=True, width="stretch")
        st.caption("Opponent tier split. “Ranks known at the time” ranks each defense using only the weeks before "
                   "the game, the way you'd have seen it when deciding. A split that disappears there, or that "
                   "rests on one big game, won't predict the next one.")
    with t_def:
        nxt = upcoming()
        team = cur["team"].iloc[-1]
        default = nxt.loc[team, "opp"] if team in nxt.index else None
        c = st.columns(3)
        d_season = c[0].selectbox("Season", sorted(seasons, reverse=True), key="scout_def_season")
        d_log = prepare((d_season,), scoring, False, False)
        teams = sorted(d_log["opp"].dropna().unique())
        d_team = c[1].selectbox("Defense", teams, index=teams.index(default) if default in teams else 0,
                                key=f"scout_def_team_{pid}")  # per player, so it starts at his next opponent
        last_wk = int(d_log["week"].max())
        thru = c[2].number_input("Through week", 1, last_wk, last_wk, key="scout_def_week")
        ds = scouting.defense_split(d_log, position, d_season, int(thru))
        if d_team in ds.index:
            row = ds.loc[[d_team]]
            row.loc["League average"] = ds.mean()
            for col in ("Rush rank", "Rec rank", "Total rank"):
                row.loc["League average", col] = np.nan
            st.dataframe(row.style.format("{:.1f}", na_rep="–")
                         .format("{:.0f}", subset=["Games", "Rush TDs", "Rec TDs", "Rush rank", "Rec rank", "Total rank"],
                                 na_rep="–"), width="stretch")
        if default and d_team == default:
            st.caption(f"{d_team} is {team}'s next opponent.")
        st.caption(f"Per game, allowed to {position}s. Ranks: 1 = allows the fewest (toughest), 32 = the most. "
                   "Rushing and receiving are split so you can match them to how the player is used.")
    with t_inj:
        inj = scouting.injury_history(scouting_injuries(sea), pid)
        if inj.empty:
            st.info(f"Not on an injury report in {sea}.")
        else:
            st.dataframe(inj, hide_index=True, width="stretch")
            st.caption("Practice status is from the latest report that week; game status is Friday's designation.")


# ---------------------------------------------------------------- player
with tab_player:
    on_change = remember("player", players.index, players.index[0])
    pid = st.selectbox("Player", players.index, format_func=labels.get, key="player", on_change=on_change)
    plog = df[df["player_id"] == pid]
    v = an._volatility_one(plog)

    c = st.columns(6)
    c[0].metric("Games", int(v["Games"]))
    c[1].metric("Avg pts", f"{v['Avg pts']:.1f}")
    c[2].metric("Avg finish", f"#{v['Avg finish']:.1f}")
    c[3].metric("Top-12 weeks", f"{v['Top-12 %']:.0f}%")
    c[4].metric("Avg rank jump", f"{v['Avg rank jump']:.1f}" if pd.notna(v["Avg rank jump"]) else "–",
                help="Average change in weekly finish from one game to the next")
    c[5].metric("Bust weeks", f"{v['Bust %']:.0f}%", help=f"Finished worse than #{an.BUST_RANK[plog['position'].iloc[-1]]}")

    st.subheader("Weekly finish")
    st.plotly_chart(finish_chart(plog), width="stretch")

    st.subheader("Splits")
    splits = splits_bar(plog, an.SPLITS, "psplit")

    with st.expander("All splits table"):
        st.dataframe(splits.style.format({"Avg pts": "{:.1f}", "vs. overall": "{:+.1f}", "Median pts": "{:.1f}",
                                          "Avg finish": "{:.1f}", "Top-12 %": "{:.0f}"}),
                     hide_index=True, width="stretch")
    st.subheader("Week by week")
    comp = an.score_components(plog, data.REC_PTS[scoring])
    st.plotly_chart(breakdown_chart(plog, comp), width="stretch")

    used = [c for c in comp.columns if comp[c].abs().sum() > 0]
    stat_cols = an.RANKING_STATS[plog["position"].iloc[-1]]
    weekly = pd.concat([
        plog[["season", "week", "team", "opp", "venue", "result", "team_qb", "oc", "play_caller", "opp_rank", "pts", "finish"]],
        comp[used].round(1).add_prefix("Pts: "),
        plog[stat_cols].rename(columns=an.STAT_LABELS),
    ], axis=1).rename(columns={"season": "Season", "week": "Wk", "team": "Team", "opp": "Opp", "venue": "Venue",
                               "result": "Result", "team_qb": "Team QB", "oc": "Off. coordinator",
                               "play_caller": "Play-caller", "opp_rank": "Opp rank", "pts": "Pts", "finish": "Finish"})
    st.dataframe(weekly.iloc[::-1], hide_index=True, width="stretch",
                 column_config={"Pts": st.column_config.NumberColumn(format="%.1f")})
    st.caption("The “Pts:” columns show where each week's score came from and add up to Pts. "
               "Team QB is the team's starter that game, from nflverse.")

    scouting_report(pid, plog)

# ---------------------------------------------------------------- compare
with tab_compare:
    on_change = remember("compare", players.index, list(players.index[:2]))
    picks = st.multiselect("Players (up to 4)", players.index, format_func=labels.get, max_selections=4,
                           key="compare", on_change=on_change)
    if picks:
        cmp = df[df["player_id"].isin(picks)]
        names = {p: players.loc[p, "player"] for p in picks}
        color_map = {names[p]: PLAYER_COLORS[i] for i, p in enumerate(picks)}

        vol = pd.DataFrame({names[p]: an._volatility_one(cmp[cmp["player_id"] == p]) for p in picks}).T.astype(float)
        st.subheader("Consistency & rank swing")
        st.dataframe(vol.round(1), width="stretch")

        left, right = st.columns(2)
        with left:
            st.markdown("**Weekly finish distribution** (lower = better)")
            fig = px.box(cmp.assign(Player=cmp["player_id"].map(names)), x="Player", y="finish", color="Player",
                         points="all", color_discrete_map=color_map,
                         hover_data={"season": True, "week": True, "opp": True, "pts": ":.1f", "Player": False})
            fig.update_yaxes(autorange="reversed", title="Weekly finish")
            fig.update_layout(height=420, showlegend=False, margin=dict(t=10, b=10))
            st.plotly_chart(fig, width="stretch")
        with right:
            split_name = st.selectbox("Split", list(an.SPLITS), key="csplit")
            rows = []
            for p in picks:
                t = an.split_table(cmp[cmp["player_id"] == p])
                rows.append(t[t["Split"] == split_name].assign(Player=names[p]))
            s = pd.concat(rows)
            fig = px.bar(s, x="Value", y="Avg pts", color="Player", barmode="group", color_discrete_map=color_map,
                         hover_data={"Games": True, "Avg finish": ":.1f", "vs. overall": ":+.1f"})
            fig.update_layout(height=420, margin=dict(t=10, b=10), bargap=0.25, bargroupgap=0.08,
                              legend=dict(orientation="h", y=1.1, title=None), xaxis_title=None)
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- team
@st.cache_data(show_spinner="Loading box scores…")
def box_scores(seasons: tuple[int, ...], playoffs: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = data.load_player_stats(list(seasons), CURRENT_SEASON)
    if not playoffs:
        raw = raw[raw["season_type"] == "REG"]
    return raw, data.team_scores(list(seasons), CURRENT_SEASON)


# Columns where a bigger number is bad for the team, flagged in the overview caption
WORSE_IF_HIGHER = ["Pts allowed", "Yds allowed", "INT thrown", "Sacked", "Fum lost"]

with tab_team:
    raw, scores = box_scores(tuple(sorted(seasons)), playoffs)
    c = st.columns([1, 1, 1, 2])
    t_season = c[0].selectbox("Season", sorted(seasons, reverse=True), key="tseason")
    side = c[1].radio("Stats", ["Offense", "Defense"], horizontal=True, key="tside")
    t_per_game = c[2].toggle("Per game", value=True, key="tpergame")

    st.subheader("League overview")
    season_raw = raw[raw["season"] == t_season]
    season_weeks = sorted(season_raw["week"].unique())
    ov_weeks = (st.select_slider("Weeks", season_weeks, value=(season_weeks[0], season_weeks[-1]),
                                   key=f"tover_weeks_{t_season}",
                                   help="Narrow the range to see recent form. When it doesn't cover the whole season, "
                                        "a change column compares points per game in these weeks with the other weeks.")
                if len(season_weeks) > 1 else (season_weeks[0], season_weeks[0]))
    c = st.columns([1, 2])
    show_form = c[0].toggle("Recent form", value=True, key="tover_form",
                            help="Add each team's points by game, its average over the last 2, 3 and 4 games, and "
                                 "its trend, all within the selected weeks.")
    adjusted = c[1].radio("Form based on", ["Raw", "Opponent-adjusted"], horizontal=True, key="tover_adj",
                          disabled=not show_form,
                          help="Opponent-adjusted = each game's points minus what that opponent usually allows (or "
                               "scores, for Defense), so an easy schedule doesn't look like improvement.") == "Opponent-adjusted"
    in_range = season_raw["week"].between(*ov_weeks)
    overview = an.team_overview(season_raw[in_range], scores, side, t_per_game)
    pts_col = "Pts" if side == "Offense" else "Pts allowed"
    change_col = None
    if (~in_range).any():
        # Points per game in the chosen weeks vs. the rest of the season: who's trending up or down
        now = an.team_overview(season_raw[in_range], scores, side, True)[pts_col]
        other = an.team_overview(season_raw[~in_range], scores, side, True)[pts_col]
        change_col = f"{pts_col}/g change"
        overview.insert(overview.columns.get_loc(pts_col) + 1, change_col, now - other)
    num_fmt = "{:.1f}" if t_per_game else "{:.0f}"
    ov_fmt = ({col: num_fmt for col in overview.columns if col != "G"} | ({"Sacks": "{:.1f}"} if side == "Defense" else {})
              | ({change_col: "{:+.1f}"} if change_col else {}))
    plain = [col for col in overview.columns if col not in ("G", change_col)]
    form_cols, last_cols = [], []
    better = 1 if side == "Offense" else -1  # scoring more is good; allowing more is bad
    if show_form:
        # Opponents' "usual" comes from the whole season, so it doesn't change with the week range
        season_scores = an.opponent_adjusted(scores[scores["game_id"].isin(season_raw["game_id"])])
        played = season_scores[season_scores["game_id"].isin(season_raw.loc[in_range, "game_id"])]
        key = "for" if side == "Offense" else "against"
        form = an.recent_form(played, f"adj_{key}" if adjusted else f"pts_{key}").reindex(overview.index)
        last_cols = [col for col in form.columns if col.startswith("Last ")]
        # Schedule: how many points the last 3 opponents usually allow (Offense) or score (Defense) vs. league average
        form["Schedule"] = (played.sort_values(["season", "week"]).groupby("team").tail(3)
                            .groupby("team")[f"sched_{key}"].mean().reindex(overview.index))
        form_cols = ["By week", *last_cols, "Trend", "Schedule"]
        at = overview.columns.get_loc(change_col or pts_col) + 1
        for i, col in enumerate(form_cols):
            overview.insert(at + i, col, form[col])
        ov_fmt |= ({col: "{:+.1f}" if adjusted else "{:.1f}" for col in last_cols}
                   | {"Trend": "{:+.1f}", "Schedule": "{:+.1f}"})
    styled = overview.style.format(ov_fmt, na_rep="–").background_gradient(subset=plain, cmap="Blues")
    if show_form:
        # Color each last-N average by how far it is from the team's own average in these weeks
        cmap = matplotlib.colormaps["RdBu"]
        def vs_avg(column):
            diff = better * (column - form["Avg"]) / 8
            return [f"background-color: {matplotlib.colors.to_hex(cmap(0.5 + 0.5 * max(-1, min(1, d))))}; color: "
                    f"{'white' if abs(d) > 0.6 else 'black'}" if pd.notna(d) else "" for d in diff]
        styled = styled.apply(vs_avg, subset=last_cols).background_gradient(
            subset=["Trend"], cmap="RdBu" if side == "Offense" else "RdBu_r", vmin=-3, vmax=3)
        # Schedule: blue = easy for this team (opponents allow more on Offense / score less on Defense)
        styled = styled.background_gradient(subset=["Schedule"], cmap="RdBu" if side == "Offense" else "RdBu_r",
                                            vmin=-6, vmax=6)
    if change_col:
        lim = max(overview[change_col].abs().max(), 1)
        # Blue = improving: scoring more on offense, allowing less on defense
        styled = styled.background_gradient(subset=[change_col], cmap="RdBu" if side == "Offense" else "RdBu_r",
                                            vmin=-lim, vmax=lim)
    # Stable key: changing the weeks or Per game updates the table in place, keeping its sort and selection
    event = st.dataframe(styled, width="stretch", height=36 * len(overview) + 40, on_select="rerun",
                         selection_mode="single-row", key=f"tover_{t_season}",
                         column_config={"By week": st.column_config.LineChartColumn(
                             f"{pts_col} vs. expected" if adjusted else f"{pts_col} by game",
                             y_min=float(min(map(min, overview["By week"].dropna()))) if adjusted else 0,
                             y_max=float(max(map(max, overview["By week"].dropna()))), width="small")}
                         if show_form else None)
    worse = [col for col in WORSE_IF_HIGHER if col in overview.columns]
    st.caption("Click a row to open that team below. Click a column header to sort. Darker = more"
               + (f"; for {', '.join(worse)}, more is worse." if worse else ".")
               + (f" {change_col} = points per game in weeks {ov_weeks[0]}–{ov_weeks[1]} minus the other weeks this "
                  f"season; blue = improving ({'scoring more' if side == 'Offense' else 'allowing fewer'}), red = "
                  "getting worse." if change_col else "")
               + (f" Recent form: Last 2/3/4 = {pts_col.lower()} per game over the team's last 2, 3 and 4 games in "
                  "these weeks, colored by how far that is from the team's own average here (blue = better, red = "
                  f"worse). Trend = {pts_col.lower()} gained per game, from a straight line through every game in "
                  "these weeks (+1.5 = about 1.5 more each game). "
                  + ("Opponent-adjusted: every number is points minus what that opponent usually "
                     + ("allows" if side == "Offense" else "scores")
                     + " in its other games this season, so +4 = 4 better than the average team would do against "
                     "the same opponents. " if adjusted else "")
                  + f"Schedule = how many points the last 3 opponents usually {'allow' if side == 'Offense' else 'score'} "
                  "compared with league average; blue = an easy recent schedule, red = a hard one. If scoring is up "
                  "but Schedule is blue, check the adjusted view before believing it. "
                  "Byes are skipped, so “last 3” is the last 3 games "
                  "played." if show_form else "")
               + (" Yds allowed = opponents' passing yards minus sack yards plus rushing yards." if side == "Defense" else ""))
    picked = overview.index[event.selection.rows[0]] if event.selection.rows else None
    # Only a click picks a team. When the weeks or view change, a sorted table can re-sort under the checkmark,
    # so ignore selection changes on those reruns rather than jumping to a different team.
    view = (side, t_per_game, ov_weeks, show_form)
    clicked = st.session_state.get("tover_view") == view
    if clicked and picked is not None and picked != st.session_state.get("tover_applied"):
        st.session_state["saved_team"] = picked
    st.session_state["tover_applied"] = picked
    st.session_state["tover_view"] = view

    st.divider()
    c = st.columns([1, 3])
    teams = sorted(df["team"].dropna().unique())
    # Default to the team of the player open in the Player tab
    player_team = players.loc[st.session_state["player"], "team"] if st.session_state.get("player") in players.index else teams[0]
    on_change = remember("team", teams, player_team)
    team = c[0].selectbox("Team", teams, key="team", on_change=on_change)
    tdf = df[(df["team"] == team) & (df["season"] == t_season)]
    if tdf.empty:
        st.info(f"No {team} games in {t_season}.")
    else:
        season_tdf = tdf
        weeks_played = sorted(tdf["week"].unique())
        t_weeks = (c[1].select_slider("Weeks", weeks_played, value=(weeks_played[0], weeks_played[-1]), key=f"tweeks_{team}_{t_season}")
                   if len(weeks_played) > 1 else (weeks_played[0], weeks_played[0]))
        tdf = tdf[tdf["week"].between(*t_weeks)]

        c = st.columns(2)
        # Options come from the whole season so changing the weeks doesn't reset these filters
        qbs = list(season_tdf.groupby("team_qb")["game_id"].nunique().sort_values(ascending=False).index)
        pick_qbs = c[0].multiselect("Starting QB", qbs, default=qbs, key=f"tqbs_{team}_{t_season}",
                                    help="Only count games these QBs started")
        roster = an.player_index(season_tdf)
        roster = roster.assign(n=season_tdf.groupby("player_id")["targets"].sum()).sort_values("n", ascending=False)
        with_player = c[1].selectbox("Only games where this player played", [None] + list(roster.index),
                                     format_func=lambda p: "All games" if p is None else with_owner(roster.loc[p, "label"], p),
                                     key=f"twith_{team}_{t_season}")
        tdf = tdf[tdf["team_qb"].isin(pick_qbs)]
        if with_player is not None:
            tdf = tdf[tdf["game_id"].isin(tdf.loc[tdf["player_id"] == with_player, "game_id"])]

        if tdf.empty:
            st.info("No games match these filters.")
        else:
            n_games = tdf["game_id"].nunique()
            per_game = tdf.groupby("game_id")[["team_targets", "team_air_yards"]].first()
            pass_att = tdf.groupby("game_id")["attempts"].sum()
            k = st.columns(4)
            k[0].metric("Games", n_games)
            k[1].metric("Pass attempts / game", f"{pass_att.mean():.1f}")
            k[2].metric("Targets / game", f"{per_game['team_targets'].mean():.1f}")
            k[3].metric("Carries / game", f"{tdf.groupby('game_id')['carries'].sum().mean():.1f}")

            st.subheader(f"Who accounts for each {side.lower()} stat")
            stat_labels = list(an.SIDE_STATS[side])
            default = {"Offense": "Tgt", "Defense": "Sacks"}[side]
            b_stat = st.radio("Stat", stat_labels, index=stat_labels.index(default), horizontal=True, key=f"tbstat_{side}")
            traw = raw[(raw["team"] == team) & raw["game_id"].isin(tdf["game_id"].unique())]
            bd = an.player_breakdown(traw, side)
            team_total = bd[b_stat].sum() if not bd.empty else 0
            top = bd[bd[b_stat] != 0].sort_values(b_stat, ascending=False).head(12) if not bd.empty else bd
            if top.empty:
                st.info(f"No {b_stat} for {team} in these games.")
            else:
                share = top[b_stat] / team_total * 100 if team_total else top[b_stat] * 0
                fig = go.Figure()
                fig.add_bar(y=top["Player"] + " (" + top["Pos"] + ")", x=top[b_stat], orientation="h",
                            marker_color=PLAYER_COLORS[0], text=share.map(lambda v: f"{v:.0f}%"), textposition="outside", cliponaxis=False,
                            customdata=list(zip(share, top["G"], top[b_stat] / top["G"])),
                            hovertemplate=f"%{{y}}: %{{x:.4g}} {b_stat} (%{{customdata[0]:.1f}}% of team)"
                                          "<br>%{customdata[1]} G, %{customdata[2]:.2f} per game<extra></extra>")
                fig.update_layout(height=80 + 32 * len(top), margin=dict(t=10, b=10, r=60), xaxis_title=b_stat,
                                  showlegend=False, bargap=0.3)
                fig.update_yaxes(autorange="reversed", title=None)
                st.plotly_chart(fig, width="stretch")
                st.caption(f"{team} total: {team_total:.4g} {b_stat} in {tdf['game_id'].nunique()} games. "
                           "Labels show each player's share of the team total. The filters above (weeks, QB, games "
                           "a player played) pick which games count"
                           + (", so they apply to the defense too." if side == "Defense" else "."))
            with st.expander(f"All {side.lower()} stats by player", expanded=False):
                table = bd.sort_values(b_stat, ascending=False)
                table.insert(3, f"{b_stat} share %", table[b_stat] / team_total * 100 if team_total else 0.0)
                st.dataframe(table.style.format({col: "{:.1f}" for col in table.columns if table[col].dtype.kind == "f"}
                                                | {col: "{:.0f}" for col in table.columns
                                                   if table[col].dtype.kind == "f" and col not in ("Sacks", f"{b_stat} share %")
                                                   and table[col].eq(table[col].round()).all()}),
                             hide_index=True, width="stretch",
                             column_config={"Player": st.column_config.TextColumn(pinned=True)})

            dist = mark(an.team_distribution(tdf))
            top = dist[dist["Tgt"] > 0].head(10)
            st.subheader("Who gets the targets")
            fig = go.Figure()
            fig.add_bar(y=top["Player"], x=top["Tgt share %"], orientation="h", name="Share of all team targets",
                        marker_color=PLAYER_COLORS[0], customdata=top[["G", "Tgt", "Tgt/G"]],
                        hovertemplate="%{y}: %{x:.1f}% of targets<br>%{customdata[1]:.0f} targets in "
                                      "%{customdata[0]} G (%{customdata[2]:.1f}/G)<extra></extra>")
            fig.add_scatter(y=top["Player"], x=top["Share when active %"], mode="markers", name="Share in games played",
                            marker=dict(symbol="diamond", size=11, color=PLAYER_COLORS[1], line=dict(width=1.5, color="white")),
                            hovertemplate="%{y}: %{x:.1f}% of targets in games played<extra></extra>")
            fig.update_layout(height=80 + 36 * len(top), margin=dict(t=10, b=10), xaxis_title="% of team targets",
                              legend=dict(orientation="h", y=1.08, title=None), bargap=0.3)
            fig.update_yaxes(autorange="reversed", title=None)
            st.plotly_chart(fig, width="stretch")
            st.caption("Bars divide by every game in the filter. Diamonds only count games the player appeared in, "
                       "so a player who missed time isn't undersold.")

            share_stats = {"Targets": ("targets", "Tgt", "targets"), "Carries": ("carries", "Car", "carries"),
                           "Fantasy points": ("pts", "Pts", "pts")}
            hdr = st.columns([2, 3])
            hdr[0].subheader("Share by week")
            share_of = hdr[1].radio("Share of", list(share_stats), horizontal=True, key="tshare")
            stat, rank_col, unit = share_stats[share_of]
            top5 = list(dist.sort_values(rank_col, ascending=False).index[:5])
            weekly, raw = an.weekly_shares(tdf, top5, stat)
            names = {p: dist.loc[p, "Player"] for p in top5}
            games = weekly.index.get_level_values(1).map(lambda w: f"W{w}")
            qb_by_week = tdf.groupby("week")["team_qb"].first().reindex(weekly.index.get_level_values(1)).values
            fig = go.Figure()
            for color, col in zip(SERIES_COLORS[:len(top5)] + ["#a3a29c"], top5 + ["Everyone else"]):
                name = names.get(col, col)
                extra = "<br>QB: %{customdata[1]}" if col == "Everyone else" else ""
                fig.add_bar(x=games, y=weekly[col], name=name, marker_color=color,
                            customdata=list(zip(raw[col], qb_by_week)),
                            hovertemplate=f"{name}: %{{y:.0f}}% (%{{customdata[0]:.4g}} {unit}){extra}<extra></extra>")
            fig.update_layout(barmode="relative", height=420, margin=dict(t=60, b=10), hovermode="x unified",
                              legend=dict(orientation="h", y=1.02, yanchor="bottom", title=None, traceorder="normal"),
                              bargap=0.25, yaxis_title=f"% of team {share_of.lower()}")
            if stat != "pts":  # points can go negative (turnovers), so let that axis size itself
                fig.update_yaxes(range=[0, 100])
            fig.update_xaxes(type="category", title=None)
            st.plotly_chart(fig, width="stretch")
            st.caption("Top 5 players by the chosen stat in these games. Targets count every position, "
                       "so “Everyone else” includes fullbacks and others.")

            st.subheader("Full breakdown")
            fmt = {col: "{:.1f}" for col in dist.columns if dist[col].dtype.kind == "f"}
            st.dataframe(dist.style.format(fmt), hide_index=True, width="stretch",
                         column_config={"Player": st.column_config.TextColumn(pinned=True)})

            if tdf["team_qb"].nunique() > 1:
                st.subheader("Target share by starting QB")
                by_qb = an.share_by_qb(tdf)
                by_qb.insert(0, "Player", by_qb.index.map(lambda p: dist.loc[p, "Player"] if p in dist.index else p))
                by_qb = by_qb.loc[[p for p in dist.index if p in by_qb.index]]
                st.dataframe(by_qb.style.format({col: "{:.1f}" for col in by_qb.columns if col != "Player"}),
                             hide_index=True, width="stretch")
                st.caption("Each column is that QB's starts only, so you can see who each QB looks for.")

# ---------------------------------------------------------------- rankings
with tab_rank:
    c = st.columns([2, 1, 2])
    slot = c[0].radio("Position", ["QB", "RB", "WR", "TE", "FLEX"], horizontal=True, key="rslot",
                      help="FLEX = RB, WR and TE together")
    r_season = c[1].selectbox("Season", sorted(seasons, reverse=True), key="rseason")
    season_df = df[df["season"] == r_season]
    last_week = int(season_df["week"].max())
    weeks = c[2].slider("Weeks", 1, last_week, (1, last_week), key="rweeks") if last_week > 1 else (1, 1)
    c = st.columns([1.4, 1, 1, 1.6])
    per_game = c[0].toggle("Per game", value=True, help="Volume stats per game. TDs and INTs stay as totals.")
    min_gp = c[1].number_input("Min games", 1, 17, 1, key="rmin")
    min_att = c[2].number_input("Min att. for rates", 1, 200, 10, key="rminatt",
                                help="YPC, Y/Tgt and the other rates are blank for players with fewer carries, "
                                     "targets, catches or pass attempts than this, since a few plays say little.")
    in_weeks = season_df[season_df["week"].between(*weeks)]
    r_slots, r_teams = league_shape()
    r_base = myteam.starter_baselines(in_weeks, r_slots, r_teams)
    table = add_vs_starter(an.rankings(in_weeks, slot, per_game, min_att), r_base)
    table = mark(table[table["GP"] >= min_gp])
    st.caption(f"{len(table)} players · {r_season} weeks {weeks[0]}–{weeks[1]} · {scoring} · ranked by total points. "
               "Click a column header to sort. Avg finish is the weekly rank within the player's own position. "
               "Rates: YPC = rushing yards per carry, Y/Tgt = receiving yards per target (counts incompletions, so "
               "it rewards being a good target), Y/Rec = per catch, Catch % = catches / targets, Y/A = passing yards "
               "per attempt. Volume still drives fantasy points: a high rate on few touches often falls back toward "
               "average as the workload grows.")
    st.caption(myteam.baseline_caption(r_base, r_teams))
    fmt = {c: "{:.1f}" for c in table.columns if table[c].dtype.kind == "f"} | {"vs starter": "{:+.1f}"}
    st.dataframe(table.style.format(fmt, na_rep="–").background_gradient(subset=["vs starter"], cmap="RdBu",
                                                                         vmin=-8, vmax=8),
                 hide_index=True, width="stretch", height=640, key="rank_table",
                 column_config={"Player": st.column_config.TextColumn(width="medium", pinned=True)})

# ---------------------------------------------------------------- kickers
def fmt_list(v) -> str:
    return "" if pd.isna(v) or v == "" else ", ".join(str(v).split(";"))


with tab_k:
    if kdf.empty:
        st.info("No kicker data for these seasons.")
    else:
        kickers = ranked_index(kdf)
        on_change = remember("kicker", kickers.index, kickers.index[0])
        kid = st.selectbox("Kicker", kickers.index, format_func=lambda p: with_owner(kickers.loc[p, "label"], p), key="kicker",
                           on_change=on_change)
        klog = kdf[kdf["player_id"] == kid]
        fg_made, fg_att = int(klog["fg_made"].sum()), int(klog["fg_att"].sum())
        xp_made, xp_att = int(klog["pat_made"].sum()), int(klog["pat_att"].sum())
        c = st.columns(6)
        c[0].metric("Avg pts", f"{klog['pts'].mean():.1f}", help="ESPN default kicker scoring")
        c[1].metric(f"FG ({fg_made / fg_att * 100:.0f}%)" if fg_att else "FG", f"{fg_made}/{fg_att}")
        c[2].metric("FG att / game", f"{fg_att / len(klog):.2f}")
        c[3].metric("XP", f"{xp_made}/{xp_att}")
        c[4].metric("Long", f"{int(klog['fg_long'].max())}" if fg_made else "–")
        c[5].metric("Avg finish", f"#{klog['finish'].mean():.1f}")
        next_game_note(klog["team"].iloc[-1], data.KICKER, "defense allows kickers")

        st.subheader("Kicks by game")
        missed = klog["fg_att"] - klog["fg_made"]
        counts = pd.DataFrame({"FG made": klog["fg_made"], "FG missed": missed})
        hover = klog.assign(made_d=klog["fg_made_list"].map(fmt_list), missed_d=klog["fg_missed_list"].map(fmt_list),
                            blocked_d=klog["fg_blocked_list"].map(fmt_list),
                            xp=klog["pat_made"].astype(int).astype(str) + "/" + klog["pat_att"].astype(int).astype(str))
        st.plotly_chart(stacked_chart(
            hover, counts,
            "%{customdata[0]}: %{customdata[1]:.0f} pts<br>Made: %{customdata[2]}<br>Missed: %{customdata[3]}"
            "<br>Blocked: %{customdata[4]}<br>XP: %{customdata[5]}",
            ["opp", "pts", "made_d", "missed_d", "blocked_d", "xp"], y_title="Field goal attempts",
            totals=klog["fg_att"]), width="stretch")
        st.caption("Bar height = field goal attempts (the number on top). Hover for the distances made and missed.")

        left, right = st.columns([2, 3])
        with left:
            st.markdown("**Field goals by distance**")
            st.dataframe(an.fg_by_distance(klog), hide_index=True, width="stretch",
                         column_config={"FG %": st.column_config.NumberColumn(format="%.0f%%")})
        with right:
            splits_bar(klog, an.KICKER_SPLITS, "ksplit")

        st.subheader("Game log")
        log_tbl = pd.DataFrame({
            "Season": klog["season"], "Wk": klog["week"], "Opp": klog["opp"], "Venue": klog["venue"],
            "Roof": klog["roof_type"], "Result": klog["result"],
            "FG": klog["fg_made"].astype(int).astype(str) + "/" + klog["fg_att"].astype(int).astype(str),
            "Made (yds)": klog["fg_made_list"].map(fmt_list), "Missed (yds)": klog["fg_missed_list"].map(fmt_list),
            "Blocked (yds)": klog["fg_blocked_list"].map(fmt_list),
            "XP": klog["pat_made"].astype(int).astype(str) + "/" + klog["pat_att"].astype(int).astype(str),
            "Pts": klog["pts"], "Finish": klog["finish"], "Opp rank": klog["opp_rank"],
        })
        st.dataframe(log_tbl.iloc[::-1], hide_index=True, width="stretch")

        st.subheader("Team kicking volume")
        k_season = st.selectbox("Season", sorted(seasons, reverse=True), key="kseason")
        vol = an.team_kicking(kdf[kdf["season"] == k_season])
        nxt = upcoming()
        if k_season == CURRENT_SEASON and not nxt.empty:
            vol["Next opp"] = nxt["opp"].reindex(vol.index)
            vol["Next opp allows FG att/G"] = vol["Next opp"].map(vol["Opp FG att/G vs them"])
            upfront = ["FG att/G", "Next opp", "Next opp allows FG att/G"]
            vol = vol[upfront + [c for c in vol.columns if c not in upfront]]
        st.caption("FG att/G = how often the team's kickers try a field goal per game. "
                   "“Opp FG att/G vs them” = how many field goals opponents try against that defense. "
                   "High numbers on the next opponent mean more chances for your kicker.")
        st.dataframe(vol.sort_values("FG att/G", ascending=False).style.format(
            {c: "{:.1f}" for c in vol.columns if vol[c].dtype.kind == "f"}), width="stretch", height=440)

# ---------------------------------------------------------------- D/ST
with tab_dst:
    if dstdf.empty:
        st.info("No team defense data for these seasons.")
    else:
        d_season = st.selectbox("Season", sorted(seasons, reverse=True), key="dseason")
        table = an.dst_table(dstdf[dstdf["season"] == d_season])
        table = mark(table, "DST-" + table.index.to_series())
        nxt = upcoming()
        if d_season == CURRENT_SEASON and not nxt.empty:
            ranks = matchup_ranks(data.DST)
            table["Next opp"] = nxt["opp"].reindex(table.index)
            table["Venue"] = nxt["venue"].reindex(table.index)
            table["Next opp rank"] = table["Next opp"].map(ranks["opp_rank"])
            table["Opp implied pts"] = nxt["opp_implied_total"].reindex(table.index)
            upfront = [c for c in ["Fantasy team"] if c in table.columns] + ["Avg pts", "Next opp", "Venue", "Next opp rank", "Opp implied pts"]
            table = table[upfront + [c for c in table.columns if c not in upfront]]
        st.caption("ESPN default D/ST scoring. Points allowed = the opponent's final score. "
                   "“Next opp rank” ranks offenses by D/ST points they give up: 1 = toughest offense to face, "
                   "32 = best matchup. A low opponent implied total is also a good sign.")
        st.dataframe(table.style.format({c: "{:.1f}" for c in table.columns if table[c].dtype.kind == "f"}),
                     width="stretch", height=440)

        teams = ranked_index(dstdf)
        on_change = remember("dst", teams.index, teams.index[0])
        did = st.selectbox("Team", teams.index, format_func=lambda p: with_owner(teams.loc[p, "player"], p), key="dst", on_change=on_change)
        dlog = dstdf[dstdf["player_id"] == did]
        c = st.columns(6)
        c[0].metric("Avg pts", f"{dlog['pts'].mean():.1f}")
        c[1].metric("Avg finish", f"#{dlog['finish'].mean():.1f}")
        c[2].metric("Sacks / game", f"{dlog['sacks'].mean():.1f}")
        c[3].metric("Takeaways / game", f"{(dlog['ints'] + dlog['fum_rec']).mean():.1f}")
        c[4].metric("Pts allowed / game", f"{dlog['pts_allowed'].mean():.1f}")
        c[5].metric("Yds allowed / game", f"{dlog['yds_allowed'].mean():.0f}")
        next_game_note(dlog["team"].iloc[-1], data.DST, "gives up to D/STs")

        st.subheader("Week by week")
        st.plotly_chart(stacked_chart(dlog, an.dst_components(dlog),
                                      "Total: %{y:.0f} vs %{customdata[0]} (%{customdata[1]})", ["opp", "opp_qb"]),
                        width="stretch")
        splits_bar(dlog, an.DST_SPLITS, "dsplit")
        st.caption("Opponent tier ranks the offense faced by the D/ST points it gives up (Tough = gives up the fewest).")
        d_tbl = pd.DataFrame({
            "Season": dlog["season"], "Wk": dlog["week"], "Opp": dlog["opp"], "Opp QB": dlog["opp_qb"],
            "Venue": dlog["venue"], "Result": dlog["result"], "Opp rank": dlog["opp_rank"], "Pts": dlog["pts"],
            "Finish": dlog["finish"], "Sacks": dlog["sacks"], "INT": dlog["ints"], "FR": dlog["fum_rec"],
            "TD": dlog["def_td"] + dlog["st_td"], "Safety": dlog["safeties"], "Blocks": dlog["blocks"],
            "Pts allowed": dlog["pts_allowed"], "Yds allowed": dlog["yds_allowed"],
        })
        st.dataframe(d_tbl.iloc[::-1], hide_index=True, width="stretch")

# ---------------------------------------------------------------- leaderboards
with tab_leaders:
    kind = st.radio("Leaderboard", ["Split difference", "Consistency / rank swing", "Rising floor (mean − std)"],
                    horizontal=True)
    c = st.columns(4)
    pos = c[0].multiselect("Positions", data.FANTASY_POSITIONS, default=data.FANTASY_POSITIONS)
    sub = df[df["position"].isin(pos)]

    if not pos:
        st.info("Pick at least one position.")
    elif kind == "Split difference":
        split_name = c[1].selectbox("Split", [s for s in an.SPLITS if s not in an.PLAYER_SPECIFIC_SPLITS])
        col = an.SPLITS[split_name]
        values = [v for v in an.TIER_ORDER if v in sub[col].unique()] if col == "opp_tier" else sorted(sub[col].dropna().unique())
        values = [v for v in values if v not in ("Unknown", "nan", "Neutral", "Tie", "Pick'em")]
        a_val = c[2].selectbox("Compare", values, index=len(values) - 1)
        b_val = c[3].selectbox("against", [v for v in values if v != a_val])
        min_g = st.slider("Minimum games in each group", 1, 10, 3)
        lb = mark(an.split_leaderboard(sub, col, a_val, b_val, min_g))
        st.caption(f"{len(lb)} players. Sorted by how many more points they score in “{a_val}” games than “{b_val}” games. "
                   "Small samples are noisy, so check the game counts.")
        st.dataframe(lb.style.format({c: "{:.1f}" for c in lb.columns if lb[c].dtype.kind == "f" and not c.endswith(" G")})
                       .background_gradient(subset=["Diff"], cmap="RdBu", vmin=-10, vmax=10),
                     hide_index=True, width="stretch", height=600)
    elif kind.startswith("Rising floor"):
        f_season = c[1].selectbox("Season", sorted(seasons, reverse=True), key="fseason")
        window = c[2].slider("Rolling window (games)", 3, 8, 4, key="fwindow",
                             help="Floor = mean − std of the player's points over their last N games")
        min_mean = c[3].number_input("Min current avg pts", 0.0, 40.0, 8.0, step=1.0, key="fmin")
        min_up = st.slider("Floor rose in at least this % of games", 0, 100, 50, step=5, key="fup")
        ft = an.floor_trend(sub[sub["season"] == f_season], window)
        if ft.empty:
            st.info(f"Nobody has {window + 2}+ games in {f_season} yet. Try a smaller window.")
        else:
            ft = mark(ft[(ft["Mean now"] >= min_mean) & (ft["Weeks up %"] >= min_up)])
            st.caption(f"{len(ft)} players. Floor = average minus standard deviation of points over the last {window} "
                       "games, so it rises when a player scores more and more predictably. Sorted by slope (how much "
                       "the floor climbs per game). Steadiness R² near 1 = a straight climb, near 0 = a noisy one. "
                       f"Needs {window + 2}+ games.")
            st.dataframe(ft.style.format({col: "{:.1f}" for col in ft.columns if ft[col].dtype.kind == "f"}
                                         | {"Steadiness R²": "{:.2f}", "Games": "{:.0f}"}),
                         hide_index=True, width="stretch", height=420,
                         column_config={"Player": st.column_config.TextColumn(pinned=True)})

            fidx = ft.index.tolist()
            plot_ids = st.multiselect("Plot floors for", fidx, default=fidx[:4], max_selections=4, key=f"fplot_{f_season}",
                                      format_func=lambda p: f"{ft.loc[p, 'Player']} ({ft.loc[p, 'Pos']}, {ft.loc[p, 'Team']})")
            if plot_ids:
                fig = go.Figure()
                for color, pid in zip(PLAYER_COLORS, plot_ids):
                    s = an.floor_series(sub[(sub["player_id"] == pid) & (sub["season"] == f_season)], window)
                    fig.add_scatter(x=s["week"], y=s["floor"], mode="lines+markers", name=ft.loc[pid, "Player"],
                                    line=dict(color=color, width=2), marker=dict(size=8),
                                    customdata=s[["mean", "std"]],
                                    hovertemplate=f"{ft.loc[pid, 'Player']} W%{{x}}: floor %{{y:.1f}}"
                                                  "<br>avg %{customdata[0]:.1f}, std %{customdata[1]:.1f}<extra></extra>")
                fig.update_layout(height=380, margin=dict(t=40, b=10),
                                  legend=dict(orientation="h", y=1.02, yanchor="bottom", title=None),
                                  xaxis_title=f"Week (floor over the {window} games ending that week)",
                                  yaxis_title="Floor (mean − std)")
                fig.update_xaxes(dtick=1)
                st.plotly_chart(fig, width="stretch")
    else:
        min_g = c[1].slider("Minimum games", 1, 17, 6)
        min_avg = c[2].number_input("Min avg pts", 0.0, 40.0, 8.0, step=1.0)
        vol = an.volatility(sub, min_g)
        vol = mark(vol[vol["Avg pts"] >= min_avg])
        st.caption("“Avg rank jump” = average move in weekly positional finish from one game to the next. "
                   "Low = steady week-to-week, high = boom/bust. Click column headers to sort.")
        st.dataframe(vol.sort_values("Avg rank jump").style.format({c: "{:.1f}" for c in vol.columns if vol[c].dtype.kind in "fi"}),
                     hide_index=True, width="stretch", height=600)

# ---------------------------------------------------------------- defense vs position
with tab_def:
    c = st.columns(2)
    season = c[0].selectbox("Season", sorted(seasons, reverse=True))
    position = c[1].selectbox("Position", data.FANTASY_POSITIONS + [data.KICKER], key="dpos")
    ranks = an.defense_ranks(full[full["season"] == season], "pts", as_of_week=False)
    r = ranks[ranks["position"] == position].sort_values("opp_rank")
    r["tier"] = r["opp_rank"].map(an._tier)
    fig = px.bar(r, x="defense", y="allowed_pg", color="tier", color_discrete_map=TIER_COLORS,
                 category_orders={"tier": an.TIER_ORDER, "defense": list(r["defense"])},
                 hover_data={"opp_rank": True, "games": True, "allowed_pg": ":.1f", "tier": False},
                 labels={"allowed_pg": f"{scoring} pts allowed / game to {position}s", "defense": "Defense"})
    fig.update_layout(height=420, margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.1, title=None), bargap=0.15)
    st.plotly_chart(fig, width="stretch")
    st.caption("Ranked by full-season points allowed to the position (1 = toughest matchup).")
