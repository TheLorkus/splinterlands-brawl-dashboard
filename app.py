import requests
import pandas as pd
import streamlit as st

API_BASE = "https://api.splinterlands.com"

# Set this to your guild id so you do not have to paste it every time
DEFAULT_GUILD_ID = "9780675dc7e05224af937c37b30c3812d4e2ca30"

# How many recent brawls we will pull detailed player data for
MAX_BRAWLS_FOR_PLAYERS = 40


# --------------------------
# Data fetch helpers
# --------------------------

@st.cache_data(ttl=300)
def fetch_guild_brawls(guild_id: str) -> pd.DataFrame:
    """
    Fetch brawl records for a guild from /guilds/brawl_records.
    Returns a DataFrame sorted by cycle descending.
    """
    url = f"{API_BASE}/guilds/brawl_records"
    params = {"guild_id": guild_id}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    results = data.get("results", [])
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # Make sure some core columns exist
    for col in ["cycle", "tournament_id", "wins", "losses", "draws", "pts", "brawl_rank"]:
        if col not in df.columns:
            df[col] = 0

    # Convert created_date to datetime for nicer sorting
    if "created_date" in df.columns:
        df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")

    # Sort by cycle (most recent first)
    if "cycle" in df.columns:
        df = df.sort_values("cycle", ascending=False)

    # Tidy some numeric columns that sometimes come back as strings
    for col in ["total_merits_payout", "member_merits_payout"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "total_sps_payout" in df.columns:
        df["total_sps_payout"] = pd.to_numeric(df["total_sps_payout"], errors="coerce")

    return df


@st.cache_data(ttl=300)
def fetch_brawl_details(tournament_id: str, guild_id: str) -> dict:
    """
    Fetch a single brawl's details from /tournaments/find_brawl.
    We rely on this having a 'players' array for recent brawls.
    """
    url = f"{API_BASE}/tournaments/find_brawl"
    params = {"id": tournament_id, "guild_id": guild_id}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def build_player_brawl_rows(guild_id: str, brawls_df: pd.DataFrame, max_brawls: int) -> pd.DataFrame:
    """
    For the last `max_brawls` cycles in brawls_df, call find_brawl
    and build a per player per brawl DataFrame.

    Columns: cycle, tournament_id, player, wins, losses, draws
    """
    if brawls_df.empty:
        return pd.DataFrame()

    # Limit to most recent `max_brawls` distinct cycles
    cycles = sorted(brawls_df["cycle"].unique(), reverse=True)[:max_brawls]
    recent_brawls = brawls_df[brawls_df["cycle"].isin(cycles)]

    rows = []

    for _, row in recent_brawls.iterrows():
        cycle = int(row["cycle"])
        tournament_id = row["tournament_id"]

        try:
            data = fetch_brawl_details(tournament_id, guild_id)
        except Exception as e:
            # If there is any problem with this brawl we just skip it
            print(f"Failed to fetch details for {tournament_id}: {e}")
            continue

        players = data.get("players", [])
        if not players:
            # Older brawls might not have player records
            continue

        for p in players:
            # The schema is not perfectly documented - we try common patterns
            player_name = p.get("player") or p.get("name")
            if not player_name:
                continue

            wins = p.get("wins", 0)
            losses = p.get("losses", 0)
            draws = p.get("draws", 0)

            # Some variants might nest in a 'record' field
            record = p.get("record")
            if record and isinstance(record, dict):
                wins = record.get("wins", wins)
                losses = record.get("losses", losses)
                draws = record.get("draws", draws)

            rows.append(
                {
                    "cycle": cycle,
                    "tournament_id": tournament_id,
                    "player": player_name,
                    "wins": int(wins or 0),
                    "losses": int(losses or 0),
                    "draws": int(draws or 0),
                }
            )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df


# --------------------------
# Stats computation
# --------------------------

def compute_player_stats(players_df: pd.DataFrame, window_brawls: int) -> pd.DataFrame:
    """
    Compute aggregate stats per player over the last `window_brawls`
    distinct cycles present in players_df.

    Returns columns:
    player, win_rate_over_window, recent_win_rate_5,
    wins, losses, draws, matches, brawls_played
    """
    if players_df.empty:
        return pd.DataFrame()

    # Determine which cycles count as the window
    cycles = sorted(players_df["cycle"].unique(), reverse=True)
    if not cycles:
        return pd.DataFrame()

    target_cycles = cycles[:window_brawls]
    window_df = players_df[players_df["cycle"].isin(target_cycles)].copy()

    if window_df.empty:
        return pd.DataFrame()

    # Aggregate over the full window
    agg = (
        window_df.groupby("player")
        .agg(
            wins=("wins", "sum"),
            losses=("losses", "sum"),
            draws=("draws", "sum"),
            brawls_played=("cycle", "nunique"),
        )
        .reset_index()
    )

    agg["matches"] = agg["wins"] + agg["losses"] + agg["draws"]
    agg["win_rate_over_window"] = agg["wins"] / agg["matches"]
    agg["win_rate_over_window"] = agg["win_rate_over_window"].fillna(0.0)

    # Recent trend over last 5 brawls (or fewer if less available)
    recent_cycles = target_cycles[:5]
    recent_df = window_df[window_df["cycle"].isin(recent_cycles)]

    if not recent_df.empty:
        recent_agg = (
            recent_df.groupby("player")
            .agg(
                recent_wins=("wins", "sum"),
                recent_losses=("losses", "sum"),
                recent_draws=("draws", "sum"),
            )
            .reset_index()
        )
        recent_agg["recent_matches"] = (
            recent_agg["recent_wins"]
            + recent_agg["recent_losses"]
            + recent_agg["recent_draws"]
        )
        recent_agg["recent_win_rate_5"] = (
            recent_agg["recent_wins"] / recent_agg["recent_matches"]
        )
        recent_agg["recent_win_rate_5"] = recent_agg["recent_win_rate_5"].fillna(0.0)

        agg = agg.merge(recent_agg[["player", "recent_win_rate_5"]], on="player", how="left")
    else:
        agg["recent_win_rate_5"] = 0.0

    # Order columns for readability
    agg = agg[
        [
            "player",
            "win_rate_over_window",
            "recent_win_rate_5",
            "wins",
            "losses",
            "draws",
            "matches",
            "brawls_played",
        ]
    ]

    # Sort by overall win rate, then matches played
    agg = agg.sort_values(
        ["win_rate_over_window", "matches"], ascending=[False, False]
    )

    return agg


# --------------------------
# Streamlit app
# --------------------------

st.set_page_config(
    page_title="Splinterlands Guild Brawl Dashboard",
    layout="wide",
)

st.title("Splinterlands Guild Brawl Dashboard")

st.markdown(
    "View guild brawl history, drill into a single brawl, and see player performance trends."
)

guild_id = st.text_input("Guild ID", value=DEFAULT_GUILD_ID)

window_brawls = st.slider(
    "Number of recent brawls to analyze for player stats and trends",
    min_value=5,
    max_value=40,
    value=20,
    step=5,
)

if st.button("Load data") or guild_id:
    if not guild_id:
        st.error("Please enter a guild id.")
        st.stop()

    with st.spinner("Fetching brawl history..."):
        brawls_df = fetch_guild_brawls(guild_id)

    if brawls_df.empty:
        st.warning("No brawl records found for that guild id.")
        st.stop()

    with st.spinner("Fetching player data for recent brawls..."):
        players_df = build_player_brawl_rows(
            guild_id=guild_id,
            brawls_df=brawls_df,
            max_brawls=MAX_BRAWLS_FOR_PLAYERS,
        )

    # Tabs for layout
    tab1, tab2, tab3 = st.tabs(
        ["Brawl history", "Player stats", "Guild trends"]
    )

    # ---------------------
    # Tab 1: brawl history + drilldown
    # ---------------------
    with tab1:
        st.subheader("Brawl history summary")

        # Pick subset of columns for the table
        history_cols = [
            col
            for col in [
                "cycle",
                "created_date",
                "tournament_id",
                "brawl_rank",
                "wins",
                "losses",
                "draws",
                "pts",
                "total_merits_payout",
                "total_sps_payout",
                "auto_wins",
            ]
            if col in brawls_df.columns
        ]
        history_df = brawls_df[history_cols].copy()

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True,
            height=400,
        )

        st.markdown("### Drill down into a single brawl")

        cycles = sorted(history_df["cycle"].unique(), reverse=True)
        selected_cycle = st.selectbox(
            "Select a brawl cycle to see guild member results",
            options=cycles,
            index=0,
        )

        if players_df.empty:
            st.info("No per player data available for recent brawls.")
        else:
            brawl_detail_df = players_df[players_df["cycle"] == selected_cycle].copy()

            if brawl_detail_df.empty:
                st.info("No player data found for that specific brawl.")
            else:
                # Order by best performance
                brawl_detail_df["matches"] = (
                    brawl_detail_df["wins"]
                    + brawl_detail_df["losses"]
                    + brawl_detail_df["draws"]
                )
                brawl_detail_df["win_rate"] = (
                    brawl_detail_df["wins"] / brawl_detail_df["matches"]
                ).fillna(0.0)

                brawl_detail_df = brawl_detail_df.sort_values(
                    ["win_rate", "wins", "losses"],
                    ascending=[False, False, True],
                )

                st.dataframe(
                    brawl_detail_df[
                        ["player", "wins", "losses", "draws", "matches", "win_rate"]
                    ],
                    width="stretch",
                    hide_index=True,
                    height=500,
                )

    # ---------------------
    # Tab 2: player stats over window
    # ---------------------
    with tab2:
        st.subheader(f"Player stats over last {window_brawls} brawls")

        if players_df.empty:
            st.warning("No per player data available to compute stats.")
        else:
            stats_df = compute_player_stats(players_df, window_brawls)

            if stats_df.empty:
                st.warning("Not enough data to compute player stats.")
            else:
                # Format win rates as percentages for display
                display_df = stats_df.copy()
                display_df["win_rate_over_window"] = (
                    display_df["win_rate_over_window"] * 100
                ).round(1)
                display_df["recent_win_rate_5"] = (
                    display_df["recent_win_rate_5"] * 100
                ).round(1)

                display_df = display_df.rename(
                    columns={
                        "win_rate_over_window": f"win_rate_last_{window_brawls}_brawls_pct",
                        "recent_win_rate_5": "win_rate_last_5_brawls_pct",
                    }
                )

                st.dataframe(
                    display_df,
                    width="stretch",
                    hide_index=True,
                    height=900,  # tall enough to show a lot of rows
                )

    # ---------------------
    # Tab 3: guild level trends
    # ---------------------
    with tab3:
        st.subheader(f"Guild trends over last {window_brawls} brawls")

        trend_df = brawls_df.copy()
        trend_df = trend_df.sort_values("cycle")

        # Limit to same analysis window
        cycles_all = sorted(trend_df["cycle"].unique())
        target_cycles = cycles_all[-window_brawls:]
        trend_df = trend_df[trend_df["cycle"].isin(target_cycles)]

        if trend_df.empty:
            st.warning("Not enough data to draw trend plots.")
        else:
            trend_df["matches"] = (
                trend_df["wins"] + trend_df["losses"] + trend_df["draws"]
            )
            trend_df["win_rate"] = trend_df["wins"] / trend_df["matches"]
            trend_df["win_rate"] = trend_df["win_rate"].fillna(0.0)

            st.markdown("#### Wins vs losses by brawl cycle")
            st.line_chart(
                trend_df.set_index("cycle")[["wins", "losses"]]
            )

            st.markdown("#### Win rate by brawl cycle")
            st.line_chart(
                trend_df.set_index("cycle")[["win_rate"]]
            )

