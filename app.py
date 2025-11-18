import json
import requests
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
import streamlit as st

# Must be called before any other st.* call
st.set_page_config(
    page_title="Splinterlands Guild Brawl Dashboard",
    layout="wide"
)

BASE_URL = "https://api.splinterlands.com"
CACHE_FILE = Path("brawl_cache.json")


def load_cache() -> Dict[str, Any]:
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {"tournaments": {}}
    return {"tournaments": {}}


def save_cache(cache: Dict[str, Any]) -> None:
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f)
    except Exception as e:
        print(f"Failed to save cache: {e}")


def get_guild_brawl_records(guild_id: str) -> List[Dict[str, Any]]:
    url = f"{BASE_URL}/guilds/brawl_records"
    resp = requests.get(url, params={"guild_id": guild_id}, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results", data if isinstance(data, list) else [])
    # Sort newest first
    results = sorted(results, key=lambda r: r.get("cycle", 0), reverse=True)
    return results


def fetch_brawl_detail(tournament_id: str, guild_id: str, cache: Dict[str, Any]) -> Dict[str, Any]:
    tournaments = cache.setdefault("tournaments", {})
    if tournament_id in tournaments:
        return tournaments[tournament_id]

    url = f"{BASE_URL}/tournaments/find_brawl"
    resp = requests.get(url, params={"id": tournament_id, "guild_id": guild_id}, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    tournaments[tournament_id] = data
    save_cache(cache)
    return data


def extract_player_rows(
    brawl_record: Dict[str, Any],
    brawl_detail: Dict[str, Any],
    guild_id: str
) -> List[Dict[str, Any]]:
    """
    Turn a single brawl's player entries into rows for a DataFrame.

    This is written defensively since field names may vary slightly.
    """
    rows = []

    cycle = brawl_record.get("cycle")
    tournament_id = brawl_record.get("tournament_id") or brawl_record.get("id")
    created_date = brawl_record.get("created_date")

    players = brawl_detail.get("players") or []

    for p in players:
        # Try several common key names for the player name
        player_name = p.get("player") or p.get("name") or p.get("username")
        if not player_name:
            continue

        # Try to confirm the guild, if present
        p_guild_id = p.get("guild_id") or p.get("guild")
        if p_guild_id is not None and str(p_guild_id) != str(guild_id):
            continue

        wins = p.get("wins", 0)
        losses = p.get("losses", 0)
        draws = p.get("draws", 0)

        # Some responses include a points field per player
        pts = p.get("pts", wins * 3 + draws)  # rough fallback

        rows.append(
            {
                "player": player_name,
                "cycle": cycle,
                "tournament_id": tournament_id,
                "created_date": created_date,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "pts": pts,
            }
        )

    return rows


def compute_player_stats(df: pd.DataFrame, num_brawls: int) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    # cycles to use (window, e.g. last 20)
    cycles_sorted = sorted(df["cycle"].unique(), reverse=True)
    use_cycles = cycles_sorted[:num_brawls]
    df_recent = df[df["cycle"].isin(use_cycles)].copy()

    # core aggregates over the full window
    grouped = df_recent.groupby("player").agg(
        brawls_played=("cycle", "nunique"),
        total_wins=("wins", "sum"),
        total_losses=("losses", "sum"),
        total_draws=("draws", "sum"),
        last_cycle=("cycle", "max"),
    )

    grouped["total_battles"] = (
        grouped["total_wins"] + grouped["total_losses"] + grouped["total_draws"]
    )

    # overall win rate (fraction, not percent yet)
    grouped["wr_overall"] = grouped["total_wins"] / grouped["total_battles"]
    grouped["draw_rate"] = grouped["total_draws"] / grouped["total_battles"]

    # recent 5 brawls inside the same window
    recent_cycles = use_cycles[: min(5, len(use_cycles))]
    df_recent5 = df_recent[df_recent["cycle"].isin(recent_cycles)]

    grp5 = df_recent5.groupby("player").agg(
        wins=("wins", "sum"),
        losses=("losses", "sum"),
        draws=("draws", "sum"),
    )
    grp5["battles"] = grp5["wins"] + grp5["losses"] + grp5["draws"]
    grp5["wr_recent5"] = grp5["wins"] / grp5["battles"]

    # join recent 5 into main table
    grouped = grouped.join(grp5["wr_recent5"], on="player")

    # if a player did not play in the last 5 brawls, wr_recent5 will be NaN
    # we can treat that as equal to overall for now (trend = 0)
    grouped["wr_recent5"] = grouped["wr_recent5"].fillna(grouped["wr_overall"])

    # trend in percentage points: last 5 vs overall window
    grouped["trend_last5_vs_overall"] = (grouped["wr_recent5"] - grouped["wr_overall"]) * 100.0

    # convert to human friendly percentages
    grouped["win_rate"] = (grouped["wr_overall"] * 100.0).round(1)
    grouped["recent_win_rate_5"] = (grouped["wr_recent5"] * 100.0).round(1)
    grouped["trend_last5_vs_overall"] = grouped["trend_last5_vs_overall"].round(1)
    grouped["draw_rate"] = (grouped["draw_rate"] * 100.0).round(1)

    # drop internal columns
    grouped = grouped.drop(columns=["wr_overall", "wr_recent5"])

    # sort: best win rate first, then volume
    grouped = grouped.sort_values(by=["win_rate", "total_battles"], ascending=[False, False])

    # move important columns to the front
    grouped.reset_index(inplace=True)  # bring player out of index
    cols_order = [
        "player",
        "win_rate",
        "recent_win_rate_5",
        "trend_last5_vs_overall",
        "brawls_played",
        "total_battles",
        "total_wins",
        "total_losses",
        "total_draws",
        "last_cycle",
        "draw_rate",
    ]
    # keep any extras at the end just in case
    cols_order = [c for c in cols_order if c in grouped.columns] + [
        c for c in grouped.columns if c not in cols_order
    ]
    grouped = grouped[cols_order]

    return grouped


def main():
    st.title("Splinterlands Guild Brawl Dashboard")

    st.sidebar.header("Settings")
    default_guild_id = "9780675dc7e05224af937c37b30c3812d4e2ca30"
    guild_id = st.sidebar.text_input("Guild ID", value=default_guild_id)

    max_brawls_to_fetch = st.sidebar.slider(
        "Max brawls to fetch from API",
        min_value=5,
        max_value=150,
        value=40,
        step=5,
    )

    window_brawls = st.sidebar.selectbox(
        "Brawls window for stats",
        options=[5, 10, 20, 40],
        index=2,
        help="How many recent brawls to use for the summary table",
    )

    if st.sidebar.button("Refresh data"):
        st.cache_data.clear()

    if not guild_id:
        st.info("Enter a guild id to begin.")
        return

    st.write(f"Guild ID: `{guild_id}`")

    with st.spinner("Fetching guild brawl records..."):
        try:
            records = get_guild_brawl_records(guild_id)
        except Exception as e:
            st.error(f"Failed to fetch brawl records: {e}")
            return

    if not records:
        st.warning("No brawl records found for this guild.")
        return

    records = records[:max_brawls_to_fetch]
    st.write(f"Found {len(records)} brawls (showing newest first).")

    records_df = pd.DataFrame(records)

    st.subheader("Brawl history summary")
    st.dataframe(
        records_df[["cycle", "tournament_id", "name", "brawl_rank", "wins", "losses", "draws", "pts"]]
        .sort_values("cycle", ascending=False),
        width="stretch",
        hide_index=True,
    )

    cache = load_cache()

    all_player_rows: List[Dict[str, Any]] = []
    newest_players_sample = None

    with st.spinner("Fetching per player data for each brawl (using cache when possible)..."):
        for idx, rec in enumerate(records, start=1):
            tid = rec.get("tournament_id") or rec.get("id")
            if not tid:
                continue
            try:
                detail = fetch_brawl_detail(tid, guild_id, cache)
                rows = extract_player_rows(rec, detail, guild_id)
                all_player_rows.extend(rows)

                # capture sample players from the newest brawl for debugging
                if idx == 1:
                    newest_players_sample = (tid, detail.get("players", [])[:10])
            except Exception as e:
                st.write(f"Failed to fetch detail for {tid}: {e}")

    if not all_player_rows:
        st.warning("No player level data found. Use the raw players debug view below to inspect structure.")
        if newest_players_sample is not None:
            tid, sample = newest_players_sample
            st.subheader(f"Raw players sample from newest brawl {tid}")
            st.json(sample)
        return

    players_df = pd.DataFrame(all_player_rows)
    players_df["cycle"] = players_df["cycle"].astype(int)

    st.subheader("Per player per brawl data")
    st.dataframe(
        players_df.sort_values(["cycle", "player"], ascending=[False, True]),
        width="stretch",
        hide_index=True,
    )

    st.subheader(f"Player stats over last {window_brawls} brawls")
    stats_df = compute_player_stats(players_df, window_brawls)

    if stats_df.empty:
        st.warning("Not enough data to compute stats.")
        return

    st.dataframe(
        stats_df,
        width="stretch",
        hide_index=True,
        height=1000,   # tweak this up/down to taste
    )

    if newest_players_sample is not None and st.checkbox("Show raw players payload for newest brawl"):
        tid, sample = newest_players_sample
        st.subheader(f"Raw players sample from newest brawl {tid}")
        st.json(sample)


if __name__ == "__main__":
    main()

