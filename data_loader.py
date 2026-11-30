import os
import numpy as np
import pandas as pd
from preprocessing import standardise_batting, standardise_bowling
from utils.helpers import normalize_name, normalize_team, safe_num

TEAMS = ["RCB", "KKR", "RR", "SRH", "MI", "CSK", "DC", "LSG", "GT", "PBKS"]


def load_csv(filename):
    """
    Helper function to load a CSV file safely.
    Checks the current directory first, then Data/.
    """
    if os.path.exists(filename):
        return pd.read_csv(filename, encoding="utf-8-sig")
    elif os.path.exists(f"Data/{filename}"):
        return pd.read_csv(f"Data/{filename}", encoding="utf-8-sig")
    else:
        raise FileNotFoundError(f"Could not find {filename}. Please check your files.")


def _find_team_csv(team, kind):
    """Resolves case variations like RCB_batting.csv vs KKR_Batting.csv."""
    for suffix in (kind.capitalize(), kind.lower()):
        fname = f"{team}_{suffix}.csv"
        if os.path.exists(fname) or os.path.exists(f"Data/{fname}"):
            return load_csv(fname)
    raise FileNotFoundError(f"Could not find {team}_{kind}.csv in root or Data/.")


def load_all_data():
    """
    Loads all required CSV files, normalizes player/team names and categoricals,
    and returns a dictionary containing all cleaned datasets.
    """
    print("Step 1: Loading Data...")

    try:
        batting_data = load_csv("batting_data.csv")
        bowling_data = load_csv("bowling_data.csv")
        fielding_data = load_csv("fielding_data.csv")
        dismissals_data = load_csv("dismissals.csv")
        partnership_runs_data = load_csv("partnership_by_runs.csv")
        match_data = load_csv("match_data.csv")
        batting_order_df = load_csv("batting_order.csv")
        bowling_order_df = load_csv("bowling_order.csv")

        # Normalize player names across all historical & order datasets
        for df in [batting_data, bowling_data, fielding_data, dismissals_data]:
            if "Player" in df.columns:
                df["Player"] = df["Player"].apply(normalize_name)
            if "Team" in df.columns:
                df["Team"] = df["Team"].apply(normalize_team)

        for col in ["Player1", "Player2"]:
            if col in partnership_runs_data.columns:
                partnership_runs_data[col] = partnership_runs_data[col].apply(normalize_name)
        if "Team" in partnership_runs_data.columns:
            partnership_runs_data["Team"] = partnership_runs_data["Team"].apply(normalize_team)

        batting_order_df["Player"] = batting_order_df["Player"].apply(normalize_name)
        batting_order_df["Team"] = batting_order_df["Team"].apply(normalize_team)
        batting_order_df["Order"] = safe_num(batting_order_df["Order"])
        batting_order_df.loc[batting_order_df["Order"] <= 0, "Order"] = np.nan

        bowling_order_df["Player"] = bowling_order_df["Player"].apply(normalize_name)
        bowling_order_df["Team"] = bowling_order_df["Team"].apply(normalize_team)
        if "Primary Overs" in bowling_order_df.columns:
            bowling_order_df["Primary Overs"] = (
                bowling_order_df["Primary Overs"].astype(str).str.strip().replace({"nan": np.nan})
            )

        # Load and standardise team-specific 2025 batting & bowling performance
        all_batting_dfs = [standardise_batting(_find_team_csv(t, "batting"), t) for t in TEAMS]
        all_bowling_dfs = [standardise_bowling(_find_team_csv(t, "bowling"), t) for t in TEAMS]

    except FileNotFoundError as e:
        print(e)
        return None

    print("Step 2: Merging player data...")
    batting_2025 = pd.concat(all_batting_dfs, ignore_index=True)
    bowling_2025 = pd.concat(all_bowling_dfs, ignore_index=True)

    return {
        "batting_data": batting_data,
        "bowling_data": bowling_data,
        "fielding_data": fielding_data,
        "dismissals_data": dismissals_data,
        "partnership_runs_data": partnership_runs_data,
        "match_data": match_data,
        "batting_order_df": batting_order_df,
        "bowling_order_df": bowling_order_df,
        "batting_2025": batting_2025,
        "bowling_2025": bowling_2025,
    }
