import numpy as np
import pandas as pd
from utils.helpers import normalize_name, safe_num


def compute_fantasy_scores(
    batting_2025, bowling_2025, dismissals_data, batting_order_df, bowling_order_df
):
    """
    Calculates 2025 fantasy scores using batting and bowling records.
    Assigns playing roles: Batter, Bowler, Allrounder, and Wicketkeeper.
    """
    print("Step 3: Calculating 2025 fantasy scores...")

    bat_df = batting_2025.copy()
    bowl_df = bowling_2025.copy()
    dism_df = dismissals_data.copy()

    bat_df["Batter"] = bat_df["Batter"].apply(normalize_name)
    bat_df["team"] = bat_df["team"].astype(str).str.strip()

    bowl_df["Bowler"] = bowl_df["Bowler"].apply(normalize_name)
    bowl_df["team"] = bowl_df["team"].astype(str).str.strip()

    dism_df["Player"] = dism_df["Player"].apply(normalize_name)

    batting_clean = (
        bat_df.groupby(["Batter", "team"])["Score"]
        .mean()
        .reset_index()
        .rename(columns={"Score": "batting_score"})
    )

    bowling_clean = (
        bowl_df.groupby(["Bowler", "team"])["Score"]
        .mean()
        .reset_index()
        .rename(columns={"Score": "bowling_score", "Bowler": "Batter"})
    )

    fantasy_scores = pd.merge(
        batting_clean,
        bowling_clean,
        on=["Batter", "team"],
        how="outer",
    )

    fantasy_scores["batting_score"] = fantasy_scores["batting_score"].fillna(0.0)
    fantasy_scores["bowling_score"] = fantasy_scores["bowling_score"].fillna(0.0)
    fantasy_scores["fantasy_score"] = (
        fantasy_scores["batting_score"] + fantasy_scores["bowling_score"]
    )

    conditions = [
        (fantasy_scores["batting_score"] > 0) & (fantasy_scores["bowling_score"] > 0),
        (fantasy_scores["batting_score"] > 0),
        (fantasy_scores["bowling_score"] > 0),
    ]
    choices = ["Allrounder", "Batter", "Bowler"]
    fantasy_scores["Role"] = np.select(conditions, choices, default="Other")
    fantasy_scores = fantasy_scores.rename(columns={"Batter": "Player"})

    # Identify wicketkeepers based on stumping data
    dism_df["St"] = safe_num(dism_df["St"]).fillna(0)
    wicketkeepers = set(dism_df[dism_df["St"] > 0]["Player"].dropna().unique())
    fantasy_scores["is_wicketkeeper"] = fantasy_scores["Player"].isin(wicketkeepers)

    fantasy_scores["Role"] = np.where(
        fantasy_scores["is_wicketkeeper"] & (fantasy_scores["Role"] == "Batter"),
        "Wicketkeeper",
        fantasy_scores["Role"],
    )

    # Deduplicate order tables before merging so left-joins never duplicate players
    bat_ord = (
        batting_order_df[["Player", "Order"]]
        .dropna(subset=["Player"])
        .drop_duplicates(subset=["Player"], keep="first")
        .rename(columns={"Order": "batting_order"})
    )
    bowl_ord = (
        bowling_order_df[["Player", "Primary Overs"]]
        .dropna(subset=["Player"])
        .drop_duplicates(subset=["Player"], keep="first")
        .rename(columns={"Primary Overs": "bowling_order"})
    )

    fantasy_scores = fantasy_scores.merge(bat_ord, on="Player", how="left")
    fantasy_scores = fantasy_scores.merge(bowl_ord, on="Player", how="left")

    return fantasy_scores


def calculate_consistency(batting_2025, bowling_2025):
    """
    Calculates a bounded consistency index from 2025 match-by-match scores.
    Uses actual innings/appearances count (not nunique of Score) and a smooth
    denominator to avoid division-by-zero spikes.
    """
    print("\nStep 4: Calculating player consistency...")

    bat_con = (
        batting_2025[["Batter", "Score"]]
        .dropna(subset=["Score"])
        .rename(columns={"Batter": "Player"})
    )
    bowl_con = (
        bowling_2025[["Bowler", "Score"]]
        .dropna(subset=["Score"])
        .rename(columns={"Bowler": "Player"})
    )

    bat_stats = (
        bat_con.groupby("Player")["Score"]
        .agg(bat_matches="count", bat_mean="mean", bat_std="std")
        .reset_index()
    )
    bowl_stats = (
        bowl_con.groupby("Player")["Score"]
        .agg(bowl_matches="count", bowl_mean="mean", bowl_std="std")
        .reset_index()
    )

    consistency_summary = pd.merge(bat_stats, bowl_stats, on="Player", how="outer")
    consistency_summary["bat_matches"] = consistency_summary["bat_matches"].fillna(0)
    consistency_summary["bowl_matches"] = consistency_summary["bowl_matches"].fillna(0)
    consistency_summary["matches_played"] = np.maximum(
        consistency_summary["bat_matches"], consistency_summary["bowl_matches"]
    ).astype(int)

    # Weighted mean & pooled std across batting and bowling appearances
    total_apps = consistency_summary["bat_matches"] + consistency_summary["bowl_matches"]
    consistency_summary["avg_score"] = np.where(
        total_apps > 0,
        (
            consistency_summary["bat_mean"].fillna(0) * consistency_summary["bat_matches"]
            + consistency_summary["bowl_mean"].fillna(0) * consistency_summary["bowl_matches"]
        )
        / total_apps,
        0.0,
    )
    consistency_summary["sd_score"] = np.where(
        total_apps > 0,
        (
            consistency_summary["bat_std"].fillna(0) * consistency_summary["bat_matches"]
            + consistency_summary["bowl_std"].fillna(0) * consistency_summary["bowl_matches"]
        )
        / total_apps,
        0.0,
    )

    # Smooth denominator (+20) prevents near-zero std explosions; require >= 5 appearances
    consistency_summary["consistency_index"] = np.where(
        consistency_summary["matches_played"] >= 5,
        consistency_summary["avg_score"] / (consistency_summary["sd_score"] + 20.0),
        0.0,
    )

    return consistency_summary.sort_values(
        by=["matches_played", "consistency_index"], ascending=[False, False]
    ).reset_index(drop=True)


def calculate_historical_scores(
    batting_data, bowling_data, fielding_data, dismissals_data, partnership_runs_data
):
    """
    Computes historical (pre-2025: 2020-2024) performance scores using true
    per-innings / per-over rates rather than averages of season totals.
    """
    print("\nStep 5: Processing historical data (2020-2024) to create a historical score...")

    bat_h = batting_data.copy()
    bowl_h = bowling_data.copy()
    field_h = fielding_data.copy()
    dism_h = dismissals_data.copy()
    part_h = partnership_runs_data.copy()

    for df in [bat_h, bowl_h, field_h, dism_h]:
        df["Player"] = df["Player"].apply(normalize_name)
        if "Year" in df.columns:
            df["Year"] = safe_num(df["Year"])

    # Exclude 2025 from historical baseline so 2025 isn't double-counted
    if "Year" in bat_h.columns:
        bat_h = bat_h[bat_h["Year"] <= 2024]
    if "Year" in bowl_h.columns:
        bowl_h = bowl_h[bowl_h["Year"] <= 2024]
    if "Year" in field_h.columns:
        field_h = field_h[field_h["Year"] <= 2024]
    if "Year" in dism_h.columns:
        dism_h = dism_h[dism_h["Year"] <= 2024]

    for col in ["Runs", "Inns", "BF", "4s", "6s", "50", "100"]:
        if col in bat_h.columns:
            bat_h[col] = safe_num(bat_h[col]).fillna(0)
    for col in ["Wkts", "Overs", "Runs", "Mat"]:
        if col in bowl_h.columns:
            bowl_h[col] = safe_num(bowl_h[col]).fillna(0)
    for col in ["Ct", "Ct/Inn"]:
        if col in field_h.columns:
            field_h[col] = safe_num(field_h[col]).fillna(0)

    # 1. Batting Grouping (true per-innings average & strike rate)
    batting_features = (
        bat_h.groupby("Player")
        .agg(
            total_runs=("Runs", "sum"),
            total_inns=("Inns", "sum"),
            total_bf=("BF", "sum"),
            fours=("4s", "sum"),
            sixes=("6s", "sum"),
            fifties=("50", "sum"),
            hundreds=("100", "sum"),
        )
        .reset_index()
    )
    batting_features["avg_runs"] = np.where(
        batting_features["total_inns"] > 0,
        batting_features["total_runs"] / batting_features["total_inns"],
        0.0,
    )
    batting_features["strike_rate"] = np.where(
        batting_features["total_bf"] > 0,
        (batting_features["total_runs"] / batting_features["total_bf"]) * 100.0,
        0.0,
    )

    # 2. Bowling Grouping (true economy & wickets per match)
    bowling_features = (
        bowl_h.groupby("Player")
        .agg(
            total_wickets=("Wkts", "sum"),
            total_overs=("Overs", "sum"),
            total_runs_conc=("Runs", "sum"),
            matches=("Mat", "sum"),
        )
        .reset_index()
    )
    bowling_features["avg_economy"] = np.where(
        bowling_features["total_overs"] > 0,
        bowling_features["total_runs_conc"] / bowling_features["total_overs"],
        10.0,
    )

    # 3. Fielding Grouping
    fielding_features = (
        field_h.groupby("Player")
        .agg(total_catches=("Ct", "sum"), avg_ct_inn=("Ct/Inn", "mean"))
        .reset_index()
    )

    # 4. Dismissal Grouping
    dism_h["dismissed"] = safe_num(dism_h["Dismissed"]).fillna(0)
    dism_h["St"] = safe_num(dism_h["St"]).fillna(0)
    dism_h["catches_dismissals"] = safe_num(dism_h["Ct"]).fillna(0)

    dismissals_features = (
        dism_h.groupby("Player")
        .agg(
            total_dismissals=("dismissed", "sum"),
            stumps=("St", "sum"),
            catches=("catches_dismissals", "sum"),
        )
        .reset_index()
    )

    # 5. Partnership Grouping
    part_h["Runs"] = safe_num(part_h["Runs"]).fillna(0)
    good_partnerships_raw = part_h[part_h["Runs"] >= 50]
    good_partnerships_melted = good_partnerships_raw.melt(
        id_vars=["Runs"], value_vars=["Player1", "Player2"], value_name="Player"
    )
    good_partnerships_melted["Player"] = good_partnerships_melted["Player"].apply(normalize_name)
    good_partnerships = (
        good_partnerships_melted.groupby("Player").size().reset_index(name="good_partnerships")
    )

    # Merge all grouped features
    historical_features = pd.merge(batting_features, bowling_features, on="Player", how="outer")
    historical_features = pd.merge(historical_features, fielding_features, on="Player", how="outer")
    historical_features = pd.merge(historical_features, dismissals_features, on="Player", how="outer")
    historical_features = pd.merge(historical_features, good_partnerships, on="Player", how="outer")
    historical_features = historical_features.fillna(0)

    # Balanced historical composite score
    historical_features["batting_score_hist"] = (
        0.5 * historical_features["avg_runs"]
        + 0.15 * historical_features["strike_rate"]
        + 0.8 * historical_features["fifties"]
        + 1.5 * historical_features["hundreds"]
    )
    econ_bonus = np.where(
        historical_features["total_overs"] > 0,
        np.clip(11.0 - historical_features["avg_economy"], 0.0, 5.0),
        0.0,
    )
    historical_features["bowling_score_hist"] = (
        0.4 * historical_features["total_wickets"]
        + 1.5 * econ_bonus
        + 0.1 * historical_features["matches"]
    )
    historical_features["fielding_score_hist"] = (
        0.2 * historical_features["total_catches"] + 2.0 * historical_features["avg_ct_inn"]
    )
    historical_features["dismissal_score_hist"] = (
        0.1 * historical_features["total_dismissals"] + 0.3 * historical_features["stumps"]
    )
    historical_features["partnership_score_hist"] = 0.5 * historical_features["good_partnerships"]

    score_cols = [
        "batting_score_hist",
        "bowling_score_hist",
        "fielding_score_hist",
        "dismissal_score_hist",
        "partnership_score_hist",
    ]
    historical_features["historical_score"] = historical_features[score_cols].sum(axis=1)

    return historical_features
