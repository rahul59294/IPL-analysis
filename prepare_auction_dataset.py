import numpy as np
import pandas as pd
from utils.helpers import (
    build_name_lookup,
    match_player_to_reference,
    normalize_name,
    safe_num,
)


def _compute_period_features(bat_df, bowl_df):
    """Computes per-player Batting, Bowling, and Impact features from season aggregates."""
    if bat_df.empty:
        b_grouped = pd.DataFrame(
            columns=["Player", "Batting_Score", "total_50s", "total_100s", "seasons_bat"]
        )
    else:
        b_grouped = (
            bat_df.groupby("Player")
            .agg(
                total_runs=("Runs", "sum"),
                total_inns=("Inns", "sum"),
                total_bf=("BF", "sum"),
                total_4s=("4s", "sum"),
                total_6s=("6s", "sum"),
                total_50s=("50", "sum"),
                total_100s=("100", "sum"),
                seasons_bat=("Year", "nunique"),
            )
            .reset_index()
        )
        b_grouped["avg_runs"] = np.where(
            b_grouped["total_inns"] > 0,
            b_grouped["total_runs"] / b_grouped["total_inns"],
            0.0,
        )
        b_grouped["true_sr"] = np.where(
            b_grouped["total_bf"] > 0,
            (b_grouped["total_runs"] / b_grouped["total_bf"]) * 100.0,
            0.0,
        )
        b_grouped["boundary_rate"] = np.where(
            b_grouped["total_bf"] > 0,
            (b_grouped["total_4s"] + b_grouped["total_6s"]) / b_grouped["total_bf"],
            0.0,
        )
        b_grouped["Batting_Score"] = (
            0.5 * b_grouped["avg_runs"]
            + 0.3 * (b_grouped["true_sr"] / 10.0)
            + 0.2 * (b_grouped["boundary_rate"] * 100.0)
        )

    if bowl_df.empty:
        bw_grouped = pd.DataFrame(
            columns=["Player", "Bowling_Score", "total_4w", "total_5w", "seasons_bowl"]
        )
    else:
        bw_grouped = (
            bowl_df.groupby("Player")
            .agg(
                total_wickets=("Wkts", "sum"),
                total_overs=("Overs", "sum"),
                total_runs_conceded=("Runs", "sum"),
                total_4w=("4", "sum"),
                total_5w=("5", "sum"),
                seasons_bowl=("Year", "nunique"),
            )
            .reset_index()
        )
        bw_grouped["true_econ"] = np.where(
            bw_grouped["total_overs"] > 0,
            bw_grouped["total_runs_conceded"] / bw_grouped["total_overs"],
            12.0,
        )
        bw_grouped["wickets_per_over"] = np.where(
            bw_grouped["total_overs"] > 0,
            bw_grouped["total_wickets"] / bw_grouped["total_overs"],
            0.0,
        )
        # Reward wicket-taking volume + economy efficiency (capped to avoid tiny-sample spikes)
        econ_bonus = np.clip(12.0 - bw_grouped["true_econ"], 0.0, 6.0)
        bw_grouped["Bowling_Score"] = (
            0.5 * bw_grouped["total_wickets"]
            + 2.0 * econ_bonus
            + 10.0 * bw_grouped["wickets_per_over"]
        )

    features = pd.merge(b_grouped, bw_grouped, on="Player", how="outer").fillna(0)
    features["Impact_Score"] = (
        (features["total_50s"] + features["total_100s"]) * 1.5
        + (features["total_4w"] + features["total_5w"]) * 2.0
    )
    return features


def _compute_consistency(bat_df, bowl_df):
    """
    Computes bounded cross-season consistency from yearly performance.
    Avoids division-by-zero explosions for single-season players.
    """
    bat_sub = (
        bat_df.groupby(["Player", "Year"])["Runs"].sum().reset_index()
        if not bat_df.empty
        else pd.DataFrame(columns=["Player", "Year", "Runs"])
    )
    bowl_sub = (
        bowl_df.groupby(["Player", "Year"])["Wkts"].sum().reset_index()
        if not bowl_df.empty
        else pd.DataFrame(columns=["Player", "Year", "Wkts"])
    )

    yearly = pd.merge(bat_sub, bowl_sub, on=["Player", "Year"], how="outer").fillna(0)
    yearly["yearly_score"] = yearly["Runs"] + yearly["Wkts"] * 25.0

    cons = (
        yearly.groupby("Player")
        .agg(
            mean_score=("yearly_score", "mean"),
            std_dev=("yearly_score", "std"),
            seasons=("Year", "nunique"),
        )
        .reset_index()
    )
    cons["std_dev"] = cons["std_dev"].fillna(cons["mean_score"] * 0.5)
    # Smooth denominator (+50) prevents single-season players from exploding
    # and rewards sustained multi-season output
    season_weight = np.minimum(cons["seasons"] / 3.0, 1.0)
    cons["Consistency_Score"] = (
        season_weight * cons["mean_score"] / (cons["std_dev"] + 50.0)
    )
    return cons[["Player", "Consistency_Score"]]


def prepare_auction_data():
    print("Loading data...")
    batting = pd.read_csv("Data/batting_data.csv", encoding="utf-8-sig")
    bowling = pd.read_csv("Data/bowling_data.csv", encoding="utf-8-sig")
    auction = pd.read_csv("Data/ipl_2025_auction_players.csv", encoding="utf-8-sig")

    print("Step 1: Cleaning player names...")
    batting["Player"] = batting["Player"].apply(normalize_name)
    bowling["Player"] = bowling["Player"].apply(normalize_name)
    auction["Clean Name"] = auction["Players"].apply(normalize_name)

    batting_num_cols = ["Runs", "Inns", "SR", "4s", "6s", "BF", "50", "100", "Year"]
    for col in batting_num_cols:
        if col in batting.columns:
            batting[col] = safe_num(batting[col]).fillna(0)

    bowling_num_cols = ["Wkts", "Econ", "SR", "4", "5", "Year", "Overs", "Runs"]
    for col in bowling_num_cols:
        if col in bowling.columns:
            bowling[col] = safe_num(bowling[col]).fillna(0)

    # Use pre-auction seasons (<= 2024) to avoid temporal data leakage when predicting 2025 auction price
    batting_older = batting[batting["Year"] <= 2023]
    batting_2024 = batting[batting["Year"] == 2024]
    bowling_older = bowling[bowling["Year"] <= 2023]
    bowling_2024 = bowling[bowling["Year"] == 2024]

    print("Step 2: Computing pre-auction performance features (2020-2024)...")
    older_features = _compute_period_features(batting_older, bowling_older)
    recent_features = _compute_period_features(batting_2024, bowling_2024)
    consistency = _compute_consistency(
        batting[batting["Year"] <= 2024], bowling[bowling["Year"] <= 2024]
    )

    all_players = sorted(set(older_features["Player"]) | set(recent_features["Player"]))
    combined = pd.DataFrame({"Player": all_players})

    older_idx = older_features.set_index("Player")
    recent_idx = recent_features.set_index("Player")

    for col in ["Batting_Score", "Bowling_Score", "Impact_Score"]:
        val_recent = combined["Player"].map(recent_idx[col]).fillna(0)
        val_older = combined["Player"].map(older_idx[col]).fillna(0)
        # Weight 2024 form (60%) + 2020-2023 track record (40%)
        combined[col] = 0.6 * val_recent + 0.4 * val_older

    combined = pd.merge(combined, consistency, on="Player", how="left").fillna(0)

    print("Step 3: Matching auction players to performance records...")
    auction_clean = auction[["Players", "Clean Name", "Type", "Sold"]].rename(
        columns={"Type": "Role", "Players": "Auction Raw Name"}
    )
    auction_clean["Price"] = safe_num(auction_clean["Sold"]).fillna(0)
    sold_auction = auction_clean[auction_clean["Price"] > 0].copy()

    lookup = build_name_lookup(combined["Player"].unique())
    sold_auction["Matched Name"] = sold_auction["Clean Name"].apply(
        lambda x: match_player_to_reference(x, lookup, fuzzy_threshold=85)
    )

    matched_count = sold_auction["Matched Name"].notna().sum()
    total_sold = len(sold_auction)
    print(f"Matched {matched_count} / {total_sold} sold players ({matched_count / total_sold * 100:.1f}%)")

    unmatched = sold_auction[sold_auction["Matched Name"].isna()]["Auction Raw Name"].tolist()
    print(f"Unmatched sold players ({len(unmatched)}): {unmatched[:20]}")

    merged = pd.merge(
        sold_auction[sold_auction["Matched Name"].notna()],
        combined,
        left_on="Matched Name",
        right_on="Player",
        how="inner",
    )

    # Deduplicate in case two auction rows somehow map to one player
    merged = merged.drop_duplicates(subset=["Matched Name"]).copy()

    final_df = merged[
        [
            "Auction Raw Name",
            "Role",
            "Batting_Score",
            "Bowling_Score",
            "Consistency_Score",
            "Impact_Score",
            "Price",
            "Clean Name",
            "Matched Name",
        ]
    ].rename(
        columns={
            "Auction Raw Name": "Player",
            "Batting_Score": "Batting",
            "Bowling_Score": "Bowling",
            "Consistency_Score": "Consistency",
            "Impact_Score": "Impact",
        }
    )

    return final_df.reset_index(drop=True)


if __name__ == "__main__":
    final_dataset = prepare_auction_data()
    print("\n--- Final Dataset Preview ---")
    print(final_dataset.head(10))
    print(f"\nTotal sold players ready for modeling: {len(final_dataset)}")

    for out_path in ["Data/cleaned_auction_dataset.csv", "Data/final_auction_features.csv"]:
        final_dataset.to_csv(out_path, index=False)
        print(f"Saved to {out_path}")
