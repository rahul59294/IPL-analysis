import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from train_regression_model import build_and_evaluate_models


def analyze_auction_values():
    print("Loading cleaned auction dataset...")
    df = pd.read_csv("Data/cleaned_auction_dataset.csv")

    best_name, results_df, scored_df = build_and_evaluate_models(df)
    print("\n--- Model Comparison ---")
    print(results_df.to_string(index=False))
    print(f"\nUsing model: {best_name}")

    scored_df = scored_df.rename(columns={"Price": "Actual Price"})
    scored_df["Difference"] = np.round(
        scored_df["Predicted Price"] - scored_df["Actual Price"], 2
    )
    scored_df["Classification"] = np.where(
        scored_df["Difference"] > 0, "Undervalued", "Overvalued"
    )

    undervalued = scored_df[scored_df["Classification"] == "Undervalued"].sort_values(
        by="Difference", ascending=False
    )
    overvalued = scored_df[scored_df["Classification"] == "Overvalued"].sort_values(
        by="Difference", ascending=True
    )

    top_10_undervalued = undervalued.head(10)
    top_10_overvalued = overvalued.head(10)

    # Save charts
    plt.figure(figsize=(10, 6))
    plt.bar(top_10_undervalued["Player"], top_10_undervalued["Difference"], color="#2e7d32")
    plt.title("Top 10 Undervalued Players (Predicted - Actual)")
    plt.xlabel("Player")
    plt.ylabel("Undervaluation (Cr)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("Data/undervalued_players.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.bar(top_10_overvalued["Player"], abs(top_10_overvalued["Difference"]), color="#c62828")
    plt.title("Top 10 Overvalued Players (Actual - Predicted)")
    plt.xlabel("Player")
    plt.ylabel("Overvaluation (Cr)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("Data/overvalued_players.png")
    plt.close()

    print(f"\nAverage Undervaluation: {undervalued['Difference'].mean():.2f} Cr")
    print(f"Average Overvaluation: {abs(overvalued['Difference']).mean():.2f} Cr")

    print("\n--- Top 10 Undervalued Players ---")
    print(
        top_10_undervalued[
            ["Player", "Role", "Actual Price", "Predicted Price", "Value Score", "Difference"]
        ].to_string(index=False)
    )

    print("\n--- Top 10 Overvalued Players ---")
    print(
        top_10_overvalued[
            ["Player", "Role", "Actual Price", "Predicted Price", "Value Score", "Difference"]
        ].to_string(index=False)
    )

    scored_df.to_csv("Data/auction_analysis.csv", index=False)
    print(f"\nFull analysis saved to Data/auction_analysis.csv ({len(scored_df)} players)")


if __name__ == "__main__":
    analyze_auction_values()
