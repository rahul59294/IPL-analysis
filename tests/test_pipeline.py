import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_loader import load_all_data
from feature_engineering import (
    calculate_consistency,
    calculate_historical_scores,
    compute_fantasy_scores,
)
from scoring_model import combine_scores
from simulation import simulate_match
from team_selection import (
    enforce_team_mins,
    filter_contextual_players,
    select_diverse_team,
)
from train_regression_model import build_and_evaluate_models
from utils.helpers import normalize_name, normalize_team


def test_normalize_name_and_team():
    assert normalize_name("JM Sharma  (c)(wk)\xa0") == "jm sharma"
    assert normalize_name("Abishek Porel (wk)") == "abishek porel"
    assert normalize_name("Varun Chakaravarthy") == "cv varun"
    assert normalize_name("Lungisani Ngidi") == "l ngidi"
    assert normalize_name("Virat Kohli") == "v kohli"
    assert normalize_team("PBSK") == "PBKS"
    assert normalize_team(" rcb ") == "RCB"


def test_data_loader_cleanliness():
    data = load_all_data()
    assert data is not None
    assert data["batting_2025"]["Score"].isna().sum() == 0
    assert "PBSK" not in set(data["batting_order_df"]["Team"].dropna().unique())
    assert set(data["bowling_order_df"]["Primary Overs"].dropna().unique()) <= {
        "Powerplay",
        "Middle",
        "Death",
        "Unknown",
    }


def test_fantasy_xi_selection_constraints():
    data = load_all_data()
    fs = compute_fantasy_scores(
        data["batting_2025"],
        data["bowling_2025"],
        data["dismissals_data"],
        data["batting_order_df"],
        data["bowling_order_df"],
    )
    cons = calculate_consistency(data["batting_2025"], data["bowling_2025"])
    hist = calculate_historical_scores(
        data["batting_data"],
        data["bowling_data"],
        data["fielding_data"],
        data["dismissals_data"],
        data["partnership_runs_data"],
    )
    combined = combine_scores(
        fs, cons, hist, {"fantasy": 0.5, "consistency": 0.2, "historical": 0.3}
    )
    pool = combined[combined["team"].isin(["MI", "CSK"])]
    filtered = filter_contextual_players(pool)
    xi = select_diverse_team(
        filtered, {"Batter": 4, "Bowler": 3, "Allrounder": 2, "Flex": 1}
    )
    xi = enforce_team_mins(xi, filtered, "MI", "CSK")

    assert len(xi) == 11
    assert (xi["team"] == "MI").sum() >= 4
    assert (xi["team"] == "CSK").sum() >= 4
    assert "Wicketkeeper" in xi["Role"].values


def test_simulation_models():
    data = load_all_data()
    fs = compute_fantasy_scores(
        data["batting_2025"],
        data["bowling_2025"],
        data["dismissals_data"],
        data["batting_order_df"],
        data["bowling_order_df"],
    )
    cons = calculate_consistency(data["batting_2025"], data["bowling_2025"])
    hist = calculate_historical_scores(
        data["batting_data"],
        data["bowling_data"],
        data["fielding_data"],
        data["dismissals_data"],
        data["partnership_runs_data"],
    )
    combined = combine_scores(
        fs, cons, hist, {"fantasy": 0.5, "consistency": 0.2, "historical": 0.3}
    )
    t1 = select_diverse_team(
        combined[combined["team"] == "MI"],
        {"Batter": 4, "Bowler": 3, "Allrounder": 3, "Flex": 1},
    )
    t2 = select_diverse_team(
        combined[combined["team"] == "CSK"],
        {"Batter": 4, "Bowler": 3, "Allrounder": 3, "Flex": 1},
    )
    for model_type in ("SR", "RPB"):
        res = simulate_match(t1, t2, data, n_simulations=20, model_type=model_type, rand_factor=1.0)
        total_prob = res["team1_win_prob"] + res["team2_win_prob"] + res["tie_prob"]
        assert abs(total_prob - 100.0) < 0.1
        assert res["avg_team1_score"] > 0 and res["avg_team2_score"] > 0


def test_auction_ml_pipeline():
    df = pd.read_csv("Data/cleaned_auction_dataset.csv")
    assert len(df) >= 170
    best_name, results_df, out = build_and_evaluate_models(df)
    assert best_name in results_df["Model"].values
    assert (out["Value Score"] >= 0).all() and (out["Value Score"] <= 100).all()
    assert (out["Predicted Price"] >= 0).all()
