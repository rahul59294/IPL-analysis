import numpy as np
import pandas as pd
from utils.helpers import normalize_name, normalize_team, safe_num


def _compute_batting_fantasy_score(row):
    """Computes fantasy batting points from R, B, 4s, 6s, SR when Score is missing."""
    runs = row.get("R", np.nan)
    if pd.isna(runs):
        return np.nan
    runs = float(runs)
    balls = float(row.get("B", 0) or 0)
    fours = float(row.get("4s", 0) or 0)
    sixes = float(row.get("6s", 0) or 0)
    sr = row.get("SR", np.nan)

    score = runs + fours * 4 + sixes * 6

    # Milestone bonuses
    if runs >= 100:
        score += 16
    elif runs >= 75:
        score += 12
    elif runs >= 50:
        score += 12
    elif runs >= 25:
        score += 4

    # Strike rate bonus/penalty (applies when >= 10 balls faced)
    if balls >= 10 and pd.notna(sr):
        sr = float(sr)
        if sr >= 170:
            score += 6
        elif sr >= 150:
            score += 4
        elif sr >= 130:
            score += 2
        elif sr < 50:
            score -= 6
        elif sr < 60:
            score -= 4
        elif sr < 70:
            score -= 2

    return score


def standardise_batting(df, team_code):
    """
    Standardises batting data by normalizing player/team names, ensuring
    numeric columns, and backfilling any missing fantasy Score values.
    """
    df = df.copy()
    df["team"] = normalize_team(team_code)

    if "Batter" in df.columns:
        df["Batter"] = df["Batter"].apply(normalize_name)

    if "SR" not in df.columns:
        df["SR"] = np.nan

    possible_cols = ["R", "B", "4s", "6s", "SR", "Score"]
    for col in possible_cols:
        if col in df.columns:
            df[col] = safe_num(df[col])

    if "Score" in df.columns:
        missing_mask = df["Score"].isna()
        if missing_mask.any():
            df.loc[missing_mask, "Score"] = df[missing_mask].apply(
                _compute_batting_fantasy_score, axis=1
            )

    return df


def standardise_bowling(df, team_code):
    """
    Standardises bowling data by normalizing player/team names and ensuring
    numeric columns.
    """
    df = df.copy()
    df["team"] = normalize_team(team_code)

    if "Bowler" in df.columns:
        df["Bowler"] = df["Bowler"].apply(normalize_name)

    possible_cols = ["R", "O", "M", "W", "Econ", "Dots", "Score"]
    for col in possible_cols:
        if col in df.columns:
            df[col] = safe_num(df[col])

    return df
