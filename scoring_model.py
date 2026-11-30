import pandas as pd


def _min_max_scale_100(series):
    """Scales a numeric series to [0, 100] so weighted components are comparable."""
    s = series.fillna(0.0)
    min_v = s.min()
    max_v = s.max()
    if max_v <= min_v:
        return s * 0.0
    return ((s - min_v) / (max_v - min_v)) * 100.0


def combine_scores(fantasy_scores, consistency_summary, historical_features, weights):
    """
    Combines fantasy, consistency, and historical scores on a normalized [0, 100]
    scale using custom weights. Preserves raw component scores for display.
    """
    combined_data = pd.merge(
        fantasy_scores,
        consistency_summary[["Player", "matches_played", "consistency_index"]],
        on="Player",
        how="left",
    )
    combined_data = pd.merge(
        combined_data,
        historical_features[["Player", "historical_score"]],
        on="Player",
        how="left",
    )

    combined_data["fantasy_score"] = combined_data["fantasy_score"].fillna(0.0)
    combined_data["consistency_index"] = combined_data["consistency_index"].fillna(0.0)
    combined_data["historical_score"] = combined_data["historical_score"].fillna(0.0)

    fantasy_norm = _min_max_scale_100(combined_data["fantasy_score"])
    consistency_norm = _min_max_scale_100(combined_data["consistency_index"])
    historical_norm = _min_max_scale_100(combined_data["historical_score"])

    combined_data["combined_score"] = (
        weights["fantasy"] * fantasy_norm
        + weights["consistency"] * consistency_norm
        + weights["historical"] * historical_norm
    )

    return combined_data
