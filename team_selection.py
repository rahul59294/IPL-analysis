import pandas as pd


def filter_contextual_players(fantasy_scores_contextual):
    """
    Filters players based on match context (top-order batters vs powerplay bowlers),
    always preserving Wicketkeepers so a valid XI can be selected.
    """
    df = fantasy_scores_contextual.copy()
    is_top_bat = df["batting_order"].fillna(99) <= 3
    is_pp_bowl = df["bowling_order"] == "Powerplay"
    is_wk = df["Role"] == "Wicketkeeper"

    top_batsmen_score = df.loc[is_top_bat, "combined_score"].mean() if is_top_bat.any() else 0.0
    power_bowlers_score = df.loc[is_pp_bowl, "combined_score"].mean() if is_pp_bowl.any() else 0.0

    if top_batsmen_score >= power_bowlers_score:
        # Favor top-order batters: exclude pure powerplay bowlers (who aren't top-3 batters or WKs)
        return df[~(is_pp_bowl & ~is_top_bat & ~is_wk)].copy()
    else:
        # Favor powerplay bowlers: exclude pure top-order batters (who aren't powerplay bowlers or WKs)
        return df[~(is_top_bat & ~is_pp_bowl & ~is_wk)].copy()


def select_diverse_team(pool, role_requirements):
    """
    Selects up to 11 top players from a filtered pool based on role requirements:
    1 Wicketkeeper + requested Batters, Bowlers, Allrounders + Flex spots.
    """
    pool = pool.sort_values(by="combined_score", ascending=False).drop_duplicates("Player")

    wk_pool = pool[pool["Role"] == "Wicketkeeper"]
    if not wk_pool.empty:
        wicketkeeper = wk_pool.head(1)
        remaining_pool = pool[~pool["Player"].isin(wicketkeeper["Player"])]
    else:
        wicketkeeper = pd.DataFrame(columns=pool.columns)
        remaining_pool = pool

    batters = remaining_pool[remaining_pool["Role"] == "Batter"].head(
        role_requirements.get("Batter", 4)
    )
    bowlers = remaining_pool[remaining_pool["Role"] == "Bowler"].head(
        role_requirements.get("Bowler", 3)
    )
    allrounders = remaining_pool[remaining_pool["Role"] == "Allrounder"].head(
        role_requirements.get("Allrounder", 2)
    )

    selected_core = pd.concat([wicketkeeper, batters, bowlers, allrounders]).drop_duplicates(
        "Player"
    )

    remaining = remaining_pool[~remaining_pool["Player"].isin(selected_core["Player"])]
    flex_needed = max(role_requirements.get("Flex", 1), 11 - len(selected_core))
    flex = remaining.head(flex_needed)

    final_team = (
        pd.concat([selected_core, flex])
        .drop_duplicates("Player")
        .sort_values(by="combined_score", ascending=False)
        .head(11)
    )
    return final_team.reset_index(drop=True)


def enforce_team_mins(team, pool, user_team1, user_team2, min_players=4):
    """
    Ensures the final 11 has at least `min_players` from each playing team
    by swapping out the lowest-scoring non-WK players from the over-represented team.
    """
    team = team.copy()
    other_map = {user_team1: user_team2, user_team2: user_team1}

    for current_team in [user_team1, user_team2]:
        other_team = other_map[current_team]
        current_count = int((team["team"] == current_team).sum())
        if current_count >= min_players:
            continue

        needed = min_players - current_count
        available_players = (
            pool[(pool["team"] == current_team) & (~pool["Player"].isin(team["Player"]))]
            .sort_values(by="combined_score", ascending=False)
            .head(needed)
        )
        if available_players.empty:
            continue

        # Drop lowest-scoring non-WK players from the other team (keeping >= min_players if possible)
        drop_candidates = team[
            (team["team"] == other_team) & (team["Role"] != "Wicketkeeper")
        ].sort_values(by="combined_score", ascending=True)

        num_to_drop = min(len(available_players), len(drop_candidates))
        if num_to_drop > 0:
            drop_players = drop_candidates.head(num_to_drop)["Player"]
            team = team[~team["Player"].isin(drop_players)]
            team = pd.concat([team, available_players.head(num_to_drop)], ignore_index=True)

    return team.sort_values(by="combined_score", ascending=False).head(11).reset_index(drop=True)
