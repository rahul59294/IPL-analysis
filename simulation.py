import numpy as np
import pandas as pd


def get_player_stats(player_name, batting_data, batting_2025, bowling_data, bowling_2025):
    """
    Extracts and merges historical (<= 2024) and 2025 player stats into a
    weighted average (70% 2025 form, 30% historical track record).
    """
    hist_bat = batting_data[
        (batting_data["Player"] == player_name) & (batting_data["Year"] <= 2024)
    ]
    if not hist_bat.empty and hist_bat["Inns"].sum() > 0:
        avg_runs_hist = hist_bat["Runs"].sum() / hist_bat["Inns"].sum()
        avg_balls_hist = hist_bat["BF"].sum() / hist_bat["Inns"].sum()
        avg_sr_hist = (
            (hist_bat["Runs"].sum() / hist_bat["BF"].sum()) * 100.0
            if hist_bat["BF"].sum() > 0
            else 120.0
        )
    else:
        avg_runs_hist, avg_balls_hist, avg_sr_hist = 0.0, 0.0, 0.0

    hist_bowl = bowling_data[
        (bowling_data["Player"] == player_name) & (bowling_data["Year"] <= 2024)
    ]
    if not hist_bowl.empty and hist_bowl["Overs"].sum() > 0:
        avg_econ_hist = hist_bowl["Runs"].sum() / hist_bowl["Overs"].sum()
        avg_wkts_hist = hist_bowl["Wkts"].sum() / max(1, hist_bowl["Mat"].sum())
    else:
        avg_econ_hist, avg_wkts_hist = 8.5, 0.0

    b25 = batting_2025[batting_2025["Batter"] == player_name]
    avg_runs_25 = b25["R"].mean() if not b25.empty else avg_runs_hist
    avg_balls_25 = b25["B"].mean() if not b25.empty else avg_balls_hist
    avg_sr_25 = b25["SR"].mean() if not b25.empty else avg_sr_hist

    bo25 = bowling_2025[bowling_2025["Bowler"] == player_name]
    avg_econ_25 = bo25["Econ"].mean() if not bo25.empty else avg_econ_hist
    avg_wkts_25 = bo25["W"].mean() if not bo25.empty else avg_wkts_hist

    if avg_sr_hist == 0 and avg_sr_25 == 0:
        avg_sr_hist = avg_sr_25 = 110.0
    if avg_runs_hist == 0:
        avg_runs_hist = avg_runs_25
    if avg_balls_hist == 0:
        avg_balls_hist = avg_balls_25

    return {
        "final_runs": 0.7 * avg_runs_25 + 0.3 * avg_runs_hist,
        "final_balls": max(1.0, 0.7 * avg_balls_25 + 0.3 * avg_balls_hist),
        "final_SR": 0.7 * avg_sr_25 + 0.3 * avg_sr_hist,
        "final_econ": 0.7 * avg_econ_25 + 0.3 * avg_econ_hist,
        "final_wkts": 0.7 * avg_wkts_25 + 0.3 * avg_wkts_hist,
    }


def simulate_innings(
    team_df,
    opp_team_df,
    batting_data,
    batting_2025,
    bowling_data,
    bowling_2025,
    target=None,
    model_type="SR",
    rand_factor=1.0,
):
    """
    Simulates a full T20 innings returning batting & bowling scorecards.
    - model_type='SR': Empirical 2025 match sampling with rand_factor dispersion.
    - model_type='RPB': Parametric Runs-Per-Ball simulation blending 2025 + historical stats.
    """
    rand_factor = max(0.3, min(2.0, float(rand_factor)))
    batters = []
    total_runs_bat = 0
    total_balls_bat = 0
    total_wickets_bat = 0

    team_df_sorted = team_df.sort_values(by="batting_order", na_position="last").head(11)

    for _, player in team_df_sorted.iterrows():
        if total_balls_bat >= 120 or total_wickets_bat >= 10:
            break
        if target is not None and total_runs_bat >= target:
            break

        p_name = player["Player"]
        role = player.get("Role", "Batter")
        p_data = batting_2025[batting_2025["Batter"] == p_name]
        balls_remaining = 120 - total_balls_bat

        if model_type == "RPB" or p_data.empty:
            stats = get_player_stats(p_name, batting_data, batting_2025, bowling_data, bowling_2025)
            mean_balls = max(2.0, stats["final_balls"])
            b = int(np.clip(np.random.normal(mean_balls, mean_balls * 0.35 * rand_factor), 1, balls_remaining))
            rpb = max(0.3, stats["final_SR"] / 100.0)
            r = int(max(0, round(np.random.normal(b * rpb, max(2.0, b * 0.3 * rand_factor)))))
            out_prob = 0.78 if b < 25 else 0.65
            out_no = "out" if np.random.rand() < out_prob else "not out"
        else:
            row = p_data.sample(1).iloc[0]
            base_r = float(row["R"])
            base_b = max(1.0, float(row["B"]))
            noise = np.random.normal(1.0, 0.15 * rand_factor)
            b = int(np.clip(round(base_b * noise), 1, balls_remaining))
            r = int(max(0, round(base_r * (b / base_b) * np.random.normal(1.0, 0.12 * rand_factor))))
            out_no = str(row["O/NO"]).strip().lower()

        if target is not None and total_runs_bat + r >= target:
            r = target - total_runs_bat

        batters.append(
            {
                "Player": p_name,
                "Runs": r,
                "Balls": b,
                "SR": round((r / b * 100.0), 2) if b > 0 else 0.0,
                "OUT/NO": out_no,
            }
        )

        total_runs_bat += r
        total_balls_bat += b
        if out_no not in ("no", "not out"):
            total_wickets_bat += 1

    batting_table = [
        {"Player": b["Player"], "Runs": b["Runs"], "Balls": b["Balls"], "SR": b["SR"]}
        for b in batters
    ]

    # 2. BOWLER SIMULATION
    available_bowlers = [
        p["Player"]
        for _, p in opp_team_df.iterrows()
        if p.get("Role", "Batter") not in ("Batter", "Wicketkeeper")
    ]

    bowler_stats = []
    for p_name in available_bowlers:
        p_data = bowling_2025[bowling_2025["Bowler"] == p_name]
        if p_data.empty:
            stats = get_player_stats(p_name, batting_data, batting_2025, bowling_data, bowling_2025)
            bowler_stats.append(
                {
                    "Player": p_name,
                    "Runs": max(1, int(round(stats["final_econ"] * 3.5))),
                    "Wickets": int(round(stats["final_wkts"])),
                    "Overs": 3.0,
                    "sim_balls": 0,
                }
            )
        else:
            row = p_data.sample(1).iloc[0]
            bowler_stats.append(
                {
                    "Player": p_name,
                    "Runs": int(row["R"]),
                    "Wickets": int(row["W"]),
                    "Overs": float(row["O"]),
                    "sim_balls": 0,
                }
            )

    # Allocate balls bowled == total balls faced (max 24 balls per bowler)
    balls_pool = total_balls_bat
    for b in bowler_stats:
        if balls_pool <= 0:
            break
        sampled_balls = int(b["Overs"]) * 6 + int(round((b["Overs"] - int(b["Overs"])) * 10))
        if sampled_balls <= 0:
            sampled_balls = 24
        alloc = min(sampled_balls, 24, balls_pool)
        b["sim_balls"] = alloc
        balls_pool -= alloc

    if balls_pool > 0:
        for b in bowler_stats:
            if balls_pool <= 0:
                break
            take = min(24 - b["sim_balls"], balls_pool)
            if take > 0:
                b["sim_balls"] += take
                balls_pool -= take

    active_bowlers = [b for b in bowler_stats if b["sim_balls"] > 0]
    if not active_bowlers:
        return {
            "batting_table": batting_table,
            "bowling_table": [
                {
                    "Player": "Team Bowling",
                    "Overs": total_balls_bat // 6 + (total_balls_bat % 6) / 10.0,
                    "Runs": total_runs_bat,
                    "Wickets": total_wickets_bat,
                }
            ],
            "total_runs": total_runs_bat,
            "total_wickets": total_wickets_bat,
        }

    # Scale bowler runs to match exact batting total
    bowling_total_runs = sum(b["Runs"] for b in active_bowlers)
    if bowling_total_runs == 0:
        for b in active_bowlers:
            b["Runs"] = 10
        bowling_total_runs = sum(b["Runs"] for b in active_bowlers)

    scaling_factor = total_runs_bat / bowling_total_runs
    for b in active_bowlers:
        b["sim_runs"] = int(round(b["Runs"] * scaling_factor))
    diff = total_runs_bat - sum(b["sim_runs"] for b in active_bowlers)
    if diff != 0:
        active_bowlers[0]["sim_runs"] = max(0, active_bowlers[0]["sim_runs"] + diff)

    # Reconcile bowler wickets with batting wickets
    for b in active_bowlers:
        b["sim_wkts"] = b["Wickets"]
    diff_wkts = total_wickets_bat - sum(b["sim_wkts"] for b in active_bowlers)
    if diff_wkts > 0:
        for _ in range(diff_wkts):
            active_bowlers[np.random.randint(len(active_bowlers))]["sim_wkts"] += 1
    elif diff_wkts < 0:
        for _ in range(-diff_wkts):
            with_wkts = [i for i, b in enumerate(active_bowlers) if b["sim_wkts"] > 0]
            if not with_wkts:
                break
            active_bowlers[int(np.random.choice(with_wkts))]["sim_wkts"] -= 1

    bowling_table = [
        {
            "Player": b["Player"],
            "Overs": b["sim_balls"] // 6 + (b["sim_balls"] % 6) / 10.0,
            "Runs": b["sim_runs"],
            "Wickets": b["sim_wkts"],
        }
        for b in active_bowlers
    ]

    return {
        "batting_table": batting_table,
        "bowling_table": bowling_table,
        "total_runs": total_runs_bat,
        "total_wickets": total_wickets_bat,
    }


def simulate_match(team1_df, team2_df, data_dict, n_simulations, model_type="SR", rand_factor=1.0):
    """
    Monte Carlo full-match simulator returning win probabilities, average scores,
    and a representative sample scorecard.
    """
    team1_wins = 0
    team2_wins = 0
    ties = 0
    scores_1 = []
    scores_2 = []

    bd = data_dict["batting_data"]
    b25 = data_dict["batting_2025"]
    bod = data_dict["bowling_data"]
    bo25 = data_dict["bowling_2025"]

    sample_match = None

    for i in range(n_simulations):
        inn1 = simulate_innings(
            team1_df, team2_df, bd, b25, bod, bo25, model_type=model_type, rand_factor=rand_factor
        )
        score1 = inn1["total_runs"]
        scores_1.append(score1)

        target = score1 + 1
        inn2 = simulate_innings(
            team2_df,
            team1_df,
            bd,
            b25,
            bod,
            bo25,
            target=target,
            model_type=model_type,
            rand_factor=rand_factor,
        )
        score2 = inn2["total_runs"]
        scores_2.append(score2)

        if score2 >= target:
            team2_wins += 1
        elif score2 == score1:
            ties += 1
        else:
            team1_wins += 1

        if i == 0:
            sample_match = {
                "team1_batting": inn1["batting_table"],
                "team2_bowling": inn1["bowling_table"],
                "team1_score": score1,
                "team1_wickets": inn1["total_wickets"],
                "team2_batting": inn2["batting_table"],
                "team1_bowling": inn2["bowling_table"],
                "team2_score": score2,
                "team2_wickets": inn2["total_wickets"],
            }

    return {
        "team1_win_prob": round((team1_wins / n_simulations) * 100, 2),
        "team2_win_prob": round((team2_wins / n_simulations) * 100, 2),
        "tie_prob": round((ties / n_simulations) * 100, 2),
        "avg_team1_score": round(float(np.mean(scores_1)), 1),
        "avg_team2_score": round(float(np.mean(scores_2)), 1),
        "sample_match": sample_match,
    }
