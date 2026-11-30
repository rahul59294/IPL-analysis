import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# ==========================================
# PART 1: DATA LOADING
# ==========================================
def load_data():
    """Loads all required data files and prepares them."""
    print("Loading data...")
    try:
        # Check current dir or Data/ dir
        def get_path(f):
            return f if os.path.exists(f) else f"Data/{f}"
            
        batting_data = pd.read_csv(get_path("batting_data.csv"))
        bowling_data = pd.read_csv(get_path("bowling_data.csv"))
        auction_data = pd.read_csv(get_path("cleaned_auction_dataset.csv"))
        return batting_data, bowling_data, auction_data
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None

# ==========================================
# PART 2: MATCH SIMULATION
# ==========================================
def get_top_11(team_name, batting_data, bowling_data):
    """Selects the top 11 players for a team based on inferred roles for a balanced XI."""
    team_bat = batting_data[batting_data['Team'] == team_name]
    team_bowl = bowling_data[bowling_data['Team'] == team_name]
    
    # Aggregate stats per player
    bat_agg = team_bat.groupby('Player').agg(
        Total_Runs=('Runs', 'sum'),
        Avg_SR=('SR', 'mean'),
        Avg_BF=('BF', 'mean')
    ).reset_index()
    
    bowl_agg = team_bowl.groupby('Player').agg(
        Total_Wickets=('Wkts', 'sum'),
        Avg_Econ=('Econ', 'mean')
    ).reset_index()
    
    # Merge and create a score to select top 11
    merged = pd.merge(bat_agg, bowl_agg, on='Player', how='outer').fillna(0)
    
    if 'Score' in batting_data.columns:
        player_scores = batting_data.groupby('Player')['Score'].sum().reset_index()
        merged = pd.merge(merged, player_scores, on='Player', how='left').fillna(0)
    else:
        merged['Score'] = merged['Total_Runs'] + (merged['Total_Wickets'] * 25)
    
    # --- ROLE INFERENCE ---
    def assign_role(row):
        player_name = str(row['Player']).lower()
        wk_list = ["dhoni", "buttler", "rahul", "pant", "samson", "kishan", 
                   "de kock", "pooran", "klaasen", "salt", "jitesh", "saha", 
                   "wade", "karthik", "bairstow", "jurel"]
        if any(wk in player_name for wk in wk_list):
            return 'Wicketkeeper'
            
        r = row['Total_Runs']
        w = row['Total_Wickets']
        
        if r >= 150 and w >= 5:
            return 'Allrounder'
        elif w >= 10 or (w > 0 and r < 100):
            return 'Bowler'
        else:
            return 'Batter'
            
    merged['Role'] = merged.apply(assign_role, axis=1)
    
    # Sort by Score so we pick the best players in each role
    merged = merged.sort_values(by='Score', ascending=False)
    
    # --- SELECTION LOGIC ---
    wks = merged[merged['Role'] == 'Wicketkeeper']
    batters = merged[merged['Role'] == 'Batter']
    allrounders = merged[merged['Role'] == 'Allrounder']
    bowlers = merged[merged['Role'] == 'Bowler']
    
    selected_indices = []
    
    def pick_players(subset, n):
        picked = subset.head(n).index.tolist()
        selected_indices.extend(picked)
        return subset.drop(picked)
        
    # Target composition: 1 WK, 4 Batters, 2 Allrounders, 4 Bowlers = 11 players
    wks = pick_players(wks, 1)
    batters = pick_players(batters, 4)
    allrounders = pick_players(allrounders, 2)
    bowlers = pick_players(bowlers, 4)
    
    # If we didn't reach 11 players (e.g. not enough in a specific role), fill with highest remaining overall
    if len(selected_indices) < 11:
        remaining_players = merged.drop(selected_indices)
        needed = 11 - len(selected_indices)
        selected_indices.extend(remaining_players.head(needed).index.tolist())
        
    top_11 = merged.loc[selected_indices].copy()
    
    # Order XI logically: Batters/WKs first, then Allrounders, then Bowlers
    role_order = {'Batter': 1, 'Wicketkeeper': 2, 'Allrounder': 3, 'Bowler': 4}
    top_11['Role_Order'] = top_11['Role'].map(role_order).fillna(5)
    top_11 = top_11.sort_values(by=['Role_Order', 'Score'], ascending=[True, False]).drop('Role_Order', axis=1)
    
    # --- VALIDATION ---
    print(f"\n--- {team_name} Selected XI Role Counts ---")
    role_counts = top_11['Role'].value_counts()
    for role, count in role_counts.items():
        print(f"{role}s: {count}")
        
    return top_11

def simulate_innings(batters, bowlers, batting_data, bowling_data, rand_factor, target=None):
    """Simulates a single innings using real dataset sampling."""
    
    # Clamp randomness factor to safe range
    rand_factor = max(0.5, min(2.0, float(rand_factor)))
    base_variance = 0.1
    variance = base_variance * rand_factor
    
    # 5. TEAM STRENGTH FACTOR
    avg_score = batters['Score'].mean() if 'Score' in batters.columns else 1500
    team_strength_factor = max(0.9, min(1.15, 0.9 + (avg_score / 3000) * 0.25))
    
    total_runs_bat = 0
    total_balls_bat = 0
    total_wickets_bat = 0
    
    batting_scorecard = []
    
    for i, (_, batter) in enumerate(batters.iterrows()):
        if total_balls_bat >= 120 or total_wickets_bat >= 10:
            break
        if target is not None and total_runs_bat >= target:
            break
            
        p_name = batter['Player']
        p_data = batting_data[batting_data['Player'] == p_name]
        
        if p_data.empty:
            r, b, out_no, score = 0, 1, 'OUT', 0
        else:
            weights = p_data['Score'].fillna(0) + 1 if 'Score' in p_data.columns else None
            row = p_data.sample(1, weights=weights).iloc[0]
            
            r = int(row.get('R', row.get('Runs', 0)))
            b = int(max(1, row.get('B', row.get('BF', 1))))
            out_no = row.get('O/NO', 'OUT')
            
            # 4. DYNAMIC BALL DISTRIBUTION
            sampled_balls = b
            if i < 2:
                realistic_limit = np.random.randint(15, 46)
            elif i < 6:
                realistic_limit = np.random.randint(8, 31)
            else:
                realistic_limit = np.random.randint(3, 21)
                
            balls_left = 120 - total_balls_bat
            realistic_limit = min(realistic_limit, balls_left)
                
            orig_b = sampled_balls
            b = min(sampled_balls, realistic_limit)
            b = max(1, b) # Ensure player bats at least 1 ball if they get to bat
            
            if orig_b > 0 and b < orig_b:
                r = int(round(r * (b / orig_b)))
                
            # --- DYNAMIC INNINGS FLOW & MATCH CONTEXT ---
            run_multiplier = 1.0 * team_strength_factor
            is_out = (out_no != 'NO')
            overs_bowled = total_balls_bat / 6.0
            
            # 1. Match Phases
            if overs_bowled < 6:
                run_multiplier = 1.15
            elif overs_bowled < 15:
                run_multiplier = 1.0
            else:
                run_multiplier = 1.3
                if not is_out and np.random.rand() < 0.25:
                    is_out = True
                    
            # 2. Collapse Effect
            if total_wickets_bat >= 5 and overs_bowled < 12:
                run_multiplier *= 0.85
                
            # 3. Chase Pressure
            if target is not None:
                balls_left = 120 - total_balls_bat
                if balls_left > 0:
                    runs_needed_now = target - total_runs_bat
                    req_rr = (runs_needed_now / balls_left) * 6.0
                    if req_rr > 12:
                        run_multiplier *= 1.2
                        if not is_out and np.random.rand() < 0.3:
                            is_out = True
                            
            # Apply multipliers
            r = int(round(r * run_multiplier))
            out_no = 'OUT' if is_out else 'NO'
            # --------------------------------------------
            
            # 1. Batting runs variation
            r = int(max(0, round(r * np.random.uniform(1 - variance, 1 + variance))))
            
            # Avoid extreme values like 100 runs in 10 balls
            if b <= 10 and r > 30:
                r = 30
            elif b <= 20 and r > 60:
                r = 60
            
            # --- CHASE LOGIC FIX ---
            if target is not None and (total_runs_bat + r) >= target:
                runs_needed = target - total_runs_bat
                if r > 0:
                    balls_needed = max(1, int(round(b * (runs_needed / r))))
                    b = min(b, balls_needed)
                
                # Ensure we don't exceed 120 balls total
                if total_balls_bat + b > 120:
                    b = max(1, 120 - total_balls_bat)
                    
                r = runs_needed + np.random.randint(0, 6)
                out_no = 'NO'
                
        batting_scorecard.append({
            'Player': p_name,
            'Runs': r,
            'Balls': b,
            'SR': round((r / b * 100), 1) if b > 0 else 0.0
        })
        
        total_runs_bat += r
        total_balls_bat += b
        if out_no != 'NO':
            total_wickets_bat += 1

    # 2. ADD EXTRAS & Match total variation
    extras_mean = 8 + (1.5 if total_balls_bat > 90 else 0)
    extras = int(round(np.random.normal(extras_mean, 2)))
    extras = max(5, min(extras, 15))
    team_total = total_runs_bat + extras
    
    new_team_total = int(max(0, round(team_total * np.random.uniform(1 - variance, 1 + variance))))
    extras += (new_team_total - team_total)
    if extras < 5: extras = 5
    team_total = total_runs_bat + extras
    
    if target is not None and team_total > max(target, total_runs_bat):
        extras = max(0, max(target, total_runs_bat) - total_runs_bat)
        team_total = total_runs_bat + extras
        
    batting_scorecard.append({
        'Player': 'Extras',
        'Runs': extras,
        'Balls': '-',
        'SR': '-'
    })

    # BOWLER SIMULATION
    valid_bowlers = bowlers[bowlers['Role'].isin(['Bowler', 'Allrounder'])]
    
    bowler_stats = []
    for _, bowler in valid_bowlers.iterrows():
        p_name = bowler['Player']
        p_data = bowling_data[bowling_data['Player'] == p_name]
        if p_data.empty:
            continue
            
        weights = p_data['Score'].fillna(0) + 1 if 'Score' in p_data.columns else None
        row = p_data.sample(1, weights=weights).iloc[0]
        
        r = int(row.get('Runs', row.get('R', 0)))
        w = int(row.get('Wkts', row.get('W', 0)))
        
        # 3. Wicket randomness
        w = int(max(0, round(w * np.random.uniform(1 - variance, 1 + variance))))
        
        o = float(row.get('Overs', row.get('O', 0)))
        
        bowler_stats.append({
            "Player": p_name,
            "Runs": r,
            "Wickets": w,
            "Overs": o,
            "sim_balls": 0
        })

    balls_pool = total_balls_bat
    for b in bowler_stats:
        if balls_pool <= 0: break
        sampled_balls = int(b['Overs']) * 6 + int(round((b['Overs'] - int(b['Overs'])) * 10))
        if sampled_balls <= 0: sampled_balls = 24
        alloc = min(sampled_balls, 24, balls_pool) # max 4 overs
        b['sim_balls'] = alloc
        balls_pool -= alloc
        
    if balls_pool > 0:
        for b in bowler_stats:
            if balls_pool <= 0: break
            can_take = 24 - b['sim_balls']
            if can_take > 0:
                take = min(can_take, balls_pool)
                b['sim_balls'] += take
                balls_pool -= take

    active_bowlers = [b for b in bowler_stats if b['sim_balls'] > 0]
    
    if not active_bowlers:
        # Fallback if no bowlers
        overs = total_balls_bat // 6
        remaining = total_balls_bat % 6
        fallback_ov = f"{overs}.{remaining}"
        return team_total, total_wickets_bat, batting_scorecard, [{'Player': 'Emergency Bowler', 'Overs': fallback_ov, 'Runs': team_total, 'Wickets': total_wickets_bat}]

    # CRITICAL MATCH CONSISTENCY FIX
    bowling_total_runs = sum(b['Runs'] for b in active_bowlers)
    if bowling_total_runs == 0:
        for b in active_bowlers: b['Runs'] = 10
        bowling_total_runs = sum(b['Runs'] for b in active_bowlers)
        
    if bowling_total_runs > 0:
        scaling_factor = team_total / bowling_total_runs
        for b in active_bowlers:
            b['sim_runs'] = int(round(b['Runs'] * scaling_factor))
            
            # Bowling runs conceded variance
            b['sim_runs'] = int(max(0, round(b['sim_runs'] * np.random.uniform(1 - variance, 1 + variance))))
            
        diff = team_total - sum(b['sim_runs'] for b in active_bowlers)
        if diff != 0 and active_bowlers:
            active_bowlers[-1]['sim_runs'] = max(0, active_bowlers[-1]['sim_runs'] + diff)
    else:
        for b in active_bowlers: b['sim_runs'] = 0

    # WICKETS FIX
    for b in active_bowlers: b['sim_wkts'] = b['Wickets']
    total_bowling_wkts = sum(b['sim_wkts'] for b in active_bowlers)
    diff_wkts = total_wickets_bat - total_bowling_wkts
    
    if diff_wkts > 0:
        for _ in range(diff_wkts):
            idx = np.random.randint(len(active_bowlers))
            active_bowlers[idx]['sim_wkts'] += 1
    elif diff_wkts < 0:
        for _ in range(-diff_wkts):
            with_wkts = [i for i, b in enumerate(active_bowlers) if b['sim_wkts'] > 0]
            if with_wkts:
                idx = np.random.choice(with_wkts)
                active_bowlers[idx]['sim_wkts'] -= 1
            else: break
            
    bowling_scorecard = []
    total_balls_bowled = 0
    for b in active_bowlers:
        overs = b['sim_balls'] // 6
        remaining = b['sim_balls'] % 6
        ov_str = f"{overs}.{remaining}"
        
        bowling_scorecard.append({
            "Player": b['Player'],
            "Overs": ov_str,
            "Runs": b['sim_runs'],
            "Wickets": b['sim_wkts']
        })
        total_balls_bowled += b['sim_balls']
        
    return team_total, total_wickets_bat, batting_scorecard, bowling_scorecard

def simulate_match(team1_name, team2_name, n_sims, rand_factor, batting_data, bowling_data):
    """Runs a Monte Carlo simulation of matches between two teams."""
    print(f"\nPreparing teams: {team1_name} vs {team2_name}")
    t1_players = get_top_11(team1_name, batting_data, bowling_data)
    
    # STEP 6: TEAM CONSISTENCY - Prevent player from appearing in both teams
    t1_names = t1_players['Player'].tolist()
    filtered_bat = batting_data[~batting_data['Player'].isin(t1_names)]
    filtered_bowl = bowling_data[~bowling_data['Player'].isin(t1_names)]
    
    t2_players = get_top_11(team2_name, filtered_bat, filtered_bowl)
    
    if len(t1_players) == 0 or len(t2_players) == 0:
        print("Could not find enough players for one or both teams. Check team names.")
        return
        
    t1_wins = 0
    t2_wins = 0
    t1_scores = []
    t2_scores = []
    
    print(f"Running {n_sims} simulations...")
    sample_match = None
    
    for i in range(n_sims):
        # T1 bats first
        t1_runs, t1_wkts, t1_bat_card, t1_bowl_card = simulate_innings(t1_players, t2_players, batting_data, bowling_data, rand_factor)
        t1_scores.append(t1_runs)
        
        # T2 chases
        t2_runs, t2_wkts, t2_bat_card, t2_bowl_card = simulate_innings(t2_players, t1_players, batting_data, bowling_data, rand_factor, target=t1_runs + 1)
        
        # Match result logic
        if t2_runs >= t1_runs + 1:
            t2_wins += 1
        elif t1_runs > t2_runs:
            t1_wins += 1
        else:
            # Tie break randomly
            if np.random.rand() > 0.5: t1_wins += 1 
            else: t2_wins += 1
            
        t2_scores.append(t2_runs)
        
        # Save the first match as a sample
        if i == 0:
            sample_match = {
                't1_runs': t1_runs, 't1_wkts': t1_wkts, 
                't1_bat_card': t1_bat_card, 't2_bowl_card': t1_bowl_card,
                
                't2_runs': t2_runs, 't2_wkts': t2_wkts, 
                't2_bat_card': t2_bat_card, 't1_bowl_card': t2_bowl_card
            }
            
    # Outputs
    t1_win_prob = (t1_wins / n_sims) * 100
    t2_win_prob = (t2_wins / n_sims) * 100
    t1_avg = np.mean(t1_scores)
    t2_avg = np.mean(t2_scores)
    
    print(f"\n--- Simulation Results ({n_sims} matches) ---")
    print(f"{team1_name} Win Probability: {t1_win_prob:.1f}%")
    print(f"{team2_name} Win Probability: {t2_win_prob:.1f}%")
    print(f"{team1_name} Avg Score: {t1_avg:.1f}")
    print(f"{team2_name} Avg Score: {t2_avg:.1f}")
    
    print(f"\n--- Sample Match Scorecard ---")
    print(f"\n{team1_name} Innings: {sample_match['t1_runs']}/{sample_match['t1_wkts']}")
    print("Batting:")
    df1_bat = pd.DataFrame(sample_match['t1_bat_card'])
    print(df1_bat.to_string(index=False) if not df1_bat.empty else "No batting data")
    print("\nBowling:")
    df2_bowl = pd.DataFrame(sample_match['t2_bowl_card'])
    print(df2_bowl.to_string(index=False) if not df2_bowl.empty else "No bowling data")
    
    print(f"\n{team2_name} Innings: {sample_match['t2_runs']}/{sample_match['t2_wkts']}")
    
    # Optional chase display
    if sample_match['t2_runs'] >= sample_match['t1_runs'] + 1:
        balls_used = sum(b['Balls'] for b in sample_match['t2_bat_card'] if isinstance(b['Balls'], int))
        balls_remaining = 120 - balls_used
        wkts_remaining = 10 - sample_match['t2_wkts']
        print(f"[{team2_name} won by {wkts_remaining} wickets with {balls_remaining} balls remaining]")
        
    print("Batting:")
    df2_bat = pd.DataFrame(sample_match['t2_bat_card'])
    print(df2_bat.to_string(index=False) if not df2_bat.empty else "No batting data")
    print("\nBowling:")
    df1_bowl = pd.DataFrame(sample_match['t1_bowl_card'])
    print(df1_bowl.to_string(index=False) if not df1_bowl.empty else "No bowling data")
    
    # Plotting
    plt.figure(figsize=(10, 5))
    
    # Subplot 1: Score Distribution
    plt.subplot(1, 2, 1)
    plt.hist(t1_scores, alpha=0.6, label=team1_name, bins=20)
    plt.hist(t2_scores, alpha=0.6, label=team2_name, bins=20)
    plt.title("Team Score Distribution")
    plt.xlabel("Runs")
    plt.ylabel("Frequency")
    plt.legend()
    
    # Subplot 2: Win Probabilities
    plt.subplot(1, 2, 2)
    plt.bar([team1_name, team2_name], [t1_win_prob, t2_win_prob], color=['blue', 'orange'])
    plt.title("Win Probability (%)")
    plt.ylabel("Probability")
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(2)
    print("Close the plot window to continue...")
    plt.show()

# ==========================================
# PART 3: AUCTION ANALYSIS
# ==========================================
def run_auction_analysis(auction_data):
    """Trains regression model on cleaned auction data and generates insights."""
    print("\n--- Auction Prediction & Analysis ---")
    
    df = auction_data.copy()
    
    # Train Linear Regression model
    features = ['Batting', 'Bowling', 'Consistency', 'Impact']
    X = df[features].fillna(0)
    y = df['Price'].fillna(0)
    
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
    
    print(f"Training Samples: {len(X_train)}")
    print(f"Testing Samples: {len(X_test)}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    
    # Calculate Value Score based on normalized coefficients
    abs_coeffs = np.abs(model.coef_)
    norm_coeffs = abs_coeffs / np.sum(abs_coeffs)
    
    # Scale entire dataset for final output table logic
    X_all_scaled = scaler.transform(X)
    
    df['Value Score'] = (
        norm_coeffs[0] * X_all_scaled[:, 0] +
        norm_coeffs[1] * X_all_scaled[:, 1] +
        norm_coeffs[2] * X_all_scaled[:, 2] +
        norm_coeffs[3] * X_all_scaled[:, 3]
    )
    
    df['Predicted Price'] = np.maximum(model.predict(X_all_scaled), 0)
    df['Difference'] = df['Predicted Price'] - df['Price']
    
    from sklearn.metrics import r2_score, mean_squared_error

    # Calculate metrics on test data ONLY
    predictions_test = np.maximum(model.predict(X_test_scaled), 0)
    r2 = r2_score(y_test, predictions_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions_test))

    # Print results clearly
    print("\n--- Model Evaluation ---")
    print(f"R² Score: {round(r2, 3)}")
    print(f"RMSE: {round(rmse, 3)} Cr")
    
    # Find undervalued and overvalued
    undervalued = df[df['Difference'] > 0].sort_values('Difference', ascending=False)
    overvalued = df[df['Difference'] < 0].sort_values('Difference', ascending=True)
    
    print("\n[ Top 10 Undervalued Players ]")
    print(undervalued[['Player', 'Price', 'Predicted Price', 'Difference']].head(10).to_string(index=False))
    
    print("\n[ Top 10 Overvalued Players ]")
    print(overvalued[['Player', 'Price', 'Predicted Price', 'Difference']].head(10).to_string(index=False))
    
    avg_under = undervalued['Difference'].mean()
    avg_over = np.abs(overvalued['Difference']).mean()
    
    print(f"\nAverage Undervaluation: {avg_under:.2f} Cr")
    print(f"Average Overvaluation: {avg_over:.2f} Cr")
    
    # Graphs
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    top_u = undervalued.head(10)
    plt.bar(top_u['Player'], top_u['Difference'], color='green')
    plt.xticks(rotation=45, ha='right')
    plt.title("Top Undervalued Players")
    plt.ylabel("Difference (Cr)")
    
    plt.subplot(1, 3, 2)
    top_o = overvalued.head(10)
    plt.bar(top_o['Player'], np.abs(top_o['Difference']), color='red')
    plt.xticks(rotation=45, ha='right')
    plt.title("Top Overvalued Players")
    plt.ylabel("Abs Difference (Cr)")
    
    plt.subplot(1, 3, 3)
    plt.scatter(df['Price'], df['Predicted Price'], alpha=0.6)
    max_val = max(df['Price'].max(), df['Predicted Price'].max())
    plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.5)
    plt.title("Actual vs Predicted Price")
    plt.xlabel("Actual Price (Cr)")
    plt.ylabel("Predicted Price (Cr)")
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(2)
    print("Close the plot window to continue...")
    plt.show()

# ==========================================
# PART 4 & 5: STRUCTURE & USER FLOW
# ==========================================
def main():
    print("========================================")
    print("   IPL Analytics Complete Dashboard")
    print("========================================")
    
    batting_data, bowling_data, auction_data = load_data()
    if batting_data is None:
        return
        
    while True:
        print("\nWhat would you like to do?")
        print("1 -> Match Simulation")
        print("2 -> Auction Analysis")
        print("3 -> Both")
        print("q -> Quit")
        
        choice = input("Enter choice (1/2/3/q): ").strip().lower()
        
        if choice == 'q':
            print("Exiting...")
            break
            
        if choice in ['1', '3']:
            print("\n--- Match Simulation Setup ---")
            t1 = input("Enter Team 1 (e.g., CSK, MI, RCB): ").strip().upper()
            t2 = input("Enter Team 2 (e.g., MI, DC, KKR): ").strip().upper()
            
            try:
                n_sims = int(input("Number of simulations (e.g., 100): ").strip())
                rand_f = float(input("Randomness level (0.5 to 1.5): ").strip())
            except ValueError:
                print("Invalid input for numbers. Using defaults (100 sims, 1.0 rand).")
                n_sims, rand_f = 100, 1.0
                
            simulate_match(t1, t2, n_sims, rand_f, batting_data, bowling_data)
            
        if choice in ['2', '3']:
            run_auction_analysis(auction_data)
            
        if choice not in ['1', '2', '3', 'q']:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
