import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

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

# -----------------------------------------------------------------------------
# PAGE CONFIG & DESIGN SYSTEM
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="IPL Telemetry & Auction Valuation",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palette: Deep Slate (#0B0F17 / #111827) + Singular Emerald Accent (#10B981)
# Semantic Rose (#F43F5E) reserved strictly for negative delta / overvaluation.
EMERALD = "#10B981"
ROSE = "#F43F5E"
SLATE_BG = "#0B0F17"
SLATE_CARD = "#111827"
SLATE_BORDER = "#1E293B"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {TEXT_PRIMARY};
    }}

    .stApp {{
        background-color: {SLATE_BG};
    }}

    /* Tighten main container & top padding */
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }}

    /* Sidebar polish */
    section[data-testid="stSidebar"] {{
        background-color: {SLATE_CARD};
        border-right: 1px solid {SLATE_BORDER};
    }}

    /* Editorial Header Banner */
    .hero-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 1.25rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid {SLATE_BORDER};
    }}
    .hero-eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {EMERALD};
        margin-bottom: 0.35rem;
    }}
    .hero-title {{
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: {TEXT_PRIMARY};
        margin: 0;
        line-height: 1.15;
    }}
    .hero-subtitle {{
        font-size: 0.92rem;
        color: {TEXT_SECONDARY};
        margin-top: 0.35rem;
    }}

    /* KPI Telemetry Cards */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        margin-bottom: 1.5rem;
    }}
    @media (max-width: 900px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .kpi-card {{
        background-color: {SLATE_CARD};
        border: 1px solid {SLATE_BORDER};
        border-radius: 10px;
        padding: 1rem 1.15rem;
    }}
    .kpi-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {TEXT_SECONDARY};
        margin-bottom: 0.45rem;
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.55rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: {TEXT_PRIMARY};
        line-height: 1.2;
    }}
    .kpi-value.accent {{ color: {EMERALD}; }}
    .kpi-value.danger {{ color: {ROSE}; }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: {TEXT_SECONDARY};
        margin-top: 0.3rem;
    }}

    /* Section Panel */
    .section-title {{
        font-size: 0.95rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: {TEXT_PRIMARY};
        margin-bottom: 0.75rem;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid {SLATE_BORDER};
    }}

    /* Win Probability Gauge */
    .prob-bar-wrap {{
        background-color: {SLATE_CARD};
        border: 1px solid {SLATE_BORDER};
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.25rem;
    }}
    .prob-labels {{
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }}
    .prob-track {{
        width: 100%;
        height: 10px;
        background-color: {SLATE_BORDER};
        border-radius: 999px;
        overflow: hidden;
        display: flex;
    }}

    /* Buttons & Inputs consistent 8px radius */
    .stButton > button, .stDownloadButton > button {{
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid {EMERALD};
        background-color: {EMERALD};
        color: #052E16;
        transition: transform 0.1s ease, opacity 0.15s ease;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        opacity: 0.92;
        color: #052E16;
    }}
    .stButton > button:active, .stDownloadButton > button:active {{
        transform: translateY(1px);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_altair(chart):
    """Applies unified dark-slate styling to every Altair chart."""
    return (
        chart.configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            gridColor="#1E293B",
            domainColor="#334155",
            tickColor="#334155",
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_SECONDARY,
            labelFont="JetBrains Mono",
            titleFont="Plus Jakarta Sans",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_PRIMARY,
            labelFont="Plus Jakarta Sans",
            titleFont="Plus Jakarta Sans",
        )
        .configure_title(
            color=TEXT_PRIMARY,
            font="Plus Jakarta Sans",
            fontSize=14,
            anchor="start",
        )
    )


def render_kpi_strip(items):
    """Renders a 4-column KPI telemetry strip."""
    cards_html = ""
    for label, value, sub, tone in items:
        tone_cls = f" {tone}" if tone in ("accent", "danger") else ""
        cards_html += (
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value{tone_cls}">{value}</div>'
            f'<div class="kpi-sub">{sub}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# DATA INITIALIZATION
# -----------------------------------------------------------------------------
if "data" not in st.session_state:
    st.session_state["data"] = load_all_data()

data = st.session_state["data"]
if data is None:
    st.error("Failed to load data. Please check your CSV files in the Data/ folder.")
    st.stop()

if "fantasy_scores_2025" not in st.session_state:
    st.session_state["fantasy_scores_2025"] = compute_fantasy_scores(
        data["batting_2025"],
        data["bowling_2025"],
        data["dismissals_data"],
        data["batting_order_df"],
        data["bowling_order_df"],
    )
    st.session_state["consistency_summary"] = calculate_consistency(
        data["batting_2025"], data["bowling_2025"]
    )
    st.session_state["historical_features"] = calculate_historical_scores(
        data["batting_data"],
        data["bowling_data"],
        data["fielding_data"],
        data["dismissals_data"],
        data["partnership_runs_data"],
    )

fantasy_scores_2025 = st.session_state["fantasy_scores_2025"]
consistency_summary = st.session_state["consistency_summary"]
historical_features = st.session_state["historical_features"]

weights_default = {"fantasy": 0.5, "consistency": 0.2, "historical": 0.3}
combined_all_players = combine_scores(
    fantasy_scores_2025, consistency_summary, historical_features, weights_default
)

# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div style="font-family:JetBrains Mono,monospace;font-size:0.75rem;'
        f'letter-spacing:0.12em;color:{EMERALD};margin-bottom:0.25rem;">IPL TELEMETRY // 2025</div>'
        f'<div style="font-size:1.1rem;font-weight:700;margin-bottom:1rem;">Analytics Engine</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Workspace",
        ["Fantasy XI Selector", "Match Simulation", "Auction Valuation"],
        label_visibility="collapsed",
    )
    st.markdown("---")


# =============================================================================
# PAGE 1: FANTASY XI SELECTOR
# =============================================================================
if page == "Fantasy XI Selector":
    st.markdown(
        '<div class="hero-header"><div>'
        '<div class="hero-eyebrow">Module 01 // Lineup Optimization</div>'
        '<h1 class="hero-title">Optimal Fantasy XI Selector</h1>'
        '<div class="hero-subtitle">Balances 2025 match form, bounded consistency, and 2020–2024 historical baselines under role and franchise constraints.</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("##### Match Context")
        teams_list = sorted(fantasy_scores_2025["team"].dropna().unique())
        user_team1 = st.selectbox(
            "Team 1",
            teams_list,
            index=teams_list.index("MI") if "MI" in teams_list else 0,
        )
        user_team2 = st.selectbox(
            "Team 2",
            teams_list,
            index=teams_list.index("CSK") if "CSK" in teams_list else 1,
        )

        st.markdown("##### Strategy Profile")
        team_type = st.selectbox(
            "Scoring Weights",
            ["Balanced (Default)", "High Scorers", "Consistent Performers"],
        )
        if team_type == "High Scorers":
            weights = {"fantasy": 0.7, "consistency": 0.1, "historical": 0.2}
        elif team_type == "Consistent Performers":
            weights = {"fantasy": 0.3, "consistency": 0.5, "historical": 0.2}
        else:
            weights = {"fantasy": 0.5, "consistency": 0.2, "historical": 0.3}

        st.markdown("##### Role Allocation (+1 WK Fixed)")
        num_batters = st.number_input("Batters", min_value=1, max_value=6, value=4)
        num_bowlers = st.number_input("Bowlers", min_value=1, max_value=6, value=3)
        num_allrounders = st.number_input("Allrounders", min_value=1, max_value=4, value=2)
        num_flex = st.number_input("Flex Players", min_value=0, max_value=3, value=1)

        role_requirements = {
            "Batter": num_batters,
            "Bowler": num_bowlers,
            "Allrounder": num_allrounders,
            "Flex": num_flex,
        }

    if user_team1 == user_team2:
        st.warning("Select two different franchises to build a head-to-head Fantasy XI.")
    else:
        relevant_players = fantasy_scores_2025[
            fantasy_scores_2025["team"].isin([user_team1, user_team2])
        ]
        combined_player_scores = combine_scores(
            relevant_players, consistency_summary, historical_features, weights
        )
        filtered_pool = filter_contextual_players(combined_player_scores)
        team_11 = select_diverse_team(filtered_pool, role_requirements)
        final_fantasy_xi = enforce_team_mins(
            team_11, filtered_pool, user_team1, user_team2
        )

        roles_needed = ["Batter", "Bowler", "Allrounder", "Wicketkeeper"]
        if not all(
            any(
                (final_fantasy_xi["Role"] == r)
                & (final_fantasy_xi["team"].isin([user_team1, user_team2]))
            )
            for r in roles_needed
        ):
            st.error("Could not balance all 4 required roles. Try adjusting the role counts.")
        else:
            final_fantasy_xi = final_fantasy_xi.sort_values(
                by="combined_score", ascending=False
            ).reset_index(drop=True)
            final_fantasy_xi["Multiplier"] = 1.0
            final_fantasy_xi.at[0, "Multiplier"] = 2.0
            final_fantasy_xi.at[1, "Multiplier"] = 1.5
            final_fantasy_xi["final_score"] = (
                final_fantasy_xi["combined_score"] * final_fantasy_xi["Multiplier"]
            ).round(2)

            display_xi = final_fantasy_xi.copy()
            display_xi["Player"] = display_xi["Player"].str.title()
            display_xi["Tag"] = np.where(
                display_xi["Multiplier"] == 2.0,
                "C (2.0x)",
                np.where(display_xi["Multiplier"] == 1.5, "VC (1.5x)", "XI"),
            )

            t1_count = int((display_xi["team"] == user_team1).sum())
            t2_count = int((display_xi["team"] == user_team2).sum())
            total_score = display_xi["final_score"].sum()

            render_kpi_strip(
                [
                    ("Projected XI Score", f"{total_score:.1f}", f"{user_team1} vs {user_team2}", "accent"),
                    ("Captain (2.0x)", display_xi.loc[0, "Player"], f"{display_xi.loc[0, 'team']} · {display_xi.loc[0, 'Role']}", ""),
                    ("Vice-Captain (1.5x)", display_xi.loc[1, "Player"], f"{display_xi.loc[1, 'team']} · {display_xi.loc[1, 'Role']}", ""),
                    ("Squad Balance", f"{t1_count} : {t2_count}", f"{user_team1} vs {user_team2} (min 4 each)", ""),
                ]
            )

            col_left, col_right = st.columns([1.05, 1.15], gap="large")

            with col_left:
                st.markdown('<div class="section-title">Player Impact Ranking</div>', unsafe_allow_html=True)
                bar_chart = (
                    alt.Chart(display_xi)
                    .mark_bar(cornerRadiusEnd=4, height=20)
                    .encode(
                        x=alt.X("final_score:Q", title="Projected Fantasy Score"),
                        y=alt.Y("Player:N", sort="-x", title=None),
                        color=alt.Color(
                            "team:N",
                            scale=alt.Scale(
                                domain=[user_team1, user_team2],
                                range=[EMERALD, "#38BDF8"],
                            ),
                            legend=alt.Legend(title="Franchise", orient="top"),
                        ),
                        tooltip=[
                            alt.Tooltip("Player:N"),
                            alt.Tooltip("team:N", title="Team"),
                            alt.Tooltip("Role:N"),
                            alt.Tooltip("Tag:N", title="Role Tag"),
                            alt.Tooltip("final_score:Q", title="Score", format=".2f"),
                        ],
                    )
                    .properties(height=420)
                )
                st.altair_chart(_style_altair(bar_chart), use_container_width=True)

            with col_right:
                st.markdown('<div class="section-title">Selected Playing XI Roster</div>', unsafe_allow_html=True)
                st.dataframe(
                    display_xi[
                        ["Tag", "Player", "team", "Role", "batting_order", "bowling_order", "final_score"]
                    ].rename(
                        columns={
                            "team": "Team",
                            "batting_order": "Bat Pos",
                            "bowling_order": "Phase",
                            "final_score": "Score",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                    height=370,
                )
                csv = display_xi.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export Fantasy XI (CSV)",
                    csv,
                    file_name=f"fantasy_xi_{user_team1}_vs_{user_team2}.csv",
                    mime="text/csv",
                )


# =============================================================================
# PAGE 2: MATCH SIMULATION
# =============================================================================
elif page == "Match Simulation":
    st.markdown(
        '<div class="hero-header"><div>'
        '<div class="hero-eyebrow">Module 02 // Stochastic T20 Engine</div>'
        '<h1 class="hero-title">Monte Carlo Match Simulator</h1>'
        '<div class="hero-subtitle">Simulates N full innings chases using empirical 2025 distributions (SR) or historical-blended runs-per-ball (RPB).</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    teams_list = sorted(combined_all_players["team"].dropna().unique())
    c_sel1, c_sel2, c_sel3, c_sel4, c_sel5 = st.columns([1.1, 1.1, 1.2, 1.0, 1.1])
    with c_sel1:
        sim_team1 = st.selectbox(
            "Team 1 (Bats First)",
            teams_list,
            index=teams_list.index("MI") if "MI" in teams_list else 0,
        )
    with c_sel2:
        sim_team2 = st.selectbox(
            "Team 2 (Chases)",
            teams_list,
            index=teams_list.index("CSK") if "CSK" in teams_list else 1,
        )
    with c_sel3:
        model_selection = st.selectbox("Engine", ["SR Model", "RPB Model"])
    with c_sel4:
        n_sims = st.slider("Simulations", min_value=100, max_value=1000, value=500, step=100)
    with c_sel5:
        rand_factor = st.slider("Variance", min_value=0.5, max_value=1.5, value=1.0, step=0.1)

    model_type = "SR" if model_selection == "SR Model" else "RPB"

    if sim_team1 == sim_team2:
        st.warning("Please select two different franchises to simulate.")
    else:
        if st.button("Run Monte Carlo Simulation"):
            role_reqs = {"Batter": 4, "Bowler": 3, "Allrounder": 3, "Flex": 1}
            t1_pool = filter_contextual_players(
                combined_all_players[combined_all_players["team"] == sim_team1]
            )
            t2_pool = filter_contextual_players(
                combined_all_players[combined_all_players["team"] == sim_team2]
            )
            team1_df = select_diverse_team(t1_pool, role_reqs)
            team2_df = select_diverse_team(t2_pool, role_reqs)

            with st.spinner(f"Simulating {n_sims} matches ({model_selection})..."):
                results = simulate_match(
                    team1_df,
                    team2_df,
                    data,
                    n_sims,
                    model_type=model_type,
                    rand_factor=rand_factor,
                )

            p1 = results["team1_win_prob"]
            p2 = results["team2_win_prob"]

            render_kpi_strip(
                [
                    (f"{sim_team1} Win Prob", f"{p1:.1f}%", f"{n_sims} iterations ({model_type})", "accent" if p1 >= p2 else ""),
                    (f"{sim_team2} Win Prob", f"{p2:.1f}%", f"Tie rate: {results['tie_prob']:.1f}%", "accent" if p2 > p1 else ""),
                    (f"{sim_team1} Avg Score", f"{results['avg_team1_score']}", "1st Innings expected total", ""),
                    (f"{sim_team2} Avg Score", f"{results['avg_team2_score']}", "2nd Innings chase average", ""),
                ]
            )

            st.markdown(
                f"""
                <div class="prob-bar-wrap">
                    <div class="prob-labels">
                        <span style="color:{EMERALD};">{sim_team1} {p1:.1f}%</span>
                        <span style="color:{TEXT_SECONDARY};">WIN PROBABILITY SPLIT</span>
                        <span style="color:#38BDF8;">{sim_team2} {p2:.1f}%</span>
                    </div>
                    <div class="prob-track">
                        <div style="width:{p1}%;background:{EMERALD};height:100%;"></div>
                        <div style="width:{p2}%;background:#38BDF8;height:100%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            sample = results["sample_match"]
            st.markdown(
                f'<div class="section-title">Sample Match Scorecard — '
                f'{sim_team1} {sample["team1_score"]}/{sample["team1_wickets"]} vs '
                f'{sim_team2} {sample["team2_score"]}/{sample["team2_wickets"]}</div>',
                unsafe_allow_html=True,
            )

            tab1, tab2 = st.tabs([f"1st Innings · {sim_team1}", f"2nd Innings · {sim_team2}"])
            with tab1:
                c_b1, c_bw1 = st.columns(2, gap="large")
                with c_b1:
                    st.caption(f"{sim_team1} Batting")
                    df_b1 = pd.DataFrame(sample["team1_batting"])
                    if not df_b1.empty:
                        df_b1["Player"] = df_b1["Player"].str.title()
                    st.dataframe(df_b1, use_container_width=True, hide_index=True)
                with c_bw1:
                    st.caption(f"{sim_team2} Bowling")
                    df_bw2 = pd.DataFrame(sample["team2_bowling"])
                    if not df_bw2.empty:
                        df_bw2["Player"] = df_bw2["Player"].str.title()
                    st.dataframe(df_bw2, use_container_width=True, hide_index=True)

            with tab2:
                c_b2, c_bw2 = st.columns(2, gap="large")
                with c_b2:
                    st.caption(f"{sim_team2} Batting")
                    df_b2 = pd.DataFrame(sample["team2_batting"])
                    if not df_b2.empty:
                        df_b2["Player"] = df_b2["Player"].str.title()
                    st.dataframe(df_b2, use_container_width=True, hide_index=True)
                with c_bw2:
                    st.caption(f"{sim_team1} Bowling")
                    df_bw1 = pd.DataFrame(sample["team1_bowling"])
                    if not df_bw1.empty:
                        df_bw1["Player"] = df_bw1["Player"].str.title()
                    st.dataframe(df_bw1, use_container_width=True, hide_index=True)


# =============================================================================
# PAGE 3: AUCTION VALUATION
# =============================================================================
elif page == "Auction Valuation":
    st.markdown(
        '<div class="hero-header"><div>'
        '<div class="hero-eyebrow">Module 03 // ML Fair-Value Modeling</div>'
        '<h1 class="hero-title">IPL 2025 Auction Valuation</h1>'
        '<div class="hero-subtitle">Trained strictly on pre-auction 2020–2024 performance inside leak-free CV pipelines to benchmark fair auction value.</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    try:
        cleaned_df = pd.read_csv("Data/cleaned_auction_dataset.csv")
        auction_df = pd.read_csv("Data/auction_analysis.csv")
    except FileNotFoundError:
        st.error("Auction datasets not found. Run `prepare_auction_dataset.py` and `analyze_auction_values.py` first.")
        st.stop()

    best_name, results_df, _ = build_and_evaluate_models(cleaned_df)
    best_row = results_df.iloc[0]

    with st.sidebar:
        st.markdown("##### Valuation Filters")
        roles_avail = sorted(auction_df["Role"].dropna().unique())
        role_filter = st.multiselect("Player Role", options=roles_avail, default=roles_avail)

    filtered_auc = auction_df[auction_df["Role"].isin(role_filter)].copy()
    avg_under = filtered_auc[filtered_auc["Difference"] > 0]["Difference"].mean()
    avg_over = abs(filtered_auc[filtered_auc["Difference"] < 0]["Difference"]).mean()

    render_kpi_strip(
        [
            ("Selected Model", best_name, f"5-Fold CV R²: {best_row['CV_R2']:.4f}", "accent"),
            ("Matched Sold Pool", f"{len(filtered_auc)}", f"out of {len(auction_df)} total modeled", ""),
            ("Avg Undervaluation", f"+{avg_under:.2f} Cr" if pd.notna(avg_under) else "N/A", "Predicted > Actual price", "accent"),
            ("Avg Overvaluation", f"-{avg_over:.2f} Cr" if pd.notna(avg_over) else "N/A", "Actual > Predicted price", "danger"),
        ]
    )

    # Scatter + Model Benchmark side by side
    col_scat, col_bench = st.columns([1.35, 1.0], gap="large")

    with col_scat:
        st.markdown('<div class="section-title">Predicted vs. Actual Auction Price (Cr)</div>', unsafe_allow_html=True)
        max_p = float(max(filtered_auc["Actual Price"].max(), filtered_auc["Predicted Price"].max(), 1.0))
        diag_df = pd.DataFrame({"x": [0, max_p], "y": [0, max_p]})

        diag_line = (
            alt.Chart(diag_df)
            .mark_line(strokeDash=[5, 5], color=TEXT_SECONDARY, opacity=0.6)
            .encode(x="x:Q", y="y:Q")
        )
        points = (
            alt.Chart(filtered_auc)
            .mark_circle(size=75, opacity=0.82)
            .encode(
                x=alt.X("Actual Price:Q", title="Actual Auction Price (Cr)"),
                y=alt.Y("Predicted Price:Q", title="Model Fair Value (Cr)"),
                color=alt.Color(
                    "Classification:N",
                    scale=alt.Scale(domain=["Undervalued", "Overvalued"], range=[EMERALD, ROSE]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("Player:N"),
                    alt.Tooltip("Role:N"),
                    alt.Tooltip("Actual Price:Q", format=".2f"),
                    alt.Tooltip("Predicted Price:Q", format=".2f"),
                    alt.Tooltip("Difference:Q", format="+.2f"),
                    alt.Tooltip("Value Score:Q", format=".1f"),
                ],
            )
            .interactive()
        )
        st.altair_chart(_style_altair((diag_line + points).properties(height=360)), use_container_width=True)

    with col_bench:
        st.markdown('<div class="section-title">Model Benchmark (5-Fold CV & Held-Out Test)</div>', unsafe_allow_html=True)
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        st.caption(
            "Pre-auction features (2020–2024) are scaled strictly inside `Pipeline` folds to prevent data leakage. "
            "Captaincy premiums and retention slots explain high-price outliers."
        )

    undervalued = (
        filtered_auc[filtered_auc["Difference"] > 0]
        .sort_values(by="Difference", ascending=False)
        .head(10)
    )
    overvalued = (
        filtered_auc[filtered_auc["Difference"] < 0]
        .sort_values(by="Difference", ascending=True)
        .head(10)
        .copy()
    )
    overvalued["AbsDiff"] = overvalued["Difference"].abs()

    c_u, c_o = st.columns(2, gap="large")
    with c_u:
        st.markdown('<div class="section-title">Top 10 Undervalued Players</div>', unsafe_allow_html=True)
        u_chart = (
            alt.Chart(undervalued)
            .mark_bar(cornerRadiusEnd=4, color=EMERALD, height=18)
            .encode(
                x=alt.X("Difference:Q", title="Surplus Value (Cr)"),
                y=alt.Y("Player:N", sort="-x", title=None),
                tooltip=["Player", "Role", "Actual Price", "Predicted Price", "Difference"],
            )
            .properties(height=300)
        )
        st.altair_chart(_style_altair(u_chart), use_container_width=True)

    with c_o:
        st.markdown('<div class="section-title">Top 10 Overvalued Players</div>', unsafe_allow_html=True)
        o_chart = (
            alt.Chart(overvalued)
            .mark_bar(cornerRadiusEnd=4, color=ROSE, height=18)
            .encode(
                x=alt.X("AbsDiff:Q", title="Overpay Gap (Cr)"),
                y=alt.Y("Player:N", sort="-x", title=None),
                tooltip=["Player", "Role", "Actual Price", "Predicted Price", "Difference"],
            )
            .properties(height=300)
        )
        st.altair_chart(_style_altair(o_chart), use_container_width=True)

    st.markdown('<div class="section-title">Complete Valuation Explorer</div>', unsafe_allow_html=True)
    st.dataframe(
        filtered_auc[
            ["Player", "Role", "Actual Price", "Predicted Price", "Value Score", "Difference", "Classification"]
        ].sort_values(by="Value Score", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
