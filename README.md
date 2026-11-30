# 🏏 IPL Match Analytics & 2025 Auction Valuation

An end-to-end cricket analytics and machine learning portfolio project built on multi-season IPL data (2020–2025), featuring an interactive Streamlit dashboard for **Optimal Fantasy XI Selection**, **Monte Carlo Match Simulation**, and **IPL 2025 Auction Price Valuation**.

---

## Key Capabilities

1. **Canonical Player Identity & Data Pipeline (`utils/helpers.py`, `data_loader.py`, `preprocessing.py`)**
   - Unifies player names across disparate formats (Initial + Surname like `V Kohli`, `JJ Bumrah`, `CV Varun` vs. Full Names like `Virat Kohli`, `Jasprit Bumrah`, `Varun Chakaravarthy`), strips `(wk)`/`(c)` role tags, and fixes team/categorical inconsistencies (`PBSK` → `PBKS`, trailing whitespace).
   - Backfills missing 2025 fantasy scores in `KKR_Batting.csv` directly from match batting & strike-rate rules.
   - Achieves **100%** match rate on 2025 batting/bowling order tables, **93.5%** historical match rate across 2025 players, and **80.6%** (183/227 → 177 unique) match rate on sold IPL 2025 auction players.

2. **Optimal Fantasy XI Selector (`feature_engineering.py`, `scoring_model.py`, `team_selection.py`)**
   - Combines 2025 match-by-match fantasy form, bounded consistency index, and pre-2025 (2020–2024) historical performance on a normalized `[0, 100]` scale.
   - Applies contextual filtering (top-order batters vs. powerplay bowlers), enforces role balance (1 Wicketkeeper + configurable Batters/Bowlers/Allrounders/Flex), guarantees at least 4 players per franchise, and assigns Captain (`2x`) and Vice-Captain (`1.5x`) multipliers.

3. **Monte Carlo Match Simulator (`simulation.py`)**
   - Supports two selectable simulation engines:
     - **SR Model:** Empirical 2025 innings sampling with configurable dispersion (`rand_factor`).
     - **RPB Model:** Parametric runs-per-ball simulation blending 2025 form (70%) and 2020–2024 historical rates (30%).
   - Outputs win probabilities, average projected team scores, and full batting/bowling scorecards.

4. **Leak-Free IPL 2025 Auction Valuation (`prepare_auction_dataset.py`, `train_regression_model.py`, `analyze_auction_values.py`)**
   - Engineers pre-auction features strictly from `2020–2024` seasons (60% 2024 form + 40% 2020–2023 track record) to prevent temporal leakage.
   - Evaluates `Ridge(alpha=10)`, `LinearRegression`, and `RandomForestRegressor` inside leak-free `sklearn.pipeline.Pipeline`s using 5-fold cross-validation (`CV R² = 0.5089` for Ridge) and an 80/20 held-out test split.
   - Classifies **Undervalued** vs. **Overvalued** players and exports valuation charts and CSVs.

---

## Project Structure

```text
IPL_analysis/
├── main.py                       # Entry point launching the Streamlit app
├── streamlit_app.py              # Interactive 3-page Streamlit dashboard
├── data_loader.py                # Unified CSV loader & normalizer
├── preprocessing.py              # Numeric standardization & score backfilling
├── feature_engineering.py        # Fantasy, consistency & historical (2020-2024) features
├── scoring_model.py              # Min-max scaled weighted scoring
├── team_selection.py             # Contextual filtering, role balance & team min constraints
├── simulation.py                 # Monte Carlo T20 match simulator (SR & RPB models)
├── prepare_auction_dataset.py    # Pre-auction feature engineering & name matching
├── train_regression_model.py     # Leak-free CV & test model benchmarking
├── analyze_auction_values.py     # Undervalued/overvalued analysis & chart generation
├── utils/
│   └── helpers.py                # Canonical name aliases, fuzzy matcher & team normalizer
├── tests/
│   └── test_pipeline.py          # End-to-end pytest suite
├── Data/                         # Raw & processed IPL CSVs and generated charts
├── archive/                      # Legacy monolithic scripts preserved for reference
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate auction features & valuation analysis
python prepare_auction_dataset.py
python analyze_auction_values.py

# 3. Run unit tests
pytest tests/test_pipeline.py -v

# 4. Launch the dashboard
python main.py
```
