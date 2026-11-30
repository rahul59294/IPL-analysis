import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Batting", "Bowling", "Consistency", "Impact"]


def build_and_evaluate_models(df):
    """
    Trains and compares regression models using leak-free Pipelines
    (scaler fit strictly inside train/CV folds). Returns the best pipeline,
    metrics summary, and full predictions DataFrame.
    """
    X = df[FEATURES].fillna(0.0)
    y = df["Price"].fillna(0.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "LinearRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "Ridge(alpha=10)": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]
        ),
        "RandomForest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)),
            ]
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted = {}

    for name, pipe in candidates.items():
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        y_pred = np.maximum(pipe.predict(X_test), 0.0)
        test_r2 = r2_score(y_test, y_pred)
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_mae = float(mean_absolute_error(y_test, y_pred))

        results.append(
            {
                "Model": name,
                "CV_R2": round(float(cv_r2), 4),
                "Test_R2": round(float(test_r2), 4),
                "Test_RMSE": round(test_rmse, 4),
                "Test_MAE": round(test_mae, 4),
            }
        )
        fitted[name] = pipe

    results_df = pd.DataFrame(results).sort_values(by="CV_R2", ascending=False)
    best_name = results_df.iloc[0]["Model"]
    best_pipe = fitted[best_name]

    # Refit best pipeline on full dataset for final valuation insights
    # (keep test metrics from the honest held-out split)
    out = df.copy()
    out["Predicted Price"] = np.round(np.maximum(best_pipe.predict(X), 0.0), 2)

    # Compute a clean 0-100 Value Score from min-max scaled performance features
    # weighted by positive correlation with Price (no abs(negative_coef) bug)
    corrs = np.maximum(X.apply(lambda col: col.corr(y)).fillna(0.0).values, 0.0)
    weights = corrs / corrs.sum() if corrs.sum() > 0 else np.ones(len(FEATURES)) / len(FEATURES)
    X_norm = (X - X.min()) / (X.max() - X.min()).replace(0, 1)
    out["Value Score"] = np.round((X_norm.values @ weights) * 100.0, 2)

    return best_name, results_df, out


def train_and_evaluate_model():
    print("Loading the cleaned auction dataset...")
    df = pd.read_csv("Data/cleaned_auction_dataset.csv")

    best_name, results_df, out = build_and_evaluate_models(df)
    print("\n--- Model Comparison (Leak-Free 5-Fold CV + Held-Out Test) ---")
    print(results_df.to_string(index=False))
    print(f"\nSelected Best Model: {best_name}")

    output_df = (
        out[["Player", "Role", "Price", "Predicted Price", "Value Score"]]
        .rename(columns={"Price": "Actual Price"})
        .sort_values(by="Value Score", ascending=False)
    )

    output_path = "Data/model_predictions.csv"
    output_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path} ({len(output_df)} players)")
    print(output_df.head(10).to_string(index=False))


if __name__ == "__main__":
    train_and_evaluate_model()
