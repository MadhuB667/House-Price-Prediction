"""
House Price Prediction Regression Model
Uses the public California Housing dataset bundled by scikit-learn.
Run: python house_price_prediction.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

def main():
    print("Loading California Housing public dataset...")
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target  # Target is median house value in units of $100,000.
    print("Dataset shape:", X.shape)
    print("Features:", list(X.columns))
    print("\nMissing values:\n", X.isnull().sum())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression (baseline)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "Ridge Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=120, random_state=42, n_jobs=-1, min_samples_leaf=2
            ))
        ])
    }

    results = []
    fitted = {}
    for name, model in models.items():
        cv_rmse = -cross_val_score(
            model, X_train, y_train, cv=5,
            scoring="neg_root_mean_squared_error", n_jobs=-1
        ).mean()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        results.append({"Model": name, "CV RMSE": cv_rmse, "Test RMSE": rmse,
                        "Test MAE": mae, "Test R-squared": r2})
        fitted[name] = model

    metrics = pd.DataFrame(results).sort_values("Test RMSE")
    print("\nMODEL EVALUATION (target units are $100,000)")
    print(metrics.to_string(index=False))
    metrics.to_csv(OUT / "model_metrics.csv", index=False)

    best_name = metrics.iloc[0]["Model"]
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test)
    print(f"\nBest model by test RMSE: {best_name}")

    # Actual vs predicted
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_pred, alpha=0.35)
    low = min(y_test.min(), best_pred.min())
    high = max(y_test.max(), best_pred.max())
    plt.plot([low, high], [low, high], "r--", label="Ideal prediction")
    plt.xlabel("Actual median house value ($100,000 units)")
    plt.ylabel("Predicted median house value ($100,000 units)")
    plt.title(f"Actual vs Predicted — {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "actual_vs_predicted.png", dpi=300)
    plt.close()

    # Feature importance: model coefficients for linear models, impurity importance for forest.
    estimator = best_model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
        importance_label = "Random Forest Feature Importance"
    else:
        importance = np.abs(estimator.coef_)
        importance_label = "Absolute Regression Coefficients (standardized features)"
    importance_df = pd.DataFrame({
        "Feature": X.columns, "Importance": importance
    }).sort_values("Importance", ascending=False)
    importance_df.to_csv(OUT / "feature_importance.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.barh(importance_df["Feature"][::-1], importance_df["Importance"][::-1])
    plt.xlabel("Importance")
    plt.title(importance_label)
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=300)
    plt.close()

    print("\nSaved outputs:")
    print("- outputs/model_metrics.csv")
    print("- outputs/actual_vs_predicted.png")
    print("- outputs/feature_importance.png")
    print("- outputs/feature_importance.csv")
    print("\nNote: California Housing is a public benchmark dataset. Its target is median house value in units of $100,000, not an individual property's live market price.")

if __name__ == "__main__":
    main()
