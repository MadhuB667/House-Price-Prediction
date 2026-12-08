# House Price Prediction — Regression Model

## Objective
Build, compare and evaluate regression models on a public tabular housing dataset.

## Dataset
The California Housing dataset, retrieved through `sklearn.datasets.fetch_california_housing`. The target is median house value in units of $100,000. It is a benchmark dataset, not live property listing data.

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib.

## Run locally
```bash
python -m pip install -r requirements.txt
python house_price_prediction.py
```
On first run, scikit-learn may download the dataset. An internet connection is required for that first download.

## Methodology
1. Inspect dataset dimensions, features and missing values.
2. Split into training and test sets (80/20).
3. Use median imputation and scaling where appropriate in Scikit-learn pipelines.
4. Compare Linear Regression baseline, Ridge Regression and Random Forest using five-fold cross-validation.
5. Evaluate the held-out test set with RMSE, MAE and R-squared.
6. Save actual-vs-predicted and feature-importance charts.

## Outputs
- `outputs/model_metrics.csv`
- `outputs/actual_vs_predicted.png`
- `outputs/feature_importance.png`
- `outputs/feature_importance.csv`

## Limitations
The dataset is historical and geographically specific. The target is capped in the source dataset, so high-value properties may be underrepresented. Model scores are benchmark results and should not be treated as a quote for a real property. Feature importance indicates predictive association, not causation.
