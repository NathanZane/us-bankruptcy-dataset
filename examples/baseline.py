"""Two simple baselines on the US Bankruptcy Dataset.

Fits on the train split and reports ranking quality on validation and test.
Run from the repository root:  python examples/baseline.py

Requires pandas, pyarrow and scikit-learn.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data"
LABEL = "bankrupt_within_12m"
FEATURES = [
    "log_total_assets", "liabilities_to_assets", "cash_to_assets", "working_capital_to_assets",
    "current_ratio", "equity_to_assets", "negative_equity", "net_income_to_assets",
    "operating_margin", "operating_cash_flow_to_assets", "net_loss", "capex_to_assets",
    "revenue_usd", "interest_expense_usd",
]

df = pd.read_parquet(DATA / "company_months.parquet")
X = df[FEATURES].astype("float64")
# Ratios have extreme outliers. Clip to the 1st-99th percentile of the TRAIN rows only.
train = df["split"] == "train"
lo, hi = X[train].quantile(0.01), X[train].quantile(0.99)
X = X.clip(lo, hi, axis=1)
for col in ("revenue_usd", "interest_expense_usd"):
    X[col] = np.log1p(X[col].clip(lower=0))
y = df[LABEL].astype(int)

models = {
    "Logistic regression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    "Gradient boosting": HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=0.05, max_iter=200, random_state=0),
}

print(f"{'model':<22}{'split':<12}{'rows':>8}{'positives':>11}{'ROC AUC':>9}{'avg precision':>15}")
for name, model in models.items():
    model.fit(X[train], y[train])
    for split in ("validation", "test"):
        m = df["split"] == split
        p = model.predict_proba(X[m])[:, 1]
        print(f"{name:<22}{split:<12}{m.sum():>8}{y[m].sum():>11}{roc_auc_score(y[m], p):>9.3f}{average_precision_score(y[m], p):>15.3f}")
print("\nShare of positive rows (what a random ranking scores on average precision):")
for split in ("train", "validation", "test"):
    print(f"  {split:<11}{y[df['split'] == split].mean():.4f}")
