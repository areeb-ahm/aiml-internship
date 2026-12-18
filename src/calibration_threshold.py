import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix

from data import load_data, clean_data

project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "telco_churn.csv"

df = clean_data(load_data(data_path))
y = (df["Churn"] == "Yes").astype(int).values
X = df.drop(columns=["customerID", "Churn"])

numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
categorical_cols = [c for c in X.columns if c not in numeric_cols]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

pipe = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipe.fit(X_train, y_train)
probs = pipe.predict_proba(X_test)[:, 1]

prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10)
brier = brier_score_loss(y_test, probs)
print(f"Brier score (lower is better): {brier:.3f}")

plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives (actual churn)")
plt.title("Calibration Curve")
plt.legend()
plt.tight_layout()
out_plot = project_root / "docs" / "calibration_curve.png"
plt.show()

FN_COST = 100
FP_COST = 10

print("\nThreshold | FP | FN | Total Cost")
best_thresh, best_cost = 0.5, float("inf")
for t in np.arange(0.05, 0.96, 0.05):
    preds = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    cost = fn * FN_COST + fp * FP_COST
    if cost < best_cost:
        best_cost = cost
        best_thresh = t
    print(f"{t:9.2f} | {fp:3d} | {fn:3d} | {cost:10d}")

print(f"\nBest threshold: {best_thresh:.2f} (Total cost: {best_cost})")