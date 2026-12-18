import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report, average_precision_score
)

from data import load_data, clean_data

project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "telco_churn.csv"

df = clean_data(load_data(data_path))
y = (df["Churn"] == "Yes").astype(int).values
feature_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
X = df[feature_cols].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])
pipe.fit(X_train, y_train)

probs = pipe.predict_proba(X_test)[:, 1]

for threshold in [0.5, 0.35]:
    preds = (probs >= threshold).astype(int)
    print(f"Threshold = {threshold}")
    print(f"Confusion matrix [TN, FP; FN, TP]:")
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, digits=3, zero_division=0))

print(f"PR-AUC (Average Precision): {average_precision_score(y_test, probs):.3f}")