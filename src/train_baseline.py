import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from data import load_data, clean_data
from logistic_regression import MyLogisticRegression

project_root = Path(__file__).resolve().parent.parent
data_path = project_root / "data" / "telco_churn.csv"

df = clean_data(load_data(data_path))
y = (df["Churn"] == "Yes").astype(int).values
feature_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
X = df[feature_cols].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()

X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

scratch = MyLogisticRegression(learning_rate=0.1, epochs=1000)
scratch.fit(X_train_s, y_train)
scratch_acc = accuracy_score(y_test, scratch.predict(X_test_s))
print(f"Scratch MyLogisticRegression accuracy: {scratch_acc:.3f}\n")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "LogReg": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))]),
    "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "KNN": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=5))]),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
}

scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
rows = []

for name, model in models.items():
    res = cross_validate(model, X, y, cv=cv, scoring=scoring)
    row = {"Model": name}
    for m in scoring:
        row[m] = f"{res[f'test_{m}'].mean():.3f} +/- {res[f'test_{m}'].std():.3f}"
    rows.append(row)

results = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
print("=== Baseline 5-fold CV ===")
print(results.to_string(index=False))

# 3. Leakage demo: add target into features (cheating)
rng = np.random.default_rng(42)
leaky_feature = y * 0.95 + rng.normal(0, 0.05, size=len(y))
X_leaky = np.column_stack([X, leaky_feature])

leaky_res = cross_validate(
    LogisticRegression(max_iter=1000), X_leaky, y, cv=cv, scoring="accuracy"
)
print(f"\nLeaky LogReg CV accuracy: {leaky_res['test_score'].mean():.3f} +/- {leaky_res['test_score'].std():.3f}")