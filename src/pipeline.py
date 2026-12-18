from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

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

pipe_normal = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000)),
])

pipe_balanced = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

for name, pipe in [("Normal LogReg", pipe_normal), ("Balanced LogReg", pipe_balanced)]:
    res = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
    print(f"\n=== {name} ===")
    for m in scoring:
        print(f"{m:18s}: {res[f'test_{m}'].mean():.3f} +/- {res[f'test_{m}'].std():.3f}")