import optuna
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score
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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def objective(trial):
    C = trial.suggest_float("C", 0.01, 10.0, log=True)
    class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", LogisticRegression(C=C, class_weight=class_weight, max_iter=1000)),
    ])

    scores = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision")
    return scores.mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)

print("Best PR-AUC:", round(study.best_value, 3))
print("Best params:", study.best_params)