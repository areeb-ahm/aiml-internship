# Daily Log

## Day 1 (15 Dec) — EDA & Data Pipeline
1. Built EDA on Telco Churn (7043 × 21) in `notebooks/01_eda.ipynb`.
2. Fixed `TotalCharges` (`object` → `float64`) with `pd.to_numeric(errors="coerce")` and dropped 11 NaNs (7032 × 21).
3. Found 73%/27% class imbalance; plotted Contract vs Churn; wrote 3 churn hypotheses.
4. Created `src/data.py` (`load_data`, `clean_data` with `pathlib`) and passed `pytest` unit test.
5. Wrote `docs/01_eda_summary.md`; configured `.gitignore` to exclude `data/`.

## Day 2 (17 Dec) — Supervised Learning & Logistic Regression
1. Implemented `MyLogisticRegression` from scratch in NumPy (`src/logistic_regression.py`).
2. Learned sigmoid, vectorized gradient descent, and why `X.T` is needed in `dw`.
3. Debugged `AttributeError` (`weight` vs `weights`) using traceback and verified output `[0 0 1 1]`.
4. Fixed Git tracking of large dataset (`git rm --cached -r data/`).
5. Next: baseline models + stratified 5-fold CV + leakage demo in `src/train_baseline.py`.

- Ran baselines (Dummy/LogReg/DecisionTree/KNN/RF) with Stratified 5-fold CV.
- LogReg best baseline (ROC-AUC 0.812, F1 0.534); Dummy 0.735 acc but 0 recall.
- Proved leakage inflates CV accuracy to 1.000.
- Saved results in docs/day2_baseline_results.md.

## Day 3 — Metrics, Pipelines, Tuning, Calibration
1. Compared Normal vs Balanced LogReg with leak-free ColumnTransformer+Pipeline (ROC-AUC 0.845; balanced recall 0.553→0.802).
2. Tuned LogReg with Optuna 50 trials maximizing PR-AUC; best PR-AUC 0.657 (near linear ceiling).
3. Plotted calibration curve (Brier 0.138) and cost-matrix threshold sweep (FN=$100, FP=$10 → best t=0.05).
4. Wrote metric-choice justification in docs/day3_metrics_and_tuning.md; saved calibration plot.
5. Next: Day 4 — tree ensembles, feature engineering, SHAP explainability.