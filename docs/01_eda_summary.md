# Telco Churn — Day 1 EDA Summary

## Dataset
- Shape: 7043 rows × 21 columns
- Target: `Churn` (`Yes` / `No`)
- ID column: `customerID` (exclude from features)
- Explicit dtypes in `load_data()`: `customerID` as string, `SeniorCitizen` as int64

## Data Quality
- `TotalCharges` loaded as `object` (string) because of 11 blank spaces.
- Fixed with `pd.to_numeric(..., errors="coerce")`.
- Those 11 rows are structural missing: `tenure = 0` (brand-new customers), so `TotalCharges` was filled with `0`.
- Final shape after cleaning: `7043 × 21` (no missing values left).
- Unit test in `tests/test_data.py` verifies numeric dtype, no NaNs, and `0` fill.

## Class Balance
- `No`: 5163 (73.46%)
- `Yes`: 1869 (26.54%)
- Implication: accuracy is misleading (Dummy gets ~73.5% but catches 0 churners). Use recall, F1, PR-AUC.

## Churn Hypotheses
1. **Tenure:** Newer customers (shorter tenure) are more likely to churn than long-term customers.
2. **Contract:** Month-to-month customers churn more than one-year and two-year contract customers.
3. **MonthlyCharges:** Customers with higher monthly charges are more likely to churn.

## Notes
- Leakage candidate to exclude: `customerID` (unique identifier, no real predictive meaning).
- Train/serve skew risk: `TotalCharges` must arrive as a number (or be coerced) at serving time, not a blank string.