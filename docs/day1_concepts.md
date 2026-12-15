# MCAR vs MNAR vs structural missing
MCAR - missing values depend on nothing, row drop due to server glitch
MNAR - missing values depend on missing values, high salary employess didnt share salaries
structural missing - column explaining the missing values, tenure=0 means customer is new, which means totalcharges value is 0

# Target leakage (with 1 example)
any feature or column which is not there during the prediction time
time_since_cancellation 

# Train/serve skew (with 1 example)
During training TotalCharges was a string with blank spaces, but at serving time the API sends float values or None, causing type mismatch and wrong predictions.

"Prediction time is when the new customer walks in; test just exposes the leak." — Exactly right.

Your example is right, just mind the quotes: training had "35" (string/text), live app sends 35 (number/int) — or vice versa. That type mismatch is the skew.

