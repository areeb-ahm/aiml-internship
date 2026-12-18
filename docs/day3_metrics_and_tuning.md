# Day 3 — Metrics, Pipelines, and Optuna Tuning

## Pipeline Comparison (Stratified 5-Fold CV)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Normal LogReg | 0.805 ± 0.011 | 0.658 ± 0.021 | 0.553 ± 0.031 | 0.601 ± 0.027 | 0.845 ± 0.013 | 0.657 ± 0.026 |
| Balanced LogReg | 0.746 ± 0.005 | 0.513 ± 0.007 | 0.802 ± 0.016 | 0.626 ± 0.009 | 0.845 ± 0.013 | 0.655 ± 0.028 |

## Optuna Tuning
- 50 trials, maximizing PR-AUC (Average Precision) inside Stratified 5-fold CV.
- Best PR-AUC: **0.657**
- Best params: `C ≈ 1.96`, `class_weight=None`
- Note: `C` is inverse regularization (`alpha = 1/C` in newer sklearn).
- Result: tuning gave almost no gain → linear model is near its ceiling; Day 4 tree ensembles expected to improve.

## Metric Choice (One Paragraph)
For churn, the positive class (`Churn=Yes`) is 26.5% of customers. Accuracy is misleading because a Dummy model that predicts "No" for everyone already gets ~73.5% accuracy while catching zero churners. The business cost of a **false negative** (missing a churner who then leaves) is much higher than a **false positive** (sending a retention offer to someone who would have stayed). Therefore I use **PR-AUC / Average Precision** as the primary metric because it focuses on the positive class under class imbalance. As a secondary operational metric, I use **Recall** at a chosen threshold, and I select the threshold from a cost matrix rather than default 0.5.

## Calibration and Threshold (Day 3 Lab 4)
- Brier score: **0.138** (lower is better)
- Calibration curve saved at `docs/calibration_curve.png`
- Cost assumption: FN (missed churner) = $100, FP (wasted offer) = $10
- Cost-optimal threshold from sweep: **0.05** (Total cost 7,050; FP=655, FN=5)
- At default 0.50: Total cost 17,590 (FP=109, FN=165)
- Practical note: 0.05 creates many false alarms; business capacity may justify a higher threshold (e.g., 0.15–0.20).