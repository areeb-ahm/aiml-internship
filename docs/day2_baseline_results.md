# Day 2 Baseline Results (Stratified 5-Fold CV)

Scratch MyLogisticRegression (80/20 test split): 0.779 accuracy

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg Precision |
|---|---:|---:|---:|---:|---:|---:|
| LogReg | 0.790 ± 0.014 | 0.650 ± 0.041 | 0.453 ± 0.026 | 0.534 ± 0.029 | 0.812 ± 0.019 | 0.605 ± 0.025 |
| DecisionTree | 0.784 ± 0.010 | 0.659 ± 0.037 | 0.394 ± 0.072 | 0.488 ± 0.053 | 0.806 ± 0.016 | 0.587 ± 0.033 |
| RandomForest | 0.764 ± 0.007 | 0.570 ± 0.018 | 0.450 ± 0.019 | 0.503 ± 0.016 | 0.778 ± 0.009 | 0.561 ± 0.026 |
| KNN | 0.772 ± 0.008 | 0.587 ± 0.020 | 0.478 ± 0.023 | 0.527 ± 0.017 | 0.763 ± 0.009 | 0.516 ± 0.025 |
| Dummy | 0.735 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.265 ± 0.000 |

Leaky LogReg CV accuracy: 1.000 ± 0.000 (leakage demonstration)