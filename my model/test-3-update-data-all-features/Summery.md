# Test 3: Class Balancing with All 12 Features (Summary)

Balanced the `439`-row training set (`99` HS / `340` NHS, `1:3.43`) via [`features_smote_and_underSampling.py`](features_smote_and_underSampling.py) across 4 combinations (**SMOTE** vs **RandomUnderSampler** × `1:1` vs `1:2`), keeping all 12 features and the `4,905`-row official test set (`226` HS / `4,679` NHS, `1:20.70`) untouched. Every try ran leak-free 5-fold stratified CV on the `439` real rows (resampling strictly inside each training fold, threshold chosen on real OOF for `Recall ≥ 0.90`), trained final models on the saved balanced CSV, and compared against [`test-1-direct-data-with-all-features`](../test-1-direct-data-with-all-features/).

## What We Did & Overview (vs `test-1` Baseline, ranked by best Recall)

| Try | Method & Ratio | Final Train Rows | Mean ΔF1 | Mean ΔPR-AUC | Best Model by Recall (Thr, R / P / F1) |
| --- | --- | --- | ---: | ---: | --- |
| **[Try 4](try-4-half-ratio-underSampling/Summery.md)** | Under `1:2` | `297` (`99` HS, `198` NHS; `142` NHS dropped) | `-0.0005` | `-0.0139` | **SVM** (`0.79`, **`0.9646`** / `0.6812` / `0.7985`) |
| **[Try 1](try-1-equal-ratio-smote/Summery.md)** | SMOTE `1:1` | `680` (`99` real + `241` syn HS, `340` NHS) | `+0.0019` | **`+0.0133`** | **LightGBM** (`0.90`, **`0.9646`** / `0.6708` / `0.7913`) |
| **[Try 3](try-3-half-ratio-smote/Summery.md)** | SMOTE `1:2` | `510` (`99` real + `71` syn HS, `340` NHS) | **`+0.0094`** | `+0.0017` | **XGBoost** (`0.87`, **`0.9646`** / `0.6606` / `0.7842`) |
| **[Try 2](try-2-equal-ratio-underSampling/Summery.md)** | Under `1:1` | `198` (`99` HS, `99` NHS; `241` NHS dropped) | `-0.0295` | `-0.0097` | **Random Forest** (`0.81`, `0.9513` / `0.6869` / `0.7978`) |

## Best Official Test Results (vs `test-1` Baseline, ranked by Recall)

| Role | Source | Model | Thr | Recall | Precision | F1 | PR-AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Highest Recall (baseline)** | `test-1` Direct | LightGBM | `0.78` | **`0.9690`** | `0.6348` | `0.7671` | `0.7781` |
| **Best high-Recall (test-3)** | `try-4` Under `1:2` | SVM | `0.79` | `0.9646` | `0.6812` | `0.7985` | `0.7683` |
| **High-Recall (SMOTE `1:1`)** | `try-1` SMOTE `1:1` | LightGBM | `0.90` | `0.9646` | `0.6708` | `0.7913` | `0.7943` |
| **High-Recall (SMOTE `1:2`)** | `try-3` SMOTE `1:2` | XGBoost | `0.87` | `0.9646` | `0.6606` | `0.7842` | `0.7460` |
| **Best ranking (PR-AUC)** | `try-1` SMOTE `1:1` | Random Forest | `0.79` | `0.9513` | `0.7191` | `0.8190` | **`0.8476`** |
| **Baseline best F1** | `test-1` Direct | Random Forest | `0.83` | `0.9469` | `0.7329` | `0.8263` | `0.8304` |
| **2nd best F1** | `try-1` SMOTE `1:1` | SVM | `0.93` | `0.9292` | `0.7609` | `0.8367` | `0.7955` |
| **Best F1 & Precision** | `try-3` SMOTE `1:2` | SVM | `0.92` | `0.9248` | **`0.7799`** | **`0.8462`** | `0.7889` |

## Conclusion

- **SMOTE clearly beats random undersampling** at both ratios: keeping all `340` real NHS rows preserves decision-boundary information that undersampling discards (`try-2` dropped `mean ΔF1 = -0.0295`).
- **`try-1` (SMOTE `1:1`)** was the most consistent ranking improvement (**all 5 models** beat `test-1` on both PR-AUC and ROC-AUC; RF hit `PR-AUC = 0.8476`).
- **`try-3` (SMOTE `1:2`)** produced the **best overall operating point** across all leak-free runs: **SVM** at `thr=0.92` (`F1 = 0.8462`, `Precision = 0.7799`, `Recall = 0.9248`, `59` FP) — improving F1 by `+0.0199` and Precision by `+0.0470` over `test-1`'s best Random Forest.
