### Setup — Random Undersampling 1:2 (All 12 Features)

- **Train (final fit):** `297` rows — `99` HS, `198` NHS (`1:2.00`, `142` real NHS dropped), [`iccad1_train_12features_under_1to2.csv`](../output_features/undersampling/ratio_1_to_2/iccad1_train_12features_under_1to2.csv)
- **CV (leak-free):** 5-fold stratified on all `439` real rows ([`iccad1_train_12features.csv`](../../output_features/iccad1_train_12features.csv)), fitting `RandomUnderSampler` 1:2 inside each training fold; threshold selected on real OOF predictions for `Recall ≥ 0.90`
- **Test (untouched):** `4,905` rows — `226` HS, `4,679` NHS (`1:20.70`)

### All 5 Models — Official Test OOF Threshold (`test-1` Direct → `try-4` Under 1:2, ranked by Recall)

| Model | Threshold | Recall (Δ) | Precision (Δ) | F1 (Δ) |
| --- | --- | --- | --- | --- |
| **SVM** | `0.84 → 0.79` | `0.9381 → 0.9646` (`+0.0265`) | `0.7186 → 0.6812` (`-0.0374`) | `0.8138 → 0.7985` (`-0.0153`) |
| **Logistic Regression** | `0.91 → 0.89` | `0.9204 → 0.9558` (`+0.0354`) | `0.6154 → 0.6067` (`-0.0086`) | `0.7376 → 0.7423` (`+0.0047`) |
| **LightGBM** | `0.78 → 0.95` | `0.9690 → 0.9469` (`-0.0221`) | `0.6348 → 0.7086` (`+0.0738`) | `0.7671 → 0.8106` (`+0.0435`) |
| **Random Forest** | `0.83 → 0.79` | `0.9469 → 0.9469` (`0.0000`) | `0.7329 → 0.6903` (`-0.0426`) | `0.8263 → 0.7985` (`-0.0277`) |
| **XGBoost** | `0.96 → 0.95` | `0.9336 → 0.9248` (`-0.0088`) | `0.7226 → 0.7158` (`-0.0068`) | `0.8147 → 0.8069` (`-0.0077`) |

Plots & CSV: [`comparison_vs_baseline.csv`](comparison_plots/comparison_vs_baseline.csv), [`01_recall_precision_compare.png`](comparison_plots/01_recall_precision_compare.png), [`02_f1_auc_compare.png`](comparison_plots/02_f1_auc_compare.png)

### Conclusion

- **Better than 1:1 undersampling (`try-2`), still weaker than SMOTE (`try-1`, `try-3`):** dropping `142` real NHS patches reduces PR-AUC on 4 of 5 models and F1 on 3 of 5 models vs `test-1`.
- **Best overall (try-4):** **LightGBM** (`thr=0.95`, Recall `0.9469`, Precision `0.7086`, F1 **`0.8106`**, `+0.0435` vs `test-1`).
- **Highest Recall (try-4):** **SVM** (`thr=0.79`, Recall **`0.9646`**, Precision `0.6812`, F1 `0.7985`).
