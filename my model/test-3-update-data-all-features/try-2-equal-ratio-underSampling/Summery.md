### Setup — Random Undersampling 1:1 (All 12 Features)

- **Train (final fit):** `198` rows — `99` HS, `99` NHS (`1:1.00`, `241` real NHS dropped), [`iccad1_train_12features_under_1to1.csv`](../output_features/undersampling/ratio_1_to_1/iccad1_train_12features_under_1to1.csv)
- **CV (leak-free):** 5-fold stratified on all `439` real rows ([`iccad1_train_12features.csv`](../../output_features/iccad1_train_12features.csv)), fitting `RandomUnderSampler` 1:1 inside each training fold; threshold selected on real OOF predictions for `Recall ≥ 0.90`
- **Test (untouched):** `4,905` rows — `226` HS, `4,679` NHS (`1:20.70`)

### All 5 Models — Official Test OOF Threshold (`test-1` Direct → `try-2` Under 1:1, ranked by Recall)

| Model | Threshold | Recall (Δ) | Precision (Δ) | F1 (Δ) |
| --- | --- | --- | --- | --- |
| **Random Forest** | `0.83 → 0.81` | `0.9469 → 0.9513` (`+0.0044`) | `0.7329 → 0.6869` (`-0.0460`) | `0.8263 → 0.7978` (`-0.0285`) |
| **LightGBM** | `0.78 → 0.94` | `0.9690 → 0.9292` (`-0.0398`) | `0.6348 → 0.6977` (`+0.0629`) | `0.7671 → 0.7970` (`+0.0299`) |
| **SVM** | `0.84 → 0.92` | `0.9381 → 0.9248` (`-0.0133`) | `0.7186 → 0.6990` (`-0.0196`) | `0.8138 → 0.7962` (`-0.0176`) |
| **XGBoost** | `0.96 → 0.90` | `0.9336 → 0.9027` (`-0.0310`) | `0.7226 → 0.6296` (`-0.0930`) | `0.8147 → 0.7418` (`-0.0729`) |
| **Logistic Regression** | `0.91 → 0.90` | `0.9204 → 0.8142` (`-0.1062`) | `0.6154 → 0.5823` (`-0.0331`) | `0.7376 → 0.6790` (`-0.0586`) |

Plots & CSV: [`comparison_vs_baseline.csv`](comparison_plots/comparison_vs_baseline.csv), [`01_recall_precision_compare.png`](comparison_plots/01_recall_precision_compare.png), [`02_f1_auc_compare.png`](comparison_plots/02_f1_auc_compare.png)

### Conclusion

- **1:1 undersampling hurts overall vs `test-1`:** 4 of 5 models drop in F1 and Recall (dropping `241` real NHS rows throws away useful boundary information; only **LightGBM** gains F1 `+0.0299` via higher precision at `thr=0.94`).
- **Best overall (try-2):** **Random Forest** (`thr=0.81`, Recall **`0.9513`**, Precision `0.6869`, F1 **`0.7978`**).
- **Worse than `test-1` and `try-1` (SMOTE 1:1):** equal-ratio undersampling is not recommended for this dataset.
