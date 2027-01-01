### Setup — SMOTE 1:2 (All 12 Features)

- **Train (final fit):** `510` rows — `170` HS (`99` real + `71` synthetic), `340` NHS (`1:2.00`), [`iccad1_train_12features_smote_1to2.csv`](../output_features/smote/ratio_1_to_2/iccad1_train_12features_smote_1to2.csv)
- **CV (leak-free):** 5-fold stratified on the `439` real rows (`is_synthetic == 0`), fitting `StandardScaler` + SMOTE 1:2 inside each training fold; threshold selected on real OOF predictions for `Recall ≥ 0.90`
- **Test (untouched):** `4,905` rows — `226` HS, `4,679` NHS (`1:20.70`)

### All 5 Models — Official Test OOF Threshold (`test-1` Direct → `try-3` SMOTE 1:2, ranked by Recall)

| Model | Threshold | Recall (Δ) | Precision (Δ) | F1 (Δ) |
| --- | --- | --- | --- | --- |
| **XGBoost** | `0.96 → 0.87` | `0.9336 → 0.9646` (`+0.0310`) | `0.7226 → 0.6606` (`-0.0620`) | `0.8147 → 0.7842` (`-0.0305`) |
| **Logistic Regression** | `0.91 → 0.88` | `0.9204 → 0.9602` (`+0.0398`) | `0.6154 → 0.6028` (`-0.0126`) | `0.7376 → 0.7406` (`+0.0030`) |
| **Random Forest** | `0.83 → 0.80` | `0.9469 → 0.9469` (`0.0000`) | `0.7329 → 0.7063` (`-0.0266`) | `0.8263 → 0.8091` (`-0.0172`) |
| **LightGBM** | `0.78 → 0.97` | `0.9690 → 0.9381` (`-0.0310`) | `0.6348 → 0.7387` (`+0.1039`) | `0.7671 → 0.8265` (`+0.0594`) |
| **SVM** | `0.84 → 0.92` | `0.9381 → 0.9248` (`-0.0133`) | `0.7186 → 0.7799` (`+0.0612`) | `0.8138 → 0.8462` (`+0.0323`) |

Plots & CSV: [`comparison_vs_baseline.csv`](comparison_plots/comparison_vs_baseline.csv), [`01_recall_precision_compare.png`](comparison_plots/01_recall_precision_compare.png), [`02_f1_auc_compare.png`](comparison_plots/02_f1_auc_compare.png)

### Conclusion

- **Best F1 & Precision across all tries so far:** **SVM** (`thr=0.92`, F1 **`0.8462`**, Precision **`0.7799`**, `59` FP, Recall `0.9248`).
- **Biggest F1 jump vs `test-1`:** **LightGBM** (`thr=0.97`, F1 `0.7671 → 0.8265`, Precision `+0.1039`).
- **Highest Recall (try-3):** **XGBoost** (`thr=0.87`, Recall **`0.9646`**, Precision `0.6606`, F1 `0.7842`).
