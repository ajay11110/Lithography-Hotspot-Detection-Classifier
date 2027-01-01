### Setup — SMOTE 1:1 (All 12 Features)

- **Train (final fit):** `680` rows — `340` HS (`99` real + `241` synthetic), `340` NHS (`1:1.00`), [`iccad1_train_12features_smote_1to1.csv`](../output_features/smote/ratio_1_to_1/iccad1_train_12features_smote_1to1.csv)
- **CV (leak-free):** 5-fold stratified on the `439` real rows (`is_synthetic == 0`), fitting `StandardScaler` + SMOTE 1:1 inside each training fold; threshold selected on real OOF predictions for `Recall ≥ 0.90`
- **Test (untouched):** `4,905` rows — `226` HS, `4,679` NHS (`1:20.70`)

### All 5 Models — Official Test OOF Threshold (`test-1` Direct → `try-1` SMOTE 1:1, ranked by Recall)

| Model | Threshold | Recall (Δ) | Precision (Δ) | F1 (Δ) |
| --- | --- | --- | --- | --- |
| **LightGBM** | `0.78 → 0.90` | `0.9690 → 0.9646` (`-0.0044`) | `0.6348 → 0.6708` (`+0.0360`) | `0.7671 → 0.7913` (`+0.0242`) |
| **XGBoost** | `0.96 → 0.88` | `0.9336 → 0.9646` (`+0.0310`) | `0.7226 → 0.6606` (`-0.0620`) | `0.8147 → 0.7842` (`-0.0305`) |
| **Logistic Regression** | `0.91 → 0.85` | `0.9204 → 0.9646` (`+0.0442`) | `0.6154 → 0.5973` (`-0.0181`) | `0.7376 → 0.7377` (`+0.0001`) |
| **Random Forest** | `0.83 → 0.79` | `0.9469 → 0.9513` (`+0.0044`) | `0.7329 → 0.7191` (`-0.0138`) | `0.8263 → 0.8190` (`-0.0072`) |
| **SVM** | `0.84 → 0.93` | `0.9381 → 0.9292` (`-0.0088`) | `0.7186 → 0.7609` (`+0.0422`) | `0.8138 → 0.8367` (`+0.0228`) |

Plots & CSV: [`comparison_vs_baseline.csv`](comparison_plots/comparison_vs_baseline.csv), [`01_recall_precision_compare.png`](comparison_plots/01_recall_precision_compare.png), [`02_f1_auc_compare.png`](comparison_plots/02_f1_auc_compare.png)

### Conclusion

- **SMOTE 1:1 improved PR-AUC and ROC-AUC on all 5 models** vs `test-1`.
- **Best overall:** **SVM** (`thr=0.93`, F1 **`0.8367`**, Precision **`0.7609`**, `66` FP, `16` FN).
- **Best ranking:** **Random Forest** (`thr=0.79`, PR-AUC **`0.8476`**, ROC-AUC **`0.9938`**).
- **Lowest missed hotspots:** **LightGBM** (`thr=0.90`, `218/226` caught, `8` FN, fewest FP at `107` among the `8`-FN models).
