# Test 1: Direct Data with All 12 Features

This folder trains and compares **5 models** using all 12 extracted lithography features from <a href="../output_features/" style="color:#16a34a;"><code style="color:#16a34a;">../output_features/</code></a>:

- **Train set:** 439 patches (99 HS, 340 NHS — ratio **1:3.43**)
- **Official test set:** 4,905 patches (226 HS, 4,679 NHS — ratio **1:20.70**)

---

## 1. The 5 Models and Their Outputs

We trained 5 different classifiers on the same 12 features and handled class imbalance so hotspots (HS) are not ignored:

| Model | Script | Output Folder | How it works (simple) |
| --- | --- | --- | --- |
| **Random Forest** | <a href="random_forest.py" style="color:#16a34a;"><code style="color:#16a34a;">random_forest.py</code></a> | <a href="random_forest/" style="color:#16a34a;"><code style="color:#16a34a;">random_forest/</code></a> | Builds 500 decision trees and averages their votes. Uses `class_weight="balanced"`. |
| **Logistic Regression** | <a href="logistic_regression.py" style="color:#16a34a;"><code style="color:#16a34a;">logistic_regression.py</code></a> | <a href="logistic_regression/" style="color:#16a34a;"><code style="color:#16a34a;">logistic_regression/</code></a> | Fits a straight weighted boundary on scaled features (clips + `log1p` on distance features, then standardizes). Uses `class_weight="balanced"`. |
| **SVM (RBF)** | <a href="support_vector_machine.py" style="color:#16a34a;"><code style="color:#16a34a;">support_vector_machine.py</code></a> | <a href="svm/" style="color:#16a34a;"><code style="color:#16a34a;">svm/</code></a> | Draws a smooth curved boundary between HS and NHS on the same scaled features, then calibrates probabilities (5-fold sigmoid). Uses `class_weight="balanced"`. |
| **XGBoost** | <a href="xgboost_model.py" style="color:#16a34a;"><code style="color:#16a34a;">xgboost_model.py</code></a> | <a href="xgboost/" style="color:#16a34a;"><code style="color:#16a34a;">xgboost/</code></a> | Builds 400 small trees one after another, each fixing the previous tree's mistakes. Uses `scale_pos_weight`. |
| **LightGBM** | <a href="lightgbm_model.py" style="color:#16a34a;"><code style="color:#16a34a;">lightgbm_model.py</code></a> | <a href="lightgbm/" style="color:#16a34a;"><code style="color:#16a34a;">lightgbm/</code></a> | Fast boosting with 300 small leaf-wise trees, each fixing earlier errors. Uses `scale_pos_weight`. |

Each model saves its outputs in its own folder:
- <code style="color:#16a34a;">*_model.joblib</code> — saved trained model (e.g., <a href="random_forest/rf_model.joblib" style="color:#16a34a;"><code style="color:#16a34a;">rf</code></a>, <a href="logistic_regression/lr_model.joblib" style="color:#16a34a;"><code style="color:#16a34a;">lr</code></a>, <a href="svm/svm_model.joblib" style="color:#16a34a;"><code style="color:#16a34a;">svm</code></a>, <a href="xgboost/xgb_model.joblib" style="color:#16a34a;"><code style="color:#16a34a;">xgb</code></a>, <a href="lightgbm/lgbm_model.joblib" style="color:#16a34a;"><code style="color:#16a34a;">lgbm</code></a>)
- <code style="color:#16a34a;">metrics.json</code> — CV, OOF, and test scores (<a href="random_forest/metrics.json" style="color:#16a34a;"><code style="color:#16a34a;">rf</code></a>, <a href="logistic_regression/metrics.json" style="color:#16a34a;"><code style="color:#16a34a;">lr</code></a>, <a href="svm/metrics.json" style="color:#16a34a;"><code style="color:#16a34a;">svm</code></a>, <a href="xgboost/metrics.json" style="color:#16a34a;"><code style="color:#16a34a;">xgb</code></a>, <a href="lightgbm/metrics.json" style="color:#16a34a;"><code style="color:#16a34a;">lgbm</code></a>)
- <code style="color:#16a34a;">oof_threshold_sweep.csv</code> — precision, recall, and F1 for thresholds `0.01`–`0.99` (<a href="random_forest/oof_threshold_sweep.csv" style="color:#16a34a;"><code style="color:#16a34a;">rf</code></a>, <a href="logistic_regression/oof_threshold_sweep.csv" style="color:#16a34a;"><code style="color:#16a34a;">lr</code></a>, <a href="svm/oof_threshold_sweep.csv" style="color:#16a34a;"><code style="color:#16a34a;">svm</code></a>, <a href="xgboost/oof_threshold_sweep.csv" style="color:#16a34a;"><code style="color:#16a34a;">xgb</code></a>, <a href="lightgbm/oof_threshold_sweep.csv" style="color:#16a34a;"><code style="color:#16a34a;">lgbm</code></a>)
- <code style="color:#16a34a;">test_predictions.csv</code> — predicted probability and class for every test patch (<a href="random_forest/test_predictions.csv" style="color:#16a34a;"><code style="color:#16a34a;">rf</code></a>, <a href="logistic_regression/test_predictions.csv" style="color:#16a34a;"><code style="color:#16a34a;">lr</code></a>, <a href="svm/test_predictions.csv" style="color:#16a34a;"><code style="color:#16a34a;">svm</code></a>, <a href="xgboost/test_predictions.csv" style="color:#16a34a;"><code style="color:#16a34a;">xgb</code></a>, <a href="lightgbm/test_predictions.csv" style="color:#16a34a;"><code style="color:#16a34a;">lgbm</code></a>)
- <code style="color:#16a34a;">feature_importance.csv</code> (<a href="random_forest/feature_importance.csv" style="color:#16a34a;"><code style="color:#16a34a;">rf</code></a>, <a href="svm/feature_importance.csv" style="color:#16a34a;"><code style="color:#16a34a;">svm</code></a>, <a href="xgboost/feature_importance.csv" style="color:#16a34a;"><code style="color:#16a34a;">xgb</code></a>, <a href="lightgbm/feature_importance.csv" style="color:#16a34a;"><code style="color:#16a34a;">lgbm</code></a>) or <a href="logistic_regression/feature_coefficients.csv" style="color:#16a34a;"><code style="color:#16a34a;">feature_coefficients.csv</code></a> for Logistic Regression

---

## 2. How Cross-Validation (CV) Threshold Selection Works

The default cutoff `0.50` produces too many false alarms on imbalanced test data. Each model picks its own threshold using **only the training set** (never the test set):

1. Split the 439 training rows into **5 stratified folds** (each fold keeps the same HS/NHS ratio).
2. Train on 4 folds and predict probabilities on the 1 held-out fold. Repeat for all 5 folds to get one honest **out-of-fold (OOF)** probability for every training row.
3. Try every threshold from `0.01` to `0.99` (step `0.01`) on those OOF predictions.
4. Keep only thresholds with **Recall ≥ 0.90** (catch at least 90% of hotspots).
5. From those, pick the threshold with the **highest Precision** (fewest false alarms). Break ties by highest F1, then the middle threshold. *(If none reach 0.90 recall, fall back to the highest F1.)*
6. Train the final model on all 439 training rows and apply that saved OOF threshold **once** to the official test set.

**Effect on the test set (default `0.50` → OOF threshold):**
- Random Forest: `0.50 → 0.83` (F1 `0.674 → 0.826`, FP `205 → 78`)
- XGBoost: `0.50 → 0.96` (F1 `0.725 → 0.815`, FP `159 → 81`)
- SVM: `0.50 → 0.84` (F1 `0.773 → 0.814`, FP `125 → 83`)
- LightGBM: `0.50 → 0.78` (F1 `0.714 → 0.767`, FP `172 → 126`)
- Logistic Regression: `0.50 → 0.91` (F1 `0.700 → 0.738`, FP `184 → 130`)

---

## 3. Model Comparison Results

<a href="comparision_models.py" style="color:#16a34a;"><code style="color:#16a34a;">comparision_models.py</code></a> reads the saved outputs from all 5 folders (no retraining) and saves all charts and <a href="comparison_plots/comparison_summary.csv" style="color:#16a34a;"><code style="color:#16a34a;">comparison_plots/comparison_summary.csv</code></a> inside <a href="comparison_plots/" style="color:#16a34a;"><code style="color:#16a34a;">comparison_plots/</code></a>.

### Main Official Test Results (OOF-Selected Threshold)

| Model | OOF Thr | ROC-AUC | PR-AUC | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | 0.83 | **0.9937** | **0.8304** | **0.7329** | 0.9469 | **0.8263** | 214 | **78** | 12 |
| **XGBoost** | 0.96 | 0.9907 | 0.7441 | 0.7226 | 0.9336 | 0.8147 | 211 | 81 | 15 |
| **SVM** | 0.84 | 0.9930 | 0.7822 | 0.7186 | 0.9381 | 0.8138 | 212 | 83 | 14 |
| **LightGBM** | 0.78 | 0.9923 | 0.7781 | 0.6348 | **0.9690** | 0.7671 | **219** | 126 | **7** |
| **Logistic Regression** | 0.91 | 0.9829 | 0.5932 | 0.6154 | 0.9204 | 0.7376 | 208 | 130 | 18 |

**Quick takeaways:**
- **Best overall:** **Random Forest** (highest F1 `0.826`, PR-AUC `0.830`, ROC-AUC `0.994`, and fewest false alarms at `78`).
- **Fewest missed hotspots:** **LightGBM** (catches `219 / 226` hotspots, recall `0.969`, only `7` FN, with more false alarms at `126`).
- **CV vs Test gap:** Precision and PR-AUC are much lower on test than CV mainly because the test set has **6× more NHS per HS** (`1:20.70` vs `1:3.43` in train), not because the models missed the signal (ROC-AUC stays `0.983–0.994`).

### Key Graphs

**Precision-Recall Curves** (<a href="comparison_plots/02_pr_curves.png" style="color:#16a34a;"><code style="color:#16a34a;">02_pr_curves.png</code></a> — most informative curve under class imbalance):

![Precision-Recall Curves](comparison_plots/02_pr_curves.png)

**Confusion Matrices** (<a href="comparison_plots/04_confusion_matrices.png" style="color:#16a34a;"><code style="color:#16a34a;">04_confusion_matrices.png</code></a> — exact TP, FP, FN, TN for OOF threshold vs default `0.50`):

![Confusion Matrices](comparison_plots/04_confusion_matrices.png)

**F1 Improvement from CV Threshold Tuning** (<a href="comparison_plots/05_f1_bar.png" style="color:#16a34a;"><code style="color:#16a34a;">05_f1_bar.png</code></a>):

![F1 Score Comparison](comparison_plots/05_f1_bar.png)

**Generalization Gap (5-Fold CV vs Train OOF vs Official Test)** (<a href="comparison_plots/07_cv_vs_test.png" style="color:#16a34a;"><code style="color:#16a34a;">07_cv_vs_test.png</code></a>):

![CV vs Test Comparison](comparison_plots/07_cv_vs_test.png)

*Additional plots saved in <a href="comparison_plots/" style="color:#16a34a;"><code style="color:#16a34a;">comparison_plots/</code></a>: <a href="comparison_plots/01_prob_histograms.png" style="color:#16a34a;"><code style="color:#16a34a;">01_prob_histograms.png</code></a>, <a href="comparison_plots/03_roc_curves.png" style="color:#16a34a;"><code style="color:#16a34a;">03_roc_curves.png</code></a>, <a href="comparison_plots/06_metrics_comparison.png" style="color:#16a34a;"><code style="color:#16a34a;">06_metrics_comparison.png</code></a>, and <a href="comparison_plots/08_feature_importance.png" style="color:#16a34a;"><code style="color:#16a34a;">08_feature_importance.png</code></a>.*

---

## 4. Best Model (Based on Precision, Recall, and Threshold)

> **Best overall choice: Random Forest** at threshold **`0.83`**
> - **Precision:** **`0.7329` (73.3%)** — highest of all 5 models (only `78` false alarms)
> - **Recall:** **`0.9469` (94.7%)** — catches `214 / 226` hotspots (`12` missed)

- **Why Random Forest wins:** It gives the best balance of **high Recall (`94.7%`)** and **highest Precision (`73.3%`)** at threshold `0.83` (also highest F1 `0.8263` and PR-AUC `0.8304`).
- **If catching almost every hotspot matters more than false alarms:** **LightGBM** at threshold **`0.78`** gives the highest **Recall (`0.9690` / `96.9%`**, only `7` missed hotspots), at the cost of lower **Precision (`0.6348` / `63.5%`**, `126` false alarms).

