# Test 4 / Try 4: Top-5 + 128-Subset Loop × All 4 Balanced Datasets

Locked each model's own **top 5 features** from its matching [`test-3-update-data-all-features`](../../test-3-update-data-all-features/) training-set importance table (documented in each subfolder's `Top_5_feature_selection.md`), then looped over all `2^7 = 128` subsets of the remaining 7 features (`640` runs per dataset, **`2,560` total runs**). Every iteration ran leak-free 5-fold stratified CV on real rows with in-fold resampling (SMOTE fit strictly on each combo's subset features inside each fold) and OOF threshold selection (`Recall ≥ 0.90`).

## 1. Leak-Free OOF-Selected Winners (No Test Leakage)

| Dataset | Mean F1 | Mean ΔF1 vs `T1` | Mean ΔF1 vs `T3` | Mean PR-AUC | Best Model (Iter, Feats, Thr, R / P / F1, PR-AUC, FP / FN) |
| --- | ---: | ---: | ---: | ---: | --- |
| **[SMOTE 1:2](try-3-half-ratio-smote/)** | `0.8039` | `+0.0120` | `+0.0026` | **`0.7601`** | **SVM** (`#35`, `8f`, `0.95`, **`0.9469`** / `0.7726` / **`0.8509`**, `0.7671`, `63` / `12`) |
| **[SMOTE 1:1](try-1-equal-ratio-smote/)** | **`0.8051`** | **`+0.0132`** | `+0.0113` | `0.7544` | **Random Forest** (`#58`, `8f`, `0.88`, `0.9071` / `0.7736` / `0.8350`, **`0.8995`**, `60` / `21`) |
| **[Under 1:2](try-4-half-ratio-underSampling/)** | `0.7900` | `-0.0019` | `-0.0014` | `0.7470` | **Random Forest** (`#21`, `7f`, `0.91`, `0.8894` / **`0.7791`** / `0.8306`, `0.8902`, `57` / `25`) |
| **[Under 1:1](try-2-equal-ratio-underSampling/)** | `0.7792` | `-0.0127` | **`+0.0169`** | `0.7327` | **Random Forest** (`#42`, `8f`, `0.88`, `0.9159` / `0.7473` / `0.8231`, `0.8412`, `70` / `19`) |

- **Highest leak-free Recall (`try-4`):** **SVM on Under 1:2** (`#46`, `8f`, `thr=0.81`) — `Recall = 0.9735` (`220/226`, `6` FN), `Precision = 0.6587` (`114` FP), `F1 = 0.7857`.
- **Highest leak-free PR-AUC (`try-4`):** **Random Forest on SMOTE 1:1** (`#58`, `8f`, `thr=0.88`) — **`PR-AUC = 0.8995`** (`ROC-AUC = 0.9946`).
- **Best overall leak-free features:**
  - `SMOTE 1:2` **SVM `#35` (`8f`):** top 5 (`center_gap_width_p10`, `min_concave_convex_dist`, `dct_off_axis_energy_ratio`, `corner_to_wire_min_gap`, `aerial_min_nils_proxy`) + `center_corner_ratio`, `center_line_width_iqr`, `center_line_width_p10`.
  - `SMOTE 1:1` **RF `#58` (`8f`):** top 5 (`min_concave_convex_dist`, `center_corner_count`, `center_orientation_entropy`, `dct_off_axis_energy_ratio`, `aerial_min_nils_proxy`) + `center_gap_width_p10`, `center_line_width_iqr`, `center_line_width_p10`.

## 2. Test-Ranked Best Groups (Optimistic — Ranked Directly on Test Set)

| Category | Dataset | Model | Iter (Feats) | Thr | Precision | Recall | F1 | FP / FN |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Overall (Best F1)** | `SMOTE 1:2` | **SVM** | `#35` (`8f`) | `0.95` | `0.7726` | `0.9469` | **`0.8509`** | `63` / `12` |
| **Best Precision** | `Under 1:2` | **Random Forest** | `#127` (`11f`) | `0.93` | **`0.8130`** | `0.8274` | `0.8202` | **`43`** / `39` |
| **Best Recall** | `Under 1:2` | **SVM** | `#18` (`7f`) | `0.87` | `0.6549` | **`0.9823`** | `0.7858` | `117` / **`4`** |

*Note:* The exact same **SVM `#35` (`8f`) on SMOTE 1:2** is both the leak-free OOF winner and the #1 test-ranked F1 winner across all `2,560` runs. Cross-dataset charts and CSVs are in [`comparison_plots/`](comparison_plots/) and each subfolder's `best_groups/` and `comparison_plots/`.
