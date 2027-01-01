# Test 4 / Try 2: Mutual Information Reduction × All 4 Balanced Datasets

On all 4 balanced training datasets, **`center_line_width_iqr`** had the lowest `train_mi` by more than 3× (`0.0395` SMOTE 1:1, `0.0646` Under 1:1, `0.0599` SMOTE 1:2, `0.0537` Under 1:2) and was dropped (`11` features kept). Every dataset ran leak-free 5-fold stratified CV on real rows with in-fold resampling and OOF threshold selection (`Recall ≥ 0.90`).

## Results Summary (vs `test-1` Direct 12f and matching `test-3` Balanced 12f)

| Dataset | Mean F1 | Mean ΔF1 vs `T1` | Mean ΔF1 vs `T3` | Mean PR-AUC | Best Model (Thr, R / P / F1, FP / FN) |
| --- | ---: | ---: | ---: | ---: | --- |
| **[Under 1:2](try-4-half-ratio-underSampling/)** | **`0.7775`** | `-0.0144` | `-0.0139` | `0.7322` | **LightGBM** (`0.96`, `0.9336` / `0.7177` / `0.8115`, `83` / `15`) |
| **[SMOTE 1:2](try-3-half-ratio-smote/)** | `0.7757` | `-0.0162` | `-0.0256` | `0.7507` | **Random Forest** (`0.87`, `0.9336` / **`0.7456`** / **`0.8291`**, `72` / `15`) |
| **[Under 1:1](try-2-equal-ratio-underSampling/)** | `0.7651` | `-0.0268` | `+0.0028` | `0.7420` | **Random Forest** (`0.83`, **`0.9425`** / `0.6984` / `0.8023`, `92` / `13`) |
| **[SMOTE 1:1](try-1-equal-ratio-smote/)** | `0.7602` | `-0.0317` | `-0.0336` | **`0.7549`** | **SVM** (`0.84`, **`0.9425`** / `0.7100` / `0.8099`, `87` / `13`) |

## Key Takeaway

- Like `test-2/try-2`, dropping `center_line_width_iqr` alone underperformed all 12 features (`test-3`) on 3 of 4 balanced datasets (`mean ΔF1 vs T3` down to `-0.0336` on SMOTE 1:1, where RF dropped threshold from `0.79` to `0.52`).
- Note that `center_line_width_iqr` is the exact same feature dropped by Cohen's d in [`try-3-cohens-d/`](../try-3-cohens-d/Summery.md), so both tries produce identical predictions.
- Per-dataset plots and CSVs are in each subfolder's `mutual_info_results/` and `comparison_plots/`.
