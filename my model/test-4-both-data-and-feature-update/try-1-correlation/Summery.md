# Test 4 / Try 1: Correlation Reduction (`|r| > 0.90`) × All 4 Balanced Datasets

On all 4 balanced training datasets, only one feature pair exceeded `|r| > 0.90` on `train` — **`(center_orientation_entropy, dct_off_axis_energy_ratio)`** (`r = 0.9485` SMOTE 1:1, `0.9417` Under 1:1, `0.9540` SMOTE 1:2, `0.9390` Under 1:2). In all 4 cases, `dct_off_axis_energy_ratio` had the weaker `|r|` with `label` and was dropped (`11` features kept). Every dataset ran leak-free 5-fold stratified CV on real rows with in-fold resampling and OOF threshold selection (`Recall ≥ 0.90`).

## Results Summary (vs `test-1` Direct 12f and matching `test-3` Balanced 12f)

| Dataset | Mean F1 | Mean ΔF1 vs `T1` | Mean ΔF1 vs `T3` | Mean PR-AUC | Best Model (Thr, R / P / F1, FP / FN) |
| --- | ---: | ---: | ---: | ---: | --- |
| **[SMOTE 1:2](try-3-half-ratio-smote/)** | **`0.7895`** | `-0.0024` | `-0.0118` | `0.7279` | **Random Forest** (`0.89`, `0.9336` / **`0.7701`** / **`0.8440`**, `63` / `15`) |
| **[Under 1:2](try-4-half-ratio-underSampling/)** | `0.7884` | `-0.0035` | `-0.0030` | `0.7208` | **Random Forest** (`0.88`, `0.9292` / `0.7368` / `0.8219`, `75` / `16`) |
| **[SMOTE 1:1](try-1-equal-ratio-smote/)** | `0.7869` | `-0.0050` | `-0.0069` | **`0.7428`** | **Random Forest** (`0.82`, **`0.9513`** / `0.7264` / `0.8238`, `81` / `11`) |
| **[Under 1:1](try-2-equal-ratio-underSampling/)** | `0.7652` | `-0.0267` | `+0.0028` | `0.7210` | **Random Forest** (`0.90`, `0.9027` / `0.7500` / `0.8193`, `68` / `22`) |

## Key Takeaway

- Dropping `dct_off_axis_energy_ratio` hurt mean F1 across all 4 balanced datasets relative to keeping all 12 features (`mean ΔF1 vs T3` from `-0.0118` to `+0.0028`), largely because **SVM** dropped sharply (`-0.0137` to `-0.0629` F1 vs `test-3`).
- The lone standout was **Random Forest on SMOTE 1:2** (`thr=0.89`, **`F1 = 0.8440`**, `P = 0.7701`, `R = 0.9336`, **`+0.0349` F1 vs `test-3` SMOTE 1:2 RF**).
- Per-dataset plots and CSVs are in each subfolder's `correlation_results/` and `comparison_plots/`.
