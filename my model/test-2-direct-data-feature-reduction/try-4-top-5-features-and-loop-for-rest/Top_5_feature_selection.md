# Top 5 Feature Selection per Model

Each model keeps its **top 5 features** selected individually from its saved training-set importance table in [`test-1-direct-data-with-all-features/`](../../test-1-direct-data-with-all-features/) (no test data used for selection). The remaining **7 features** are listed in ranked order for the follow-up forward/ablation loop.

---

## How the 5 Features Were Selected

1. **Source metric per model** (each model uses its own native importance scale):
   - **Random Forest:** Gini / MDI importance (`final_importance`, sums to 1).
   - **Logistic Regression:** Absolute standardized coefficient (`abs_final_coef`), fitted after clipping and `log1p` on the 6 distance columns plus `StandardScaler`.
   - **SVM (RBF, calibrated):** Held-out 5-fold CV permutation drop in PR-AUC (`cv_perm_pr_auc_mean`, 10 repeats/fold).
   - **XGBoost:** Gain importance (`final_importance`, sums to 1).
   - **LightGBM:** Normalized gain importance (`final_importance`, sums to 1).
2. **Cutoff rule:** Sort each CSV descending on its selection column and pick a clean threshold `t` strictly between rank **#5** and rank **#6** (`#6 < t ≤ #5`), keeping every feature with `score >= t`. (In code, `df.nlargest(5, col)` is safer than hardcoding `t` across reruns/seeds.)

| Model | Source CSV | Selection Column | Threshold (`>=`) | Valid Range (`#6 < t ≤ #5`) | #5 Kept | #6 Dropped |
| --- | --- | --- | ---: | --- | --- | --- |
| **Random Forest** | [`random_forest/feature_importance.csv`](../../test-1-direct-data-with-all-features/random_forest/feature_importance.csv) | `final_importance` | **`0.08`** | `(0.0635, 0.1016]` | `aerial_min_nils_proxy` (`0.1016`) | `corner_to_wire_min_gap` (`0.0635`) |
| **Logistic Regression** | [`logistic_regression/feature_coefficients.csv`](../../test-1-direct-data-with-all-features/logistic_regression/feature_coefficients.csv) | `abs_final_coef` | **`1.00`** *(or `0.98`)* | `(0.9423, 1.0265]` | `aerial_min_nils_proxy` (`1.0265`) | `center_corner_count` (`0.9423`) |
| **SVM** | [`svm/feature_importance.csv`](../../test-1-direct-data-with-all-features/svm/feature_importance.csv) | `cv_perm_pr_auc_mean` | **`0.01`** | `(0.0089, 0.0107]` | `center_corner_ratio` (`0.0107`) | `aerial_min_nils_proxy` (`0.0089`) |
| **XGBoost** | [`xgboost/feature_importance.csv`](../../test-1-direct-data-with-all-features/xgboost/feature_importance.csv) | `final_importance` | **`0.036`** | `(0.0327, 0.0401]` | `aerial_min_nils_proxy` (`0.0401`) | `center_line_width_p10` (`0.0327`) |
| **LightGBM** | [`lightgbm/feature_importance.csv`](../../test-1-direct-data-with-all-features/lightgbm/feature_importance.csv) | `final_importance` | **`0.053`** | `(0.0499, 0.0565]` | `dct_off_axis_energy_ratio` (`0.0565`) | `corner_to_wire_min_gap` (`0.0499`) |

---

## Selected Top 5 & Remaining 7 Features per Model

### 1. Random Forest — threshold `final_importance >= 0.08` (82.9% of total importance)

| Rank | Feature | `final_importance` | `cv_mean ± cv_std` |
| ---: | --- | ---: | ---: |
| 1 | `min_concave_convex_dist` | `0.2543` | `0.2510 ± 0.0219` |
| 2 | `center_corner_count` | `0.1856` | `0.1951 ± 0.0260` |
| 3 | `dct_off_axis_energy_ratio` | `0.1476` | `0.1398 ± 0.0121` |
| 4 | `center_orientation_entropy` | `0.1403` | `0.1460 ± 0.0158` |
| 5 | `aerial_min_nils_proxy` | `0.1016` | `0.1065 ± 0.0226` |

- **Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0635`), `center_corner_ratio` (`0.0585`), `center_gap_width_p10` (`0.0270`), `tip_to_side_min_clearance` (`0.0085`), `center_line_width_p10` (`0.0061`), `center_line_width_iqr` (`0.0047`), `center_iso_dense_gradient` (`0.0023`).

### 2. Logistic Regression — threshold `abs_final_coef >= 1.00`

| Rank | Feature | `final_coef` (`|coef|`) | `cv_mean ± cv_std` |
| ---: | --- | ---: | ---: |
| 1 | `center_gap_width_p10` | `-2.0055` (`2.0055`) | `-1.7828 ± 0.2444` |
| 2 | `corner_to_wire_min_gap` | `-1.4367` (`1.4367`) | `-1.2929 ± 0.1112` |
| 3 | `min_concave_convex_dist` | `-1.3763` (`1.3763`) | `-1.3566 ± 0.1045` |
| 4 | `center_orientation_entropy` | `+1.2110` (`1.2110`) | `+1.1162 ± 0.1016` |
| 5 | `aerial_min_nils_proxy` | `-1.0265` (`1.0265`) | `-0.9025 ± 0.1174` |

- **Remaining 7 (for loop, ranked #6–#12):** `center_corner_count` (`+0.9423`), `dct_off_axis_energy_ratio` (`-0.5128`), `center_line_width_iqr` (`+0.4857`), `center_corner_ratio` (`+0.4345`), `tip_to_side_min_clearance` (`-0.2017`), `center_line_width_p10` (`-0.1653`), `center_iso_dense_gradient` (`-0.0965`).

### 3. SVM (RBF, calibrated) — threshold `cv_perm_pr_auc_mean >= 0.01`

| Rank | Feature | `cv_perm_pr_auc_mean` | `cv_perm_pr_auc_std` |
| ---: | --- | ---: | ---: |
| 1 | `center_gap_width_p10` | `+0.0553` | `± 0.0215` |
| 2 | `min_concave_convex_dist` | `+0.0533` | `± 0.0162` |
| 3 | `dct_off_axis_energy_ratio` | `+0.0163` | `± 0.0325` |
| 4 | `corner_to_wire_min_gap` | `+0.0123` | `± 0.0102` |
| 5 | `center_corner_ratio` | `+0.0107` | `± 0.0173` |

- **Remaining 7 (for loop, ranked #6–#12):** `aerial_min_nils_proxy` (`+0.0089`), `center_orientation_entropy` (`+0.0073`), `center_line_width_iqr` (`+0.0058`), `tip_to_side_min_clearance` (`+0.0051`), `center_line_width_p10` (`+0.0013`), `center_corner_count` (`-0.0014`), `center_iso_dense_gradient` (`-0.0020`).

### 4. XGBoost — threshold `final_importance >= 0.036` (90.5% of total gain)

| Rank | Feature | `final_importance` | `cv_mean ± cv_std` |
| ---: | --- | ---: | ---: |
| 1 | `center_corner_count` | `0.3655` | `0.4122 ± 0.0624` |
| 2 | `min_concave_convex_dist` | `0.2486` | `0.2422 ± 0.0707` |
| 3 | `center_orientation_entropy` | `0.1518` | `0.1628 ± 0.0387` |
| 4 | `dct_off_axis_energy_ratio` | `0.0993` | `0.0673 ± 0.0382` |
| 5 | `aerial_min_nils_proxy` | `0.0401` | `0.0476 ± 0.0294` |

- **Remaining 7 (for loop, ranked #6–#12):** `center_line_width_p10` (`0.0327`), `tip_to_side_min_clearance` (`0.0152`), `corner_to_wire_min_gap` (`0.0123`), `center_line_width_iqr` (`0.0103`), `center_gap_width_p10` (`0.0100`), `center_corner_ratio` (`0.0097`), `center_iso_dense_gradient` (`0.0045`).

### 5. LightGBM — threshold `final_importance >= 0.053` (90.4% of total gain)

| Rank | Feature | `final_importance` | `cv_mean ± cv_std` |
| ---: | --- | ---: | ---: |
| 1 | `min_concave_convex_dist` | `0.4067` | `0.3892 ± 0.0561` |
| 2 | `center_corner_count` | `0.2574` | `0.2981 ± 0.0804` |
| 3 | `center_orientation_entropy` | `0.1121` | `0.0652 ± 0.0321` |
| 4 | `aerial_min_nils_proxy` | `0.0715` | `0.0985 ± 0.0473` |
| 5 | `dct_off_axis_energy_ratio` | `0.0565` | `0.0511 ± 0.0268` |

- **Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0499`), `tip_to_side_min_clearance` (`0.0121`), `center_line_width_iqr` (`0.0117`), `center_line_width_p10` (`0.0094`), `center_gap_width_p10` (`0.0082`), `center_corner_ratio` (`0.0028`), `center_iso_dense_gradient` (`0.0016`).

---

## Important Notes for the Follow-Up Loop

- **Tree models share the exact same top 5:** Random Forest, XGBoost, and LightGBM all select `{min_concave_convex_dist, center_corner_count, center_orientation_entropy, dct_off_axis_energy_ratio, aerial_min_nils_proxy}`.
- **Alternative `cv_mean_*` ranking:**
  - RF (`>= 0.08`) and XGBoost (`>= 0.03`) keep the **same 5** (XGBoost's gap is cleaner on CV mean: `0.0476` vs `0.0165`).
  - LogReg (`>= 0.90`) keeps the **same 5**, though rank #5 and #6 are nearly tied (`0.9025` vs `0.8979`).
  - LightGBM (`>= 0.052`) **swaps #5 and #6**: keeps `corner_to_wire_min_gap` (`0.0532`) and drops `dct_off_axis_energy_ratio` (`0.0511`).
  - SVM already uses `cv_perm_pr_auc_mean`.
- **Multicollinearity watch-out:** `center_gap_width_p10` has the lowest collinearity among strong predictors (`VIF = 2.76`) and ranks #1 in both LogReg and SVM, yet sits in the remaining-7 pool for all three tree models—it is a strong candidate to test early in the loop. Similarly, `center_corner_count` sits in SVM's remaining-7 pool only because correlated features mask it during single-feature permutation.
- **Keep evaluation leak-free:** Compare subsets (top-5 and each looped addition) using **5-fold CV / OOF on the training set**—do not pick the final feature subset using official test scores.
