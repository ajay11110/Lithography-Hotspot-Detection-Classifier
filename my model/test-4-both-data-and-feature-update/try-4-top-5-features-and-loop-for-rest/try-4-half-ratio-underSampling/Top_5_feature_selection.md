# Top 5 Feature Selection per Model — Random Undersampling 1:2

Each model locks its own **top 5 features** selected strictly from its saved training-set importance table in [`test-3-update-data-all-features/try-4-half-ratio-underSampling/`](../../../test-3-update-data-all-features/try-4-half-ratio-underSampling/) (no test data used for selection). The remaining **7 features** are looped across all `2^7 = 128` subsets (`k = 0..7`).

## Cutoff Summary (`df.nlargest(5, col)`)

| Model | Source CSV | Selection Column | #5 Kept (Score) | #6 Dropped (Score) | Gap |
| --- | --- | --- | --- | --- | ---: |
| **Random Forest** | [`random_forest/feature_importance.csv`](../../../test-3-update-data-all-features/try-4-half-ratio-underSampling/random_forest/feature_importance.csv) | `final_importance` | `center_orientation_entropy` (`0.1136`) | `corner_to_wire_min_gap` (`0.0765`) | `0.0371` |
| **Logistic Regression** | [`logistic_regression/feature_coefficients.csv`](../../../test-3-update-data-all-features/try-4-half-ratio-underSampling/logistic_regression/feature_coefficients.csv) | `abs_final_coef` | `aerial_min_nils_proxy` (`1.0370`) | `center_corner_count` (`0.9324`) | `0.1047` |
| **SVM** | [`svm/feature_importance.csv`](../../../test-3-update-data-all-features/try-4-half-ratio-underSampling/svm/feature_importance.csv) | `cv_perm_pr_auc_mean` | `aerial_min_nils_proxy` (`0.0124`) | `center_corner_ratio` (`0.0112`) | `0.0012` |
| **XGBoost** | [`xgboost/feature_importance.csv`](../../../test-3-update-data-all-features/try-4-half-ratio-underSampling/xgboost/feature_importance.csv) | `final_importance` | `center_orientation_entropy` (`0.0273`) | `corner_to_wire_min_gap` (`0.0255`) | `0.0018` |
| **LightGBM** | [`lightgbm/feature_importance.csv`](../../../test-3-update-data-all-features/try-4-half-ratio-underSampling/lightgbm/feature_importance.csv) | `final_importance` | `dct_off_axis_energy_ratio` (`0.0194`) | `tip_to_side_min_clearance` (`0.0136`) | `0.0057` |

## Ranked Features per Model

### Random Forest — Gini / MDI importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `center_corner_count`, `aerial_min_nils_proxy`, `dct_off_axis_energy_ratio`, `center_orientation_entropy`

**Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0765`), `center_corner_ratio` (`0.0536`), `center_gap_width_p10` (`0.0271`), `tip_to_side_min_clearance` (`0.0079`), `center_line_width_p10` (`0.0069`), `center_line_width_iqr` (`0.0060`), `center_iso_dense_gradient` (`0.0034`)

### Logistic Regression — Absolute standardized coefficient (`abs_final_coef`)

**Locked Top 5:** `center_gap_width_p10`, `min_concave_convex_dist`, `corner_to_wire_min_gap`, `center_orientation_entropy`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_count` (`0.9324`), `dct_off_axis_energy_ratio` (`0.5247`), `center_line_width_iqr` (`0.3733`), `center_corner_ratio` (`0.3212`), `tip_to_side_min_clearance` (`0.1928`), `center_line_width_p10` (`0.1640`), `center_iso_dense_gradient` (`0.0339`)

### SVM — Held-out 5-fold CV permutation drop in PR-AUC (`cv_perm_pr_auc_mean`, 10 repeats/fold)

**Locked Top 5:** `min_concave_convex_dist`, `center_gap_width_p10`, `corner_to_wire_min_gap`, `dct_off_axis_energy_ratio`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_ratio` (`0.0112`), `center_line_width_iqr` (`0.0105`), `center_orientation_entropy` (`0.0101`), `tip_to_side_min_clearance` (`0.0080`), `center_line_width_p10` (`0.0058`), `center_corner_count` (`-0.0007`), `center_iso_dense_gradient` (`-0.0008`)

> *Note:* Very narrow margin between #5 (`aerial_min_nils_proxy`, `0.0124`) and #6 (`center_corner_ratio`, `0.0112`); the subset loop still evaluates `center_corner_ratio` in half of all `128` combinations.

### XGBoost — Gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `center_corner_count`, `min_concave_convex_dist`, `dct_off_axis_energy_ratio`, `aerial_min_nils_proxy`, `center_orientation_entropy`

**Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0255`), `center_line_width_iqr` (`0.0128`), `center_gap_width_p10` (`0.0108`), `tip_to_side_min_clearance` (`0.0107`), `center_corner_ratio` (`0.0031`), `center_iso_dense_gradient` (`0.0025`), `center_line_width_p10` (`0.0000`)

> *Note:* Very narrow margin between #5 (`center_orientation_entropy`, `0.0273`) and #6 (`corner_to_wire_min_gap`, `0.0255`); the subset loop still evaluates `corner_to_wire_min_gap` in half of all `128` combinations.

### LightGBM — Normalized gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `center_corner_count`, `aerial_min_nils_proxy`, `corner_to_wire_min_gap`, `dct_off_axis_energy_ratio`

**Remaining 7 (for loop, ranked #6–#12):** `tip_to_side_min_clearance` (`0.0136`), `center_line_width_p10` (`0.0135`), `center_line_width_iqr` (`0.0091`), `center_orientation_entropy` (`0.0074`), `center_gap_width_p10` (`0.0050`), `center_corner_ratio` (`0.0027`), `center_iso_dense_gradient` (`0.0015`)
