# Top 5 Feature Selection per Model — Random Undersampling 1:1

Each model locks its own **top 5 features** selected strictly from its saved training-set importance table in [`test-3-update-data-all-features/try-2-equal-ratio-underSampling/`](../../../test-3-update-data-all-features/try-2-equal-ratio-underSampling/) (no test data used for selection). The remaining **7 features** are looped across all `2^7 = 128` subsets (`k = 0..7`).

## Cutoff Summary (`df.nlargest(5, col)`)

| Model | Source CSV | Selection Column | #5 Kept (Score) | #6 Dropped (Score) | Gap |
| --- | --- | --- | --- | --- | ---: |
| **Random Forest** | [`random_forest/feature_importance.csv`](../../../test-3-update-data-all-features/try-2-equal-ratio-underSampling/random_forest/feature_importance.csv) | `final_importance` | `dct_off_axis_energy_ratio` (`0.1173`) | `corner_to_wire_min_gap` (`0.0742`) | `0.0430` |
| **Logistic Regression** | [`logistic_regression/feature_coefficients.csv`](../../../test-3-update-data-all-features/try-2-equal-ratio-underSampling/logistic_regression/feature_coefficients.csv) | `abs_final_coef` | `aerial_min_nils_proxy` (`0.9769`) | `center_corner_count` (`0.7601`) | `0.2168` |
| **SVM** | [`svm/feature_importance.csv`](../../../test-3-update-data-all-features/try-2-equal-ratio-underSampling/svm/feature_importance.csv) | `cv_perm_pr_auc_mean` | `aerial_min_nils_proxy` (`0.0095`) | `center_orientation_entropy` (`0.0075`) | `0.0020` |
| **XGBoost** | [`xgboost/feature_importance.csv`](../../../test-3-update-data-all-features/try-2-equal-ratio-underSampling/xgboost/feature_importance.csv) | `final_importance` | `aerial_min_nils_proxy` (`0.0857`) | `corner_to_wire_min_gap` (`0.0337`) | `0.0521` |
| **LightGBM** | [`lightgbm/feature_importance.csv`](../../../test-3-update-data-all-features/try-2-equal-ratio-underSampling/lightgbm/feature_importance.csv) | `final_importance` | `center_orientation_entropy` (`0.0469`) | `dct_off_axis_energy_ratio` (`0.0238`) | `0.0231` |

## Ranked Features per Model

### Random Forest — Gini / MDI importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `center_corner_count`, `center_orientation_entropy`, `aerial_min_nils_proxy`, `dct_off_axis_energy_ratio`

**Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0742`), `center_corner_ratio` (`0.0513`), `center_gap_width_p10` (`0.0260`), `tip_to_side_min_clearance` (`0.0080`), `center_line_width_p10` (`0.0077`), `center_line_width_iqr` (`0.0037`), `center_iso_dense_gradient` (`0.0020`)

### Logistic Regression — Absolute standardized coefficient (`abs_final_coef`)

**Locked Top 5:** `min_concave_convex_dist`, `center_gap_width_p10`, `corner_to_wire_min_gap`, `center_orientation_entropy`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_count` (`0.7601`), `center_corner_ratio` (`0.7415`), `dct_off_axis_energy_ratio` (`0.5906`), `tip_to_side_min_clearance` (`0.5141`), `center_iso_dense_gradient` (`0.1850`), `center_line_width_p10` (`0.1165`), `center_line_width_iqr` (`0.0148`)

### SVM — Held-out 5-fold CV permutation drop in PR-AUC (`cv_perm_pr_auc_mean`, 10 repeats/fold)

**Locked Top 5:** `min_concave_convex_dist`, `center_gap_width_p10`, `corner_to_wire_min_gap`, `center_corner_ratio`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_orientation_entropy` (`0.0075`), `center_corner_count` (`0.0073`), `dct_off_axis_energy_ratio` (`0.0050`), `center_line_width_p10` (`0.0035`), `center_line_width_iqr` (`0.0033`), `center_iso_dense_gradient` (`0.0015`), `tip_to_side_min_clearance` (`0.0004`)

> *Note:* Very narrow margin between #5 (`aerial_min_nils_proxy`, `0.0095`) and #6 (`center_orientation_entropy`, `0.0075`); the subset loop still evaluates `center_orientation_entropy` in half of all `128` combinations.

### XGBoost — Gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `center_corner_count`, `min_concave_convex_dist`, `center_orientation_entropy`, `dct_off_axis_energy_ratio`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0337`), `tip_to_side_min_clearance` (`0.0130`), `center_gap_width_p10` (`0.0124`), `center_corner_ratio` (`0.0078`), `center_iso_dense_gradient` (`0.0002`), `center_line_width_iqr` (`0.0000`), `center_line_width_p10` (`0.0000`)

### LightGBM — Normalized gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `aerial_min_nils_proxy`, `center_corner_count`, `corner_to_wire_min_gap`, `center_orientation_entropy`

**Remaining 7 (for loop, ranked #6–#12):** `dct_off_axis_energy_ratio` (`0.0238`), `tip_to_side_min_clearance` (`0.0074`), `center_corner_ratio` (`0.0065`), `center_gap_width_p10` (`0.0034`), `center_line_width_p10` (`0.0033`), `center_line_width_iqr` (`0.0018`), `center_iso_dense_gradient` (`0.0001`)
