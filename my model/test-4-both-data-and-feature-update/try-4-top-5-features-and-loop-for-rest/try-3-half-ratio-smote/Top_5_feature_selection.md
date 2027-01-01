# Top 5 Feature Selection per Model — SMOTE 1:2

Each model locks its own **top 5 features** selected strictly from its saved training-set importance table in [`test-3-update-data-all-features/try-3-half-ratio-smote/`](../../../test-3-update-data-all-features/try-3-half-ratio-smote/) (no test data used for selection). The remaining **7 features** are looped across all `2^7 = 128` subsets (`k = 0..7`).

## Cutoff Summary (`df.nlargest(5, col)`)

| Model | Source CSV | Selection Column | #5 Kept (Score) | #6 Dropped (Score) | Gap |
| --- | --- | --- | --- | --- | ---: |
| **Random Forest** | [`random_forest/feature_importance.csv`](../../../test-3-update-data-all-features/try-3-half-ratio-smote/random_forest/feature_importance.csv) | `final_importance` | `aerial_min_nils_proxy` (`0.0884`) | `center_corner_ratio` (`0.0737`) | `0.0147` |
| **Logistic Regression** | [`logistic_regression/feature_coefficients.csv`](../../../test-3-update-data-all-features/try-3-half-ratio-smote/logistic_regression/feature_coefficients.csv) | `abs_final_coef` | `aerial_min_nils_proxy` (`1.1392`) | `center_corner_count` (`0.9961`) | `0.1431` |
| **SVM** | [`svm/feature_importance.csv`](../../../test-3-update-data-all-features/try-3-half-ratio-smote/svm/feature_importance.csv) | `cv_perm_pr_auc_mean` | `aerial_min_nils_proxy` (`0.0079`) | `center_corner_ratio` (`0.0078`) | `0.0002` |
| **XGBoost** | [`xgboost/feature_importance.csv`](../../../test-3-update-data-all-features/try-3-half-ratio-smote/xgboost/feature_importance.csv) | `final_importance` | `center_line_width_p10` (`0.0441`) | `aerial_min_nils_proxy` (`0.0249`) | `0.0192` |
| **LightGBM** | [`lightgbm/feature_importance.csv`](../../../test-3-update-data-all-features/try-3-half-ratio-smote/lightgbm/feature_importance.csv) | `final_importance` | `aerial_min_nils_proxy` (`0.0363`) | `corner_to_wire_min_gap` (`0.0187`) | `0.0176` |

## Ranked Features per Model

### Random Forest — Gini / MDI importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `center_corner_count`, `dct_off_axis_energy_ratio`, `center_orientation_entropy`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_ratio` (`0.0737`), `corner_to_wire_min_gap` (`0.0600`), `center_gap_width_p10` (`0.0274`), `tip_to_side_min_clearance` (`0.0117`), `center_line_width_iqr` (`0.0048`), `center_line_width_p10` (`0.0030`), `center_iso_dense_gradient` (`0.0021`)

### Logistic Regression — Absolute standardized coefficient (`abs_final_coef`)

**Locked Top 5:** `center_gap_width_p10`, `min_concave_convex_dist`, `corner_to_wire_min_gap`, `center_orientation_entropy`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_count` (`0.9961`), `center_line_width_iqr` (`0.5480`), `dct_off_axis_energy_ratio` (`0.5224`), `center_corner_ratio` (`0.5128`), `center_line_width_p10` (`0.2190`), `tip_to_side_min_clearance` (`0.2020`), `center_iso_dense_gradient` (`0.1528`)

### SVM — Held-out 5-fold CV permutation drop in PR-AUC (`cv_perm_pr_auc_mean`, 10 repeats/fold)

**Locked Top 5:** `center_gap_width_p10`, `min_concave_convex_dist`, `dct_off_axis_energy_ratio`, `corner_to_wire_min_gap`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_ratio` (`0.0078`), `center_orientation_entropy` (`0.0061`), `center_line_width_iqr` (`0.0047`), `center_line_width_p10` (`0.0015`), `tip_to_side_min_clearance` (`0.0014`), `center_corner_count` (`-0.0019`), `center_iso_dense_gradient` (`-0.0023`)

> *Note:* Very narrow margin between #5 (`aerial_min_nils_proxy`, `0.0079`) and #6 (`center_corner_ratio`, `0.0078`); the subset loop still evaluates `center_corner_ratio` in half of all `128` combinations.

### XGBoost — Gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `center_corner_count`, `min_concave_convex_dist`, `center_orientation_entropy`, `dct_off_axis_energy_ratio`, `center_line_width_p10`

**Remaining 7 (for loop, ranked #6–#12):** `aerial_min_nils_proxy` (`0.0249`), `tip_to_side_min_clearance` (`0.0113`), `center_gap_width_p10` (`0.0097`), `corner_to_wire_min_gap` (`0.0093`), `center_line_width_iqr` (`0.0087`), `center_iso_dense_gradient` (`0.0034`), `center_corner_ratio` (`0.0028`)

### LightGBM — Normalized gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `center_corner_count`, `center_orientation_entropy`, `dct_off_axis_energy_ratio`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0187`), `center_line_width_iqr` (`0.0136`), `tip_to_side_min_clearance` (`0.0089`), `center_gap_width_p10` (`0.0084`), `center_line_width_p10` (`0.0056`), `center_corner_ratio` (`0.0036`), `center_iso_dense_gradient` (`0.0010`)
