# Top 5 Feature Selection per Model — SMOTE 1:1

Each model locks its own **top 5 features** selected strictly from its saved training-set importance table in [`test-3-update-data-all-features/try-1-equal-ratio-smote/`](../../../test-3-update-data-all-features/try-1-equal-ratio-smote/) (no test data used for selection). The remaining **7 features** are looped across all `2^7 = 128` subsets (`k = 0..7`).

## Cutoff Summary (`df.nlargest(5, col)`)

| Model | Source CSV | Selection Column | #5 Kept (Score) | #6 Dropped (Score) | Gap |
| --- | --- | --- | --- | --- | ---: |
| **Random Forest** | [`random_forest/feature_importance.csv`](../../../test-3-update-data-all-features/try-1-equal-ratio-smote/random_forest/feature_importance.csv) | `final_importance` | `aerial_min_nils_proxy` (`0.1133`) | `center_corner_ratio` (`0.0628`) | `0.0506` |
| **Logistic Regression** | [`logistic_regression/feature_coefficients.csv`](../../../test-3-update-data-all-features/try-1-equal-ratio-smote/logistic_regression/feature_coefficients.csv) | `abs_final_coef` | `aerial_min_nils_proxy` (`1.2693`) | `center_corner_count` (`1.0965`) | `0.1728` |
| **SVM** | [`svm/feature_importance.csv`](../../../test-3-update-data-all-features/try-1-equal-ratio-smote/svm/feature_importance.csv) | `cv_perm_pr_auc_mean` | `corner_to_wire_min_gap` (`0.0113`) | `center_corner_ratio` (`0.0094`) | `0.0019` |
| **XGBoost** | [`xgboost/feature_importance.csv`](../../../test-3-update-data-all-features/try-1-equal-ratio-smote/xgboost/feature_importance.csv) | `final_importance` | `center_line_width_p10` (`0.0395`) | `aerial_min_nils_proxy` (`0.0230`) | `0.0165` |
| **LightGBM** | [`lightgbm/feature_importance.csv`](../../../test-3-update-data-all-features/try-1-equal-ratio-smote/lightgbm/feature_importance.csv) | `final_importance` | `center_orientation_entropy` (`0.0204`) | `corner_to_wire_min_gap` (`0.0143`) | `0.0061` |

## Ranked Features per Model

### Random Forest — Gini / MDI importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `center_corner_count`, `center_orientation_entropy`, `dct_off_axis_energy_ratio`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_ratio` (`0.0628`), `corner_to_wire_min_gap` (`0.0574`), `center_gap_width_p10` (`0.0293`), `tip_to_side_min_clearance` (`0.0091`), `center_line_width_iqr` (`0.0045`), `center_line_width_p10` (`0.0042`), `center_iso_dense_gradient` (`0.0016`)

### Logistic Regression — Absolute standardized coefficient (`abs_final_coef`)

**Locked Top 5:** `center_gap_width_p10`, `min_concave_convex_dist`, `corner_to_wire_min_gap`, `center_orientation_entropy`, `aerial_min_nils_proxy`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_count` (`1.0965`), `dct_off_axis_energy_ratio` (`0.5651`), `center_line_width_iqr` (`0.5551`), `center_corner_ratio` (`0.4505`), `center_line_width_p10` (`0.3127`), `tip_to_side_min_clearance` (`0.2566`), `center_iso_dense_gradient` (`0.1571`)

### SVM — Held-out 5-fold CV permutation drop in PR-AUC (`cv_perm_pr_auc_mean`, 10 repeats/fold)

**Locked Top 5:** `center_gap_width_p10`, `min_concave_convex_dist`, `dct_off_axis_energy_ratio`, `aerial_min_nils_proxy`, `corner_to_wire_min_gap`

**Remaining 7 (for loop, ranked #6–#12):** `center_corner_ratio` (`0.0094`), `center_orientation_entropy` (`0.0068`), `center_line_width_iqr` (`0.0050`), `center_line_width_p10` (`0.0026`), `tip_to_side_min_clearance` (`0.0017`), `center_iso_dense_gradient` (`0.0002`), `center_corner_count` (`-0.0007`)

> *Note:* Very narrow margin between #5 (`corner_to_wire_min_gap`, `0.0113`) and #6 (`center_corner_ratio`, `0.0094`); the subset loop still evaluates `center_corner_ratio` in half of all `128` combinations.

### XGBoost — Gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `center_corner_count`, `center_orientation_entropy`, `min_concave_convex_dist`, `dct_off_axis_energy_ratio`, `center_line_width_p10`

**Remaining 7 (for loop, ranked #6–#12):** `aerial_min_nils_proxy` (`0.0230`), `tip_to_side_min_clearance` (`0.0107`), `center_gap_width_p10` (`0.0094`), `center_line_width_iqr` (`0.0080`), `corner_to_wire_min_gap` (`0.0076`), `center_corner_ratio` (`0.0017`), `center_iso_dense_gradient` (`0.0016`)

### LightGBM — Normalized gain importance (`final_importance`, sums to 1)

**Locked Top 5:** `min_concave_convex_dist`, `center_corner_count`, `aerial_min_nils_proxy`, `dct_off_axis_energy_ratio`, `center_orientation_entropy`

**Remaining 7 (for loop, ranked #6–#12):** `corner_to_wire_min_gap` (`0.0143`), `center_line_width_iqr` (`0.0109`), `center_gap_width_p10` (`0.0108`), `tip_to_side_min_clearance` (`0.0102`), `center_corner_ratio` (`0.0023`), `center_line_width_p10` (`0.0022`), `center_iso_dense_gradient` (`0.0003`)
