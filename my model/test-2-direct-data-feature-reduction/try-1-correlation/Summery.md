### Correlation Result & Feature Removed

From [`correlation_pairs_bins.csv`](correlation_results/correlation_pairs_bins.csv), only one pair fell in the `0.9-1.0` bin across all splits:

| Feature 1 | Feature 2 | `train` `r` | `test` `r` | `combined` `r` |
| --- | --- | ---: | ---: | ---: |
| `center_orientation_entropy` | `dct_off_axis_energy_ratio` | `0.947` | `0.906` | `0.910` |

- **Removed feature:** `dct_off_axis_energy_ratio`
- **Why:** It was highly correlated (`|r| > 0.90`) with `center_orientation_entropy` and had the weaker correlation with `label` (`0.746` train / `0.389` test vs `0.834` train / `0.504` test).

### All 5 Models — Official Test OOF-selected Threshold (12-feat → 11-feat)

| Model | Threshold | Recall (Δ) | Precision (Δ) |
| --- | --- | --- | --- |
| **LightGBM** | `0.78 → 0.96` | `0.9690 → 0.9425` (`-0.0265`) | `0.6348 → 0.7370` (`+0.1022`) |
| **Random Forest** | `0.83 → 0.80` | `0.9469 → 0.9558` (`+0.0088`) | `0.7329 → 0.7059` (`-0.0270`) |
| **SVM** | `0.84 → 0.80` | `0.9381 → 0.9381` (`0.0000`) | `0.7186 → 0.6928` (`-0.0258`) |
| **XGBoost** | `0.96 → 0.96` | `0.9336 → 0.9292` (`-0.0044`) | `0.7226 → 0.7192` (`-0.0034`) |
| **Logistic Regression** | `0.91 → 0.93` | `0.9204 → 0.8053` (`-0.1150`) | `0.6154 → 0.5987` (`-0.0167`) |

### Conclusion

Correlation-based feature reduction is not a good choice for this dataset.
