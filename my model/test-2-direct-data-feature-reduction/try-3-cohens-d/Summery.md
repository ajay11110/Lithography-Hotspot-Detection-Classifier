### Cohen's d Result & Feature Removed

From [`cohens_d_scores.csv`](cohens_d_results/cohens_d_scores.csv), `center_line_width_iqr` had the lowest `|Cohen's d|` on `train`:

| Feature | `train_d` (`abs`) | `test_d` (`abs`) | `combined_d` (`abs`) |
| --- | ---: | ---: | ---: |
| `center_line_width_iqr` | `0.6351` (`0.6351`) | `0.3812` (`0.3812`) | `0.4119` (`0.4119`) |

- **Removed feature:** `center_line_width_iqr` only (11 features kept, including `dct_off_axis_energy_ratio`).
- **Why:** Lowest `|Cohen's d|` on the leak-free `train` split (same feature chosen by MI in `try-2-mutual-information`). Note: `center_gap_width_p10` dropped to the lowest `|d|` on `test` (`0.1420`) and `combined` (`0.1403`), but scored `0.8598` on `train`.

### All 5 Models — Official Test OOF-selected Threshold (12-feat → 11-feat)

| Model | Threshold | Recall (Δ) | Precision (Δ) |
| --- | --- | --- | --- |
| **Random Forest** | `0.83 → 0.80` | `0.9469 → 0.9558` (`+0.0088`) | `0.7329 → 0.6923` (`-0.0406`) |
| **Logistic Regression** | `0.91 → 0.76` | `0.9204 → 0.9602` (`+0.0398`) | `0.6154 → 0.5607` (`-0.0547`) |
| **SVM** | `0.84 → 0.75` | `0.9381 → 0.9425` (`+0.0044`) | `0.7186 → 0.6827` (`-0.0360`) |
| **XGBoost** | `0.96 → 0.88` | `0.9336 → 0.9646` (`+0.0310`) | `0.7226 → 0.6374` (`-0.0852`) |
| **LightGBM** | `0.78 → 0.69` | `0.9690 → 0.9690` (`0.0000`) | `0.6348 → 0.5967` (`-0.0381`) |

### Conclusion

Using `train` `|Cohen's d|` selects the exact same weakest feature as MI (`center_line_width_iqr`), giving the same recall-for-precision trade-off (higher recall on 4 of 5 models, lower precision on all 5).
