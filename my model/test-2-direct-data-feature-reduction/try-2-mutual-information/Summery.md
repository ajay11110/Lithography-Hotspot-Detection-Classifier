### Mutual Information Result & Feature Removed

From [`mutual_info_scores.csv`](mutual_info_results/mutual_info_scores.csv), `center_line_width_iqr` had the lowest mutual information with `label` across all splits:

| Feature | `train_mi` | `test_mi` | `combined_mi` |
| --- | ---: | ---: | ---: |
| `center_line_width_iqr` | `0.0476` | `0.0083` | `0.0141` |

- **Removed feature:** `center_line_width_iqr` only (11 features kept, including `dct_off_axis_energy_ratio`).
- **Why:** It had the lowest MI score across every split (more than 3× lower than the next weakest feature on `train` and over 4× lower on `test`).

### All 5 Models — Official Test OOF-selected Threshold (12-feat → 11-feat)

| Model | Threshold | Recall (Δ) | Precision (Δ) |
| --- | --- | --- | --- |
| **Random Forest** | `0.83 → 0.80` | `0.9469 → 0.9558` (`+0.0088`) | `0.7329 → 0.6923` (`-0.0406`) |
| **Logistic Regression** | `0.91 → 0.76` | `0.9204 → 0.9602` (`+0.0398`) | `0.6154 → 0.5607` (`-0.0547`) |
| **SVM** | `0.84 → 0.75` | `0.9381 → 0.9425` (`+0.0044`) | `0.7186 → 0.6827` (`-0.0360`) |
| **XGBoost** | `0.96 → 0.88` | `0.9336 → 0.9646` (`+0.0310`) | `0.7226 → 0.6374` (`-0.0852`) |
| **LightGBM** | `0.78 → 0.69` | `0.9690 → 0.9690` (`0.0000`) | `0.6348 → 0.5967` (`-0.0381`) |

### Conclusion

Removing `center_line_width_iqr` by MI shifted every model's OOF threshold lower — boosting recall on 4 of 5 models (notably LogReg `+0.0398` and XGBoost `+0.0310`), but **all 5 models lost precision** (`-0.0360` to `-0.0852`), so it is a recall-for-precision trade-off rather than an overall win.
