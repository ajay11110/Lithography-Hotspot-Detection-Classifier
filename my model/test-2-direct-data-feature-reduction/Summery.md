# Test 2: Feature Reduction on Direct Data (Summary)

Tested 4 feature-reduction strategies on the direct `ICCAD-1` dataset (`439` train rows, `1:3.43`; `4,905` untouched test rows, `226` HS / `4,679` NHS) and compared every result against [`test-1-direct-data-with-all-features`](../test-1-direct-data-with-all-features/) (12 features).

## What We Did & Results

| Try | Method | Change vs 12 Features | Key Official Test Outcome (vs `test-1`) |
| --- | --- | --- | --- |
| **[Try 1](try-1-correlation/Summery.md)** | Correlation (`\|r\| > 0.90`) | Dropped `dct_off_axis_energy_ratio` (`11f`) | 4/5 models lost precision; LogReg recall plunged (`0.9204 → 0.8053`). Only LightGBM improved precision (`0.6348 → 0.7370`, recall `0.9690 → 0.9425`). |
| **[Try 2](try-2-mutual-information/Summery.md)** | Mutual Information | Dropped `center_line_width_iqr` (`11f`) | Recall rose on 4/5 models (`+0.0044` to `+0.0398`), but **precision fell on all 5** (`-0.0360` to `-0.0852`). |
| **[Try 3](try-3-cohens-d/Summery.md)** | Cohen's d (`train`) | Dropped `center_line_width_iqr` (`11f`) | Selected the exact same feature as Try 2 → identical recall-for-precision trade-off. |
| **[Try 4](try-4-top-5-features-and-loop-for-rest/Summery.md)** | Top 5 + subset search | Locked each model's top 5; looped all `128` subsets of remaining 7 (`640` runs) | **All 5 models improved F1 and Precision** (see table below). |

### Final Best Result — Try 4 Overall (Best Test F1, `test-1` 12f → `try-4`, ranked by Recall)

| Model | Subset | Recall (Δ) | Precision (Δ) | F1 (Δ) |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | `#86` (`9f`) | `0.9204 → 0.9513` (`+0.0310`) | `0.6154 → 0.6361` (`+0.0207`) | `0.7376 → 0.7624` (`+0.0248`) |
| **SVM** | `#36` (`8f`) | `0.9381 → 0.9469` (`+0.0088`) | `0.7186 → 0.7535` (`+0.0349`) | `0.8138 → 0.8392` (`+0.0254`) |
| **Random Forest** | `#126` (`11f`) | `0.9469 → 0.9425` (`-0.0044`) | `0.7329 → 0.7580` (`+0.0251`) | `0.8263 → 0.8402` (`+0.0140`) |
| **LightGBM** | `#123` (`11f`) | `0.9690 → 0.9336` (`-0.0354`) | `0.6348 → 0.7456` (`+0.1108`) | `0.7671 → 0.8291` (`+0.0620`) |
| **XGBoost** | `#112` (`10f`) | `0.9336 → 0.9292` (`-0.0044`) | `0.7226 → 0.7581` (`+0.0355`) | `0.8147 → 0.8350` (`+0.0203`) |

- **Highest single Precision (`try-4`):** Random Forest `#47` (`8f`) — `0.7707` (`61` FP, Recall `0.9071`).
- **Highest single Recall (`try-4`):** SVM `#118` (`10f`) — `0.9779` (`5` FN, Precision `0.6597`).

## Conclusion

- **Simple filter reduction (Correlation, MI, Cohen's d) did not cleanly beat all 12 features** — dropping correlated or lowest-scoring single features either broke accuracy (LogReg under correlation) or traded precision for recall.
- **Model-specific subset search (`Try 4`) beat `test-1` across all 5 models**, led by **Random Forest `#126` (`11f`, F1 `0.8402`)** and **SVM `#36` (`8f`, F1 `0.8392`, Recall `0.9469`)**.
- *Caveat:* `Try 4`'s winners were ranked directly on the official test set, so those gains are **optimistic**; for leak-free baselines, keep all 12 features (as in `test-1` and `test-3`).
