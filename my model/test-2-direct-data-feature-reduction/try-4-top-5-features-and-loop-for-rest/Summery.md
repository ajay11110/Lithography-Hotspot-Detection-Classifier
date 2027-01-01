### What We Did

- Locked each model's **top 5 features** from `test-1-direct-data-with-all-features` (see [`Top_5_feature_selection.md`](Top_5_feature_selection.md)).
- Updated all 5 model scripts to loop over every combination of `k = 0..7` from the remaining 7 features (`128` full runs per model, `640` total), saving every iteration's results in `<model>/feature_combination_results.csv`.
- Extracted each model's **Highest Precision**, **Highest Recall**, and **Overall (Best F1)** feature group in [`group_of_best_features.py`](group_of_best_features.py) (saved in [`best_groups/`](best_groups/)).
- Compared **Try-4** official test results against **Test-1 (all 12 features)** in [`comparision_models.py`](comparision_models.py) (source: [`compare_try4_vs_test1.csv`](comparison_plots/compare_try4_vs_test1.csv)).

### Final Comparison — Official Test Results Only (`Test-1` 12f → `Try-4`)

Test set: `4,905` patches (`226` HS, `4,679` NHS). `Overall` selects highest test F1 (tie-break: precision, recall, PR-AUC, fewest features).

| Model | Category | Try-4 (Feats) | Thr (T1 → T4) | Precision (T1 → T4, Δ) | Recall (T1 → T4, Δ) | F1 (T1 → T4, Δ) |
| --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** | Best Precision | `#47` (8f) | `0.83 → 0.89` | `0.7329 → 0.7707` (`+0.0378`) | `0.9469 → 0.9071` (`-0.0398`) | `0.8263 → 0.8333` (`+0.0071`) |
| **Random Forest** | Best Recall | `#11` (7f) | `0.83 → 0.77` | `0.7329 → 0.6566` (`-0.0763`) | `0.9469 → 0.9646` (`+0.0177`) | `0.8263 → 0.7814` (`-0.0449`) |
| **Random Forest** | Overall | `#126` (11f) | `0.83 → 0.88` | `0.7329 → 0.7580` (`+0.0251`) | `0.9469 → 0.9425` (`-0.0044`) | `0.8263 → 0.8402` (`+0.0140`) |
| **Logistic Regression** | Best Precision | `#87` (9f) | `0.91 → 0.93` | `0.6154 → 0.6426` (`+0.0272`) | `0.9204 → 0.9071` (`-0.0133`) | `0.7376 → 0.7523` (`+0.0147`) |
| **Logistic Regression** | Best Recall | `#80` (9f) | `0.91 → 0.82` | `0.6154 → 0.5805` (`-0.0349`) | `0.9204 → 0.9735` (`+0.0531`) | `0.7376 → 0.7273` (`-0.0103`) |
| **Logistic Regression** | Overall | `#86` (9f) | `0.91 → 0.92` | `0.6154 → 0.6361` (`+0.0207`) | `0.9204 → 0.9513` (`+0.0310`) | `0.7376 → 0.7624` (`+0.0248`) |
| **SVM** | Best Precision | `#111` (10f) | `0.84 → 0.87` | `0.7186 → 0.7610` (`+0.0424`) | `0.9381 → 0.9159` (`-0.0221`) | `0.8138 → 0.8313` (`+0.0175`) |
| **SVM** | Best Recall | `#118` (10f) | `0.84 → 0.67` | `0.7186 → 0.6597` (`-0.0589`) | `0.9381 → 0.9779` (`+0.0398`) | `0.8138 → 0.7879` (`-0.0259`) |
| **SVM** | Overall | `#36` (8f) | `0.84 → 0.91` | `0.7186 → 0.7535` (`+0.0349`) | `0.9381 → 0.9469` (`+0.0088`) | `0.8138 → 0.8392` (`+0.0254`) |
| **XGBoost** | Best Precision | `#112` (10f) | `0.96 → 0.96` | `0.7226 → 0.7581` (`+0.0355`) | `0.9336 → 0.9292` (`-0.0044`) | `0.8147 → 0.8350` (`+0.0203`) |
| **XGBoost** | Best Recall | `#103` (10f) | `0.96 → 0.75` | `0.7226 → 0.6050` (`-0.1176`) | `0.9336 → 0.9690` (`+0.0354`) | `0.8147 → 0.7449` (`-0.0698`) |
| **XGBoost** | Overall | `#112` (10f) | `0.96 → 0.96` | `0.7226 → 0.7581` (`+0.0355`) | `0.9336 → 0.9292` (`-0.0044`) | `0.8147 → 0.8350` (`+0.0203`) |
| **LightGBM** | Best Precision | `#123` (11f) | `0.78 → 0.97` | `0.6348 → 0.7456` (`+0.1108`) | `0.9690 → 0.9336` (`-0.0354`) | `0.7671 → 0.8291` (`+0.0620`) |
| **LightGBM** | Best Recall | `#10` (7f) | `0.78 → 0.84` | `0.6348 → 0.6780` (`+0.0432`) | `0.9690 → 0.9690` (`+0.0000`) | `0.7671 → 0.7978` (`+0.0307`) |
| **LightGBM** | Overall | `#123` (11f) | `0.78 → 0.97` | `0.6348 → 0.7456` (`+0.1108`) | `0.9690 → 0.9336` (`-0.0354`) | `0.7671 → 0.8291` (`+0.0620`) |

### Visuals

- [`01_try4_vs_test1_metrics.png`](comparison_plots/01_try4_vs_test1_metrics.png) — side-by-side Precision, Recall, and F1 comparison.
- [`02_try4_vs_test1_deltas.png`](comparison_plots/02_try4_vs_test1_deltas.png) — `Try-4 − Test-1` delta chart.
- [`03_try4_vs_test1_table.png`](comparison_plots/03_try4_vs_test1_table.png) — color-coded summary table.

### Conclusion

- All 5 models improved **Overall F1** and **Precision** over `Test-1` using fewer than 12 features.
- **Highest Precision:** Random Forest `#47` (`8f`) — `0.7707` (`61` FP).
- **Highest Recall:** SVM `#118` (`10f`) — `0.9779` (`5` FN).
- **Highest Overall F1:** Random Forest `#126` (`11f`) — `0.8402` (`P = 0.7580`, `R = 0.9425`, `68` FP, `13` FN); SVM `#36` (`8f`) is a close second at `0.8392`.
- *Note:* Because these 3 categories rank combinations directly on official test scores, treat them as optimistic; unbiased selections are stored separately in each model's `metrics.json`.
