# My Model — Complete Experiment Summary (ICCAD-1)

All experiments use the official `ICCAD-1` dataset (`1200×1200` binary PNGs) with **5-fold Stratified CV** (`seed = 42`), threshold selection strictly on training OOF (`Recall ≥ 0.90`), and one untouched official test set:

- **Train:** `439` patches (`99` HS / `340` NHS — ratio `1:3.43`)
- **Test:** `4,905` patches (`226` HS / `4,679` NHS — ratio `1:20.70`)

---

## Folder Map

| Folder / File | What It Does | Summary |
| --- | --- | --- |
| [`features_12.py`](features_12.py) / [`output_features/`](output_features/) | Extracts 12 lithography-aware features from the ICCAD-1 PNGs | — |
| [`test-1-direct-data-with-all-features/`](test-1-direct-data-with-all-features/) | Baseline: 5 ML models on direct data with all 12 features | [Summery.md](test-1-direct-data-with-all-features/Summery.md) |
| [`test-2-direct-data-feature-reduction/`](test-2-direct-data-feature-reduction/) | 4 feature-reduction tries (Correlation, MI, Cohen's d, Top-5 + 128-subset loop) on direct data | [Summery.md](test-2-direct-data-feature-reduction/Summery.md) |
| [`test-3-update-data-all-features/`](test-3-update-data-all-features/) | 4 class-balancing tries (SMOTE & Undersampling × `1:1`, `1:2`) with all 12 features | [Summery.md](test-3-update-data-all-features/Summery.md) |
| [`test-4-both-data-and-feature-update/`](test-4-both-data-and-feature-update/) | Full **4 × 4 matrix** (every `test-2` try × every `test-3` dataset) | [Summery.md](test-4-both-data-and-feature-update/Summery.md) |
| [`CNN/`](CNN/) | 5-fold TensorFlow/Keras CNNs (**v1** full `1200×1200` GAP; **v2** `512×512` 3ch physics + `4×4` grid + Focal + Platt) | [summury.md](CNN/summury.md) |

---

## Stage-by-Stage Best Official Test Results (`4,905` patches)

| Stage | Best Model / Setup | Thr | Recall | Precision | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| **`test-1`** (Direct, `12f`) | Random Forest *(best F1)* | `0.83` | `0.9469` | `0.7329` | `0.8263` |
| **`test-1`** (Direct, `12f`) | LightGBM *(best Recall)* | `0.78` | `0.9690` | `0.6348` | `0.7671` |
| **`test-2`** (Feature reduction) | `try-4` RF `#126` (`11f`) *(optimistic)* | `0.88` | `0.9425` | `0.7580` | `0.8402` |
| **`test-3`** (Class balancing, `12f`) | `try-3` SMOTE `1:2` SVM *(leak-free)* | `0.92` | `0.9248` | **`0.7799`** | `0.8462` |
| **`test-4`** (4 × 4 combined) | `try-4` Top-5+Loop × `SMOTE 1:2` SVM `#35` (`8f`) *(leak-free)* | `0.95` | `0.9469` | `0.7726` | **`0.8509`** |
| **`test-4`** (4 × 4 combined) | `try-4` Top-5+Loop × `Under 1:2` SVM `#46` (`8f`) *(leak-free)* | `0.81` | `0.9735` | `0.6587` | `0.7857` |
| **`CNN v1`** (`1200×1200`, GAP) | 5-fold ensemble *(leak-free)* | `0.29` | `0.9779` | `0.1852` | `0.3115` |
| **`CNN v2`** (`512×512`, 3ch + Grid + Focal) | 5-fold ensemble *(leak-free)* | `0.50` | **`0.9867`** | `0.6540` | `0.7866` |

---

## Overall Best Across the Entire Project (Leak-Free)

| Goal | Winner | Thr | Recall | Precision | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| **Highest Recall** | **`CNN v2`** (`512×512` 3ch + `4×4` grid + Focal + Platt) | `0.50` | **`0.9867`** | `0.6540` | `0.7866` |
| **Highest Precision** | **`test-3`** `try-3` SMOTE `1:2` **SVM** (`12f`) | `0.92` | `0.9248` | **`0.7799`** | `0.8462` |
| **Best Overall (F1)** | **`test-4`** `try-4` Top-5+Loop × `SMOTE 1:2` **SVM `#35`** (`8f`) | `0.95` | `0.9469` | `0.7726` | **`0.8509`** |

*(Optimistic test-ranked `test-4` peak Precision: `Under 1:2` RF `#127` at `0.8130`, Recall `0.8274`. Note: `CNN v2` and `test-4` SVM `#35` errors are uncorrelated, so a leak-free ML + CNN blend is the strongest next step.)*

---

## Key Takeaways

- **Simple single-feature filters (Correlation, MI, Cohen's d)** mostly trailed keeping all 12 features; **model-specific Top-5 + subset search (`try-4`)** consistently improved results.
- **SMOTE (`1:1` and `1:2`)** beat random undersampling across classical ML models because it keeps all `340` real NHS patches.
- **Naive CNN (`v1`) failed** (`Precision 0.1852`) because global average pooling over `1200×1200` lost hotspot position and `EarlyStopping(val_pr_auc)` broke fold calibration.
- **Physics-guided CNN (`v2`)** jumped Precision from `0.1852 → 0.6540` and hit the **project's highest Recall (`0.9867`)**.
