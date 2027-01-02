# CNN Summary (ICCAD-1)

## 1. What We Are Doing

Building a **binary CNN** (`HS = 1`, `NHS = 0`) in TensorFlow/Keras on the official `ICCAD-1` PNG dataset (`439` train: `99` HS / `340` NHS, ratio `1:3.43`; `4,905` untouched test: `226` HS / `4,679` NHS, ratio `1:20.70`, all `1200×1200` binary grayscale):

- Instead of flattening `1.44M` pixels into a huge CSV (`~20–28 GB`, OOM crash), we keep the original PNGs (`11.71 MB` zipped in [`iccad1.zip`](iccad1.zip)) and stream them in batches using tiny index CSVs ([`dataset/train_index.csv`](dataset/train_index.csv), [`dataset/test_index.csv`](dataset/test_index.csv)).
- Training uses **5-fold Stratified CV** (`seed=42`, same split as `test-1`–`test-4`) on Google Colab T4 GPU ([`iccad1_cnn_colab.ipynb`](iccad1_cnn_colab.ipynb); local mirror [`cnn_v2.py`](cnn_v2.py)).
- The decision threshold is chosen **strictly on pooled OOF probabilities** (`Recall ≥ 0.90`, max Precision, tie-break F1) — never on the test set.
- Official test evaluation averages the 5 saved fold models once.

---

## 2. Version 1 → Problems → How Version 2 Solved Them

### What Version 1 Did ([`cnn_v1.py`](cnn_v1.py), [`iccad1_cnn_v1_colab.ipynb`](iccad1_cnn_v1_colab.ipynb), [`cnn_outputs/`](cnn_outputs/))
- Full `1200×1200×1` raw binary mask input, `stride=2` first conv, 5 conv blocks → **`GlobalAveragePooling2D()`** → `Dropout(0.4)` → `Dense(1, sigmoid)`.
- `Adam(1e-3)`, `binary_crossentropy`, `class_weight`, flips + 90° rotations, `EarlyStopping(monitor="val_pr_auc")`, raw fold-probability averaging.

### Version 1 Results (Official Test, `4,905` patches)
- **Recall:** `0.9779` (`97.79%`, `221/226` caught, `5` FN)
- **Precision:** `0.1852` (`18.52%`, `972` FP)
- *(Threshold `0.29` chosen on OOF)*

### Problems in v1 & How Version 2 Solved Them

| Problem in v1 | Fix in Version 2 |
| --- | --- |
| **`GlobalAveragePooling2D()` threw away position** — dense safe shapes near the edges of `1200×1200` NHS patches fooled the CNN (worst FP had center density `0.408`). | **`512×512` 1:1 center-crop** around the `360×360` core (`center_frac=0.30` from `features_12.py`), train-only `±24 px` shift, and a **`4×4` spatial `MaxPooling2D` grid → `Flatten()` → `Dense(64)`** head. |
| **Raw binary mask only** — CNN had to rediscover gap widths & corners from only `~79` HS per fold. | **3 physics channels:** `[binary mask, signed tanh distance map (dt/40), Harris corner map]`. |
| **Easy background dominated loss & overfitting.** | **`BinaryFocalCrossentropy(gamma=2.0, alpha=0.75, apply_class_balancing=True, from_logits=True)`** + **`AdamW(lr=5e-4, weight_decay=1e-4)`** + L2 (`1e-4`). |
| **`EarlyStopping(val_pr_auc)` stopped folds uncalibrated** (Fold 2 HS median `0.957` vs Fold 5 `0.432`), pulling OOF threshold down to `0.29`. | **`EarlyStopping(monitor="val_loss")`** + **`ReduceLROnPlateau(val_loss)`** + **leak-free inner-CV Platt scaling** (`LogisticRegression`) on pooled OOF logits → averaged test logits. |

---

## 3. Version 2 Results ([`cnn_outputs_v2/`](cnn_outputs_v2/))

Official test set (`4,905` patches, leak-free OOF threshold `0.50`):

- **Recall:** **`0.9867`** (`98.67%`) — *up from `0.9779` in v1*
- **Precision:** **`0.6540`** (`65.40%`) — *up from `0.1852` in v1*
- **F1:** **`0.7866`**

---

## 4. Comparison: CNN v2 vs `test-1` and Best Recall of `test-4`

Official test set (`4,905` patches: `226` HS / `4,679` NHS):

| Model | Thr | Recall | Precision | F1 |
| --- | ---: | ---: | ---: | ---: |
| **`CNN v2` (leak-free OOF)** | `0.50` | **`0.9867`** | `0.6540` | `0.7866` |
| `test-1` LightGBM (best Recall in `test-1`) | `0.78` | `0.9690` | `0.6348` | `0.7671` |
| `test-1` Random Forest (best F1 in `test-1`) | `0.83` | `0.9469` | **`0.7329`** | **`0.8263`** |
| `test-4` `try-4/Under 1:2` SVM `#46` (best **leak-free** Recall) | `0.81` | `0.9735` | `0.6587` | `0.7857` |
| `test-4` `try-4/Under 1:2` SVM `#18` (best **optimistic** Recall) | `0.87` | `0.9823` | `0.6549` | `0.7858` |

### Key Takeaways
- **vs `test-1` LightGBM (best Recall):** CNN v2 wins on Recall (`+0.0177`), Precision (`+0.0192`), and F1 (`+0.0195`).
- **vs `test-1` Random Forest (best F1):** CNN v2 raises Recall by **`+0.0398`**, with lower Precision (`0.6540` vs `0.7329`) and F1 (`0.7866` vs `0.8263`).
- **vs `test-4` best Recall (`SVM #46` leak-free / `SVM #18` optimistic):** CNN v2 is the **new #1 Recall (`0.9867`)** and slightly higher on F1 (`+0.0009` / `+0.0008`) at essentially the same Precision (`0.6540` vs `0.6587` / `0.6549`).

*Plots & CSV:* [`comparison_plots/cnn_vs_ml_summary.csv`](comparison_plots/cnn_vs_ml_summary.csv), [`comparison_plots/01_metrics_comparison.png`](comparison_plots/01_metrics_comparison.png), [`comparison_plots/02_pr_roc_overlay.png`](comparison_plots/02_pr_roc_overlay.png).
