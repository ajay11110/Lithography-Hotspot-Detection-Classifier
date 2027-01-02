import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "dataset" / "train_index.csv"
TEST_CSV = BASE_DIR / "dataset" / "test_index.csv"
OUT_DIR = BASE_DIR / "cnn_outputs_v2"

CROP_SIZE = 512      # 1:1 pixel scale around the 360x360 hotspot center
SHIFT_PX = 24        # train-only random shift cropped from full 1200x1200
BATCH_SIZE = 8
FOLDS = 5
EPOCHS = 40
LR = 5e-4
WD = 1e-4
TARGET_RECALL = 0.90
DEFAULT_THR = 0.50
THR_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
SEED = 42


def load_physics_crop(path_bytes, augment_flag):
    path = path_bytes.decode("utf-8") if isinstance(path_bytes, (bytes, np.bytes_)) else str(path_bytes)
    raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Failed to read: {path}")
    h, w = raw.shape
    dy = int(np.random.randint(-SHIFT_PX, SHIFT_PX + 1)) if augment_flag else 0
    dx = int(np.random.randint(-SHIFT_PX, SHIFT_PX + 1)) if augment_flag else 0
    y0 = max(0, min(h - CROP_SIZE, (h - CROP_SIZE) // 2 + dy))
    x0 = max(0, min(w - CROP_SIZE, (w - CROP_SIZE) // 2 + dx))
    crop = raw[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE]

    mask_u8 = (crop > 127).astype(np.uint8)
    mask = mask_u8.astype(np.float32)

    # Signed spacing/width map in [-1, 1]: resolves critical 10-60 px gaps and wires
    dt_fg = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 3)
    dt_bg = cv2.distanceTransform(1 - mask_u8, cv2.DIST_L2, 3)
    dist_map = np.tanh(dt_fg / 40.0) * mask - np.tanh(dt_bg / 40.0) * (1.0 - mask)

    # Corner response map in [0, 1]: highlights concave/convex corners
    harris = cv2.cornerHarris(mask, blockSize=3, ksize=3, k=0.04)
    corner = np.clip(np.abs(harris), 0.0, None)
    corner = np.tanh(corner / (np.percentile(corner, 99.5) + 1e-6))

    x = np.stack([mask, dist_map, corner], axis=-1).astype(np.float32)
    if augment_flag:
        if np.random.rand() < 0.5:
            x = np.flip(x, axis=1)
        if np.random.rand() < 0.5:
            x = np.flip(x, axis=0)
        k = int(np.random.randint(0, 4))
        if k:
            x = np.rot90(x, k=k, axes=(0, 1))
    return np.ascontiguousarray(x, dtype=np.float32)


def make_ds(df, shuffle=False, augment=False):
    paths = df["path"].to_numpy(dtype=str)
    labels = df["label"].to_numpy(dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)

    def _map(p, y):
        x = tf.numpy_function(load_physics_crop, [p, augment], tf.float32)
        x.set_shape((CROP_SIZE, CROP_SIZE, 3))
        return x, y

    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_cnn():
    reg = regularizers.l2(WD)
    model = models.Sequential([
        layers.Input(shape=(CROP_SIZE, CROP_SIZE, 3)),
        layers.Conv2D(24, 5, strides=2, padding="same", use_bias=False, kernel_regularizer=reg),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),   # 512 -> 128
        layers.Conv2D(48, 3, padding="same", use_bias=False, kernel_regularizer=reg),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),   # 128 -> 64
        layers.Conv2D(96, 3, padding="same", use_bias=False, kernel_regularizer=reg),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),   # 64 -> 32
        layers.Conv2D(128, 3, padding="same", use_bias=False, kernel_regularizer=reg),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),   # 32 -> 16
        # 4x4 spatial max-pool grid keeps peak defect signal AND position (unlike GAP)
        layers.MaxPooling2D(4),                                               # 16 -> 4
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(64, activation="relu", kernel_regularizer=reg),
        layers.Dropout(0.4),
        layers.Dense(1, activation=None, dtype="float32"),                    # raw logits
    ])
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=LR, weight_decay=WD),
        loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0, alpha=0.75, apply_class_balancing=True, from_logits=True),
        metrics=[tf.keras.metrics.AUC(curve="PR", from_logits=True, name="pr_auc"),
                 tf.keras.metrics.AUC(curve="ROC", from_logits=True, name="roc_auc")],
    )
    return model


def calibrate_oof(oof_logits, y_train, splits, test_logits):
    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    for tr_idx, va_idx in splits:
        cal = LogisticRegression(C=10.0)
        cal.fit(oof_logits[tr_idx, None], y_train[tr_idx])
        oof_probs[va_idx] = cal.predict_proba(oof_logits[va_idx, None])[:, 1]
    final_cal = LogisticRegression(C=10.0)
    final_cal.fit(oof_logits[:, None], y_train)
    test_probs = final_cal.predict_proba(test_logits[:, None])[:, 1]
    return oof_probs, test_probs, {"coef": float(final_cal.coef_[0, 0]), "intercept": float(final_cal.intercept_[0])}


def get_metrics(y_true, probs, thr):
    pred = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp) if (tn + fp) else 0.0),
        "fpr": float(fp / (fp + tn) if (fp + tn) else 0.0),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def pick_threshold(y_true, probs):
    sweep = pd.DataFrame([
        {k: m[k] for k in ("threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn")}
        for m in (get_metrics(y_true, probs, float(t)) for t in THR_GRID)
    ])
    ok = sweep[sweep["recall"] >= TARGET_RECALL]
    pool = sweep[np.isclose(sweep["f1"], sweep["f1"].max())] if ok.empty else ok[np.isclose(ok["precision"], ok["precision"].max())]
    if not ok.empty:
        pool = pool[np.isclose(pool["f1"], pool["f1"].max())]
    return float(pool["threshold"].to_numpy()[len(pool) // 2]), sweep


def main():
    if tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    test_ds = make_ds(test_df)

    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = list(skf.split(train_df, y_train))
    oof_logits = np.zeros(len(y_train), dtype=np.float64)
    test_logits_folds = np.zeros((FOLDS, len(y_test)), dtype=np.float64)
    fold_details = []

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + fold)
        np.random.seed(SEED + fold)
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)

        model = build_cnn()
        cb = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=4, min_lr=1e-5),
        ]
        print(f"\n--- Fold {fold}/{FOLDS} (train={len(tr_df)}, val={len(va_df)}) ---")
        model.fit(make_ds(tr_df, shuffle=True, augment=True), validation_data=make_ds(va_df), epochs=EPOCHS, callbacks=cb, verbose=2)
        model.save(OUT_DIR / f"fold_{fold}.keras")

        va_logits = model.predict(make_ds(va_df), verbose=0).ravel().astype(np.float64)
        oof_logits[va_idx] = va_logits
        va_probs = 1.0 / (1.0 + np.exp(-va_logits))
        m = get_metrics(y_train[va_idx], va_probs, DEFAULT_THR)
        m["fold"] = fold
        fold_details.append(m)
        print(f"Fold {fold} val: ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} logit_med_HS={np.median(va_logits[y_train[va_idx]==1]):+.2f}")

    # Single pass over test_ds for all 5 saved fold models (5x less CPU preprocessing)
    fold_models = [tf.keras.models.load_model(OUT_DIR / f"fold_{f}.keras", compile=False) for f in range(1, FOLDS + 1)]
    test_logits_chunks = [[] for _ in range(FOLDS)]
    for bx, _ in test_ds:
        for i, fm in enumerate(fold_models):
            test_logits_chunks[i].append(fm(bx, training=False).numpy().ravel())
    for i in range(FOLDS):
        test_logits_folds[i] = np.concatenate(test_logits_chunks[i]).astype(np.float64)

    # Leak-free Platt calibration across pooled OOF logits -> averaged test logits
    oof_probs, test_probs, cal_params = calibrate_oof(oof_logits, y_train, splits, test_logits_folds.mean(axis=0))

    cv_summary = {
        k: {"mean": float(np.mean([m[k] for m in fold_details])), "std": float(np.std([m[k] for m in fold_details]))}
        for k in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")
    }
    oof_default = get_metrics(y_train, oof_probs, DEFAULT_THR)
    oof_thr, sweep_df = pick_threshold(y_train, oof_probs)
    oof_selected = get_metrics(y_train, oof_probs, oof_thr)
    test_default = get_metrics(y_test, test_probs, DEFAULT_THR)
    test_selected = get_metrics(y_test, test_probs, oof_thr)

    print(f"\nOOF  (thr={oof_thr:.2f}): R={oof_selected['recall']:.4f} P={oof_selected['precision']:.4f} F1={oof_selected['f1']:.4f} PR-AUC={oof_selected['pr_auc']:.4f}")
    print(f"TEST (thr={oof_thr:.2f}): R={test_selected['recall']:.4f} P={test_selected['precision']:.4f} F1={test_selected['f1']:.4f} PR-AUC={test_selected['pr_auc']:.4f} ROC-AUC={test_selected['roc_auc']:.4f} FP={test_selected['fp']} FN={test_selected['fn']}")

    payload = {
        "crop_size": CROP_SIZE, "channels": ["mask", "signed_dist_tanh40", "harris_corner"],
        "loss": "BinaryFocalCrossentropy(gamma=2.0, alpha=0.75, apply_class_balancing=True)",
        "calibration": cal_params, "batch_size": BATCH_SIZE, "cv_folds": FOLDS, "epochs_max": EPOCHS,
        "target_recall": TARGET_RECALL, "cv_fold_summary": cv_summary, "cv_folds_detail": fold_details,
        "oof_default": oof_default, "oof_selected": oof_selected,
        "test_default": test_default, "test_selected": test_selected,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sweep_df.to_csv(OUT_DIR / "oof_threshold_sweep.csv", index=False)
    pd.DataFrame({"file": test_df["file"], "label": y_test, "logit_hs": test_logits_folds.mean(axis=0), "prob_hs": test_probs,
                  "pred_default_050": (test_probs >= DEFAULT_THR).astype(int), "pred_oof_threshold": (test_probs >= oof_thr).astype(int)}).to_csv(OUT_DIR / "test_predictions.csv", index=False)
    pd.DataFrame({"file": train_df["file"], "label": y_train, "logit_hs": oof_logits, "prob_hs": oof_probs}).to_csv(OUT_DIR / "oof_predictions.csv", index=False)
    print(f"Saved v2 outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
