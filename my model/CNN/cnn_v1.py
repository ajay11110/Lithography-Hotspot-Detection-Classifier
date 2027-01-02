import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf
from tensorflow.keras import layers, models

BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "dataset" / "train_index.csv"
TEST_CSV = BASE_DIR / "dataset" / "test_index.csv"
OUT_DIR = BASE_DIR / "cnn_outputs"

IMG_SIZE = 1200
BATCH_SIZE = 8
FOLDS = 5
EPOCHS = 40
LR = 1e-3
TARGET_RECALL = 0.90
DEFAULT_THR = 0.50
THR_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
SEED = 42


def make_ds(df, shuffle=False, augment=False):
    paths = df["path"].to_numpy(dtype=str)
    labels = df["label"].to_numpy(dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)

    def load(path, y):
        img = tf.image.decode_png(tf.io.read_file(path), channels=1)
        img = tf.cast(img, tf.float32) / 255.0
        if augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            k = tf.random.uniform((), 0, 4, dtype=tf.int32)
            img = tf.image.rot90(img, k=k)
        return img, y

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_cnn():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.Conv2D(16, 5, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(), layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid", dtype="float32"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="ROC", name="roc_auc"), tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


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
    oof_probs = np.zeros(len(y_train), dtype=np.float32)
    test_probs_folds = np.zeros((FOLDS, len(y_test)), dtype=np.float32)
    fold_details = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_df, y_train), start=1):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + fold)
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        n_hs = int((tr_df["label"] == 1).sum())
        n_nhs = int((tr_df["label"] == 0).sum())
        cw = {0: len(tr_df) / (2.0 * n_nhs), 1: len(tr_df) / (2.0 * n_hs)}

        model = build_cnn()
        cb = [
            tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=8, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=4, min_lr=1e-5),
        ]
        print(f"\n--- Fold {fold}/{FOLDS} (train={len(tr_df)}, val={len(va_df)}) ---")
        model.fit(make_ds(tr_df, shuffle=True, augment=True), validation_data=make_ds(va_df), epochs=EPOCHS, class_weight=cw, callbacks=cb, verbose=2)
        model.save(OUT_DIR / f"fold_{fold}.keras")

        va_probs = model.predict(make_ds(va_df), verbose=0).ravel()
        oof_probs[va_idx] = va_probs
        m = get_metrics(y_train[va_idx], va_probs, DEFAULT_THR)
        m["fold"] = fold
        fold_details.append(m)
        print(f"Fold {fold} val: ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} R={m['recall']:.4f} P={m['precision']:.4f} F1={m['f1']:.4f}")

        test_probs_folds[fold - 1] = model.predict(test_ds, verbose=0).ravel()

    cv_summary = {
        k: {"mean": float(np.mean([m[k] for m in fold_details])), "std": float(np.std([m[k] for m in fold_details]))}
        for k in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")
    }
    oof_default = get_metrics(y_train, oof_probs, DEFAULT_THR)
    oof_thr, sweep_df = pick_threshold(y_train, oof_probs)
    oof_selected = get_metrics(y_train, oof_probs, oof_thr)

    test_probs = test_probs_folds.mean(axis=0)
    test_default = get_metrics(y_test, test_probs, DEFAULT_THR)
    test_selected = get_metrics(y_test, test_probs, oof_thr)

    print(f"\nOOF  (thr={oof_thr:.2f}): R={oof_selected['recall']:.4f} P={oof_selected['precision']:.4f} F1={oof_selected['f1']:.4f} PR-AUC={oof_selected['pr_auc']:.4f}")
    print(f"TEST (thr={oof_thr:.2f}): R={test_selected['recall']:.4f} P={test_selected['precision']:.4f} F1={test_selected['f1']:.4f} PR-AUC={test_selected['pr_auc']:.4f} ROC-AUC={test_selected['roc_auc']:.4f} FP={test_selected['fp']} FN={test_selected['fn']}")

    payload = {
        "img_size": IMG_SIZE, "batch_size": BATCH_SIZE, "cv_folds": FOLDS, "epochs_max": EPOCHS,
        "target_recall": TARGET_RECALL, "cv_fold_summary": cv_summary, "cv_folds_detail": fold_details,
        "oof_default": oof_default, "oof_selected": oof_selected,
        "test_default": test_default, "test_selected": test_selected,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sweep_df.to_csv(OUT_DIR / "oof_threshold_sweep.csv", index=False)
    pd.DataFrame({"file": test_df["file"] if "file" in test_df else test_df["path"], "label": y_test, "prob_hs": test_probs,
                  "pred_default_050": (test_probs >= DEFAULT_THR).astype(int), "pred_oof_threshold": (test_probs >= oof_thr).astype(int)}).to_csv(OUT_DIR / "test_predictions.csv", index=False)
    pd.DataFrame({"file": train_df["file"] if "file" in train_df else train_df["path"], "label": y_train, "prob_hs": oof_probs}).to_csv(OUT_DIR / "oof_predictions.csv", index=False)
    print(f"Saved v1 outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
