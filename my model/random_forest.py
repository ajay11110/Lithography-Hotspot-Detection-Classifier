"""Random Forest classifier for ICCAD-2012 (12-feature) hotspot detection.

Uses the official train/test split without modifying test data or leaking test
labels into training, cross-validation, or threshold selection.

Outputs are written to ``my model/outputs/random_forest/``:
    - rf_model.joblib          Trained model bundle (model, features, threshold)
    - metrics.json             CV, OOF, and test metrics
    - feature_importance.csv   CV (mean/std) and final Gini feature importances
    - oof_threshold_sweep.csv  Precision/recall/F1 sweep on train OOF predictions
    - test_predictions.csv     Per-sample test probabilities and predictions
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = BASE_DIR / "outputs"
TRAIN_CSV = OUTPUT_ROOT / "iccad1_train_12features.csv"
TEST_CSV = OUTPUT_ROOT / "iccad1_test_12features.csv"
RUN_DIR = OUTPUT_ROOT / "random_forest"

LABEL_COL = "label"
META_COLS = ("file", "split")
FEATURE_COLS = [
    "center_corner_count",
    "center_corner_ratio",
    "min_concave_convex_dist",
    "center_gap_width_p10",
    "corner_to_wire_min_gap",
    "center_line_width_p10",
    "center_line_width_iqr",
    "tip_to_side_min_clearance",
    "center_iso_dense_gradient",
    "center_orientation_entropy",
    "dct_off_axis_energy_ratio",
    "aerial_min_nils_proxy",
]

RANDOM_STATE = 42
CV_FOLDS = 5
TARGET_RECALL = 0.90
DEFAULT_THRESHOLD = 0.50
THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)

RF_PARAMS = {
    "n_estimators": 500,
    "max_depth": 10,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def load_dataset(path: Path, name: str) -> pd.DataFrame:
    """Load and validate a feature CSV."""
    if not path.exists():
        raise FileNotFoundError(f"{name} CSV not found: {path}")

    df = pd.read_csv(path)
    required = list(META_COLS) + FEATURE_COLS + [LABEL_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} CSV missing columns: {missing}")

    values = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    if np.isnan(values).any() or np.isinf(values).any():
        raise ValueError(f"{name} CSV contains NaN or infinite feature values.")

    labels = set(df[LABEL_COL].unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{name} CSV has unexpected labels: {sorted(labels)}")

    return df


def summarize_split(df: pd.DataFrame, name: str) -> dict:
    """Print and return basic split statistics."""
    y = df[LABEL_COL].to_numpy()
    hs_count = int((y == 1).sum())
    nhs_count = int((y == 0).sum())
    dup_rows = int(df.duplicated(subset=FEATURE_COLS).sum())
    unique_rows = len(df) - dup_rows
    ratio = nhs_count / hs_count if hs_count else float("inf")

    print(
        f"{name}: rows={len(df)}, HS={hs_count}, NHS={nhs_count}, "
        f"ratio=1:{ratio:.2f}, unique_feature_rows={unique_rows}, duplicate_rows={dup_rows}"
    )
    return {
        "rows": len(df),
        "hs_count": hs_count,
        "nhs_count": nhs_count,
        "imbalance_ratio_nhs_per_hs": round(ratio, 4),
        "unique_feature_rows": unique_rows,
        "duplicate_feature_rows": dup_rows,
    }


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    """Compute binary classification metrics at a given probability threshold."""
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def print_metrics(title: str, metrics: dict) -> None:
    """Print metrics in a compact plain format."""
    print(f"\n{title} (threshold={metrics['threshold']:.2f})")
    print(
        f"  ROC-AUC={metrics['roc_auc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
        f"Accuracy={metrics['accuracy']:.4f}"
    )
    print(
        f"  Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}  "
        f"F1={metrics['f1']:.4f}  Specificity={metrics['specificity']:.4f}  FPR={metrics['fpr']:.4f}"
    )
    print(
        f"  Confusion Matrix -> TN={metrics['tn']}  FP={metrics['fp']}  "
        f"FN={metrics['fn']}  TP={metrics['tp']}"
    )


def run_cross_validation(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """Run stratified k-fold CV on training data and collect OOF probabilities."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    fold_metrics: list[dict] = []
    fold_importances = np.zeros((CV_FOLDS, len(FEATURE_COLS)), dtype=np.float64)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        params = dict(RF_PARAMS)
        params["random_state"] = RANDOM_STATE + fold
        clf = RandomForestClassifier(**params)
        clf.fit(X_train[tr_idx], y_train[tr_idx])

        val_probs = clf.predict_proba(X_train[val_idx])[:, 1]
        oof_probs[val_idx] = val_probs
        fold_importances[fold - 1] = clf.feature_importances_

        metrics = compute_metrics(y_train[val_idx], val_probs, DEFAULT_THRESHOLD)
        metrics["fold"] = fold
        fold_metrics.append(metrics)

    return oof_probs, fold_metrics, fold_importances


def select_threshold_from_oof(
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    target_recall: float = TARGET_RECALL,
) -> tuple[float, pd.DataFrame]:
    """Select an operating threshold using training OOF predictions only.

    Among thresholds achieving recall >= target_recall, pick those with the
    highest precision, then highest F1, and choose the median threshold of any
    tied plateau to stay safely centered between classes.
    """
    rows = []
    for thr in THRESHOLD_GRID:
        m = compute_metrics(y_train, oof_probs, float(thr))
        rows.append(
            {
                "threshold": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
            }
        )
    sweep_df = pd.DataFrame(rows)

    eligible = sweep_df[sweep_df["recall"] >= target_recall]
    if eligible.empty:
        best_score = sweep_df["f1"].max()
        tied = sweep_df[np.isclose(sweep_df["f1"], best_score)]
    else:
        best_prec = eligible["precision"].max()
        prec_tied = eligible[np.isclose(eligible["precision"], best_prec)]
        best_f1 = prec_tied["f1"].max()
        tied = prec_tied[np.isclose(prec_tied["f1"], best_f1)]

    thresholds = tied["threshold"].to_numpy()
    chosen_threshold = float(thresholds[len(thresholds) // 2])
    return chosen_threshold, sweep_df


def summarize_cv_folds(fold_metrics: list[dict]) -> dict:
    """Print and return mean/std across CV folds."""
    keys = ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")
    summary = {}
    print(f"\n{CV_FOLDS}-fold stratified CV on train (threshold={DEFAULT_THRESHOLD:.2f}):")
    for key in keys:
        vals = np.array([m[key] for m in fold_metrics], dtype=np.float64)
        mean_val = float(vals.mean())
        std_val = float(vals.std(ddof=0))
        summary[key] = {"mean": mean_val, "std": std_val}
        print(f"  {key:10s}: {mean_val:.4f} +/- {std_val:.4f}")
    return summary


def build_feature_importance_table(
    fold_importances: np.ndarray,
    final_importances: np.ndarray,
) -> pd.DataFrame:
    """Build a sorted feature importance table from CV folds and the final model."""
    imp_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "final_importance": final_importances,
            "cv_mean_importance": fold_importances.mean(axis=0),
            "cv_std_importance": fold_importances.std(axis=0, ddof=0),
        }
    )
    return imp_df.sort_values("final_importance", ascending=False).reset_index(drop=True)


def save_outputs(
    model: RandomForestClassifier,
    test_df: pd.DataFrame,
    test_probs: np.ndarray,
    oof_threshold: float,
    sweep_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    metrics_payload: dict,
) -> None:
    """Persist model bundle, metrics, feature importances, and test predictions."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    preds_df = pd.DataFrame(
        {
            "file": test_df["file"],
            "label": test_df[LABEL_COL],
            "prob_hs": test_probs,
            "pred_default_050": (test_probs >= DEFAULT_THRESHOLD).astype(int),
            "pred_oof_threshold": (test_probs >= oof_threshold).astype(int),
        }
    )

    model_bundle = {
        "model": model,
        "features": FEATURE_COLS,
        "label_col": LABEL_COL,
        "rf_params": RF_PARAMS,
        "default_threshold": DEFAULT_THRESHOLD,
        "oof_threshold": oof_threshold,
        "target_recall": TARGET_RECALL,
        "metrics_summary": metrics_payload,
    }

    joblib.dump(model_bundle, RUN_DIR / "rf_model.joblib")
    (RUN_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    imp_df.to_csv(RUN_DIR / "feature_importance.csv", index=False)
    sweep_df.to_csv(RUN_DIR / "oof_threshold_sweep.csv", index=False)
    preds_df.to_csv(RUN_DIR / "test_predictions.csv", index=False)

    print(f"\nSaved outputs to: {RUN_DIR}")


def main() -> None:
    train_df = load_dataset(TRAIN_CSV, "Train")
    test_df = load_dataset(TEST_CSV, "Test")

    print("Dataset summary:")
    train_summary = summarize_split(train_df, "Train")
    test_summary = summarize_split(test_df, "Test")

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_train = train_df[LABEL_COL].to_numpy(dtype=np.int64)
    X_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_test = test_df[LABEL_COL].to_numpy(dtype=np.int64)

    print("\nRunning Random Forest cross-validation (no scaling needed, no test leakage)...")
    oof_probs, fold_metrics, fold_importances = run_cross_validation(X_train, y_train)
    cv_summary = summarize_cv_folds(fold_metrics)

    oof_default = compute_metrics(y_train, oof_probs, DEFAULT_THRESHOLD)
    oof_threshold, sweep_df = select_threshold_from_oof(y_train, oof_probs, TARGET_RECALL)
    oof_selected = compute_metrics(y_train, oof_probs, oof_threshold)

    print_metrics("Train OOF metrics (default)", oof_default)
    print_metrics(
        f"Train OOF metrics (selected for recall >= {TARGET_RECALL:.2f})",
        oof_selected,
    )

    print("\nFitting final Random Forest on all training samples...")
    final_model = RandomForestClassifier(**RF_PARAMS)
    final_model.fit(X_train, y_train)

    imp_df = build_feature_importance_table(fold_importances, final_model.feature_importances_)
    print("\nFeature importances (Gini, sorted by final model):")
    for _, row in imp_df.iterrows():
        print(
            f"  {row['feature']:30s} final={row['final_importance']:.4f}  "
            f"cv={row['cv_mean_importance']:.4f} +/- {row['cv_std_importance']:.4f}"
        )

    print("\nEvaluating frozen model once on official test set...")
    test_probs = final_model.predict_proba(X_test)[:, 1]
    test_default = compute_metrics(y_test, test_probs, DEFAULT_THRESHOLD)
    test_selected = compute_metrics(y_test, test_probs, oof_threshold)

    print_metrics("Official test metrics (default)", test_default)
    print_metrics("Official test metrics (OOF-selected threshold)", test_selected)

    print("\nTest classification report (OOF-selected threshold):")
    test_pred_oof = (test_probs >= oof_threshold).astype(int)
    print(
        classification_report(
            y_test,
            test_pred_oof,
            target_names=["NHS (0)", "HS (1)"],
            digits=4,
            zero_division=0,
        )
    )

    metrics_payload = {
        "train_csv": str(TRAIN_CSV),
        "test_csv": str(TEST_CSV),
        "features": FEATURE_COLS,
        "rf_params": RF_PARAMS,
        "cv_folds": CV_FOLDS,
        "target_recall": TARGET_RECALL,
        "data_summary": {
            "train": train_summary,
            "test": test_summary,
        },
        "cv_fold_summary": cv_summary,
        "cv_folds_detail": fold_metrics,
        "oof_default": oof_default,
        "oof_selected": oof_selected,
        "test_default": test_default,
        "test_selected": test_selected,
    }

    save_outputs(
        model=final_model,
        test_df=test_df,
        test_probs=test_probs,
        oof_threshold=oof_threshold,
        sweep_df=sweep_df,
        imp_df=imp_df,
        metrics_payload=metrics_payload,
    )


if __name__ == "__main__":
    main()
