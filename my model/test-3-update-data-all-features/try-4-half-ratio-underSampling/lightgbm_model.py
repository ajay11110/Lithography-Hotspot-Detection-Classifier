import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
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
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).resolve().parent
FEATURES_DIR = BASE_DIR.parent / "output_features"
RAW_TRAIN_CSV = BASE_DIR.parent.parent / "output_features" / "iccad1_train_12features.csv"
OUTPUT_DIR = BASE_DIR
TRAIN_CSV = FEATURES_DIR / "undersampling" / "ratio_1_to_2" / "iccad1_train_12features_under_1to2.csv"
TEST_CSV = FEATURES_DIR / "iccad1_test_12features.csv"
RUN_DIR = OUTPUT_DIR / "lightgbm"

FEATURES = [
    "center_corner_count", "center_corner_ratio", "min_concave_convex_dist",
    "center_gap_width_p10", "corner_to_wire_min_gap", "center_line_width_p10",
    "center_line_width_iqr", "tip_to_side_min_clearance", "center_iso_dense_gradient",
    "center_orientation_entropy", "dct_off_axis_energy_ratio", "aerial_min_nils_proxy",
]
RANDOM_STATE = 42
UNDER_NHS_PER_HS = 2
CV_FOLDS = 5
TARGET_RECALL = 0.90
DEFAULT_THR = 0.50
THR_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)

PARAMS = {
    "n_estimators": 300, "num_leaves": 7, "max_depth": 3, "learning_rate": 0.03,
    "min_child_samples": 15, "subsample": 0.8, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 2.0, "importance_type": "gain",
    "verbose": -1, "random_state": RANDOM_STATE, "n_jobs": -1,
}


def make_model(y, seed_offset=0):
    hs = int((y == 1).sum())
    nhs = int((y == 0).sum())
    return LGBMClassifier(**{**PARAMS, "scale_pos_weight": nhs / hs if hs else 1.0, "random_state": RANDOM_STATE + seed_offset})


def undersample_fold(X_tr_df, y_tr, random_state):
    orig_hs = int((y_tr == 1).sum())
    target_nhs = orig_hs * UNDER_NHS_PER_HS
    rus = RandomUnderSampler(
        sampling_strategy={0: target_nhs, 1: orig_hs},
        random_state=random_state,
    )
    rus.fit_resample(X_tr_df.to_numpy(dtype=np.float64), y_tr)
    keep_idx = np.sort(rus.sample_indices_)
    return X_tr_df.iloc[keep_idx].reset_index(drop=True), y_tr[keep_idx]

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

def show_metrics(title, m):
    print(f"\n{title} (threshold={m['threshold']:.2f})")
    print(f"  ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  Accuracy={m['accuracy']:.4f}")
    print(f"  Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  F1={m['f1']:.4f}  Specificity={m['specificity']:.4f}  FPR={m['fpr']:.4f}")
    print(f"  Confusion Matrix -> TN={m['tn']}  FP={m['fp']}  FN={m['fn']}  TP={m['tp']}")

# 1. Load data and show basic stats
train_df = pd.read_csv(TRAIN_CSV)
raw_train_df = pd.read_csv(RAW_TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)
data_summary = {}
print("Dataset summary:")
for key, name, df in [
    ("train", "Train (Under 1:2)", train_df),
    ("train_real_cv", "Train (full real, for CV)", raw_train_df),
    ("test", "Test (untouched)", test_df),
]:
    hs, nhs = int((df["label"] == 1).sum()), int((df["label"] == 0).sum())
    dup = int(df.duplicated(subset=FEATURES).sum())
    ratio = nhs / hs if hs else float("inf")
    print(f"{name}: rows={len(df)}, HS={hs}, NHS={nhs}, ratio=1:{ratio:.2f}, unique_feature_rows={len(df)-dup}, duplicate_rows={dup}")
    data_summary[key] = {
        "rows": len(df), "hs_count": hs, "nhs_count": nhs,
        "imbalance_ratio_nhs_per_hs": round(ratio, 4),
        "unique_feature_rows": len(df) - dup, "duplicate_feature_rows": dup,
    }

X_train, y_train = train_df[FEATURES], train_df["label"].to_numpy(dtype=np.int64)
X_real, y_real = raw_train_df[FEATURES], raw_train_df["label"].to_numpy(dtype=np.int64)
X_test, y_test = test_df[FEATURES], test_df["label"].to_numpy(dtype=np.int64)

# 2. Leak-free 5-fold stratified CV on all real training rows (Under 1:2 inside each fold)
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
oof_probs = np.zeros(len(y_real))
fold_metrics = []
fold_imps = np.zeros((CV_FOLDS, len(FEATURES)))

for fold, (tr, va) in enumerate(skf.split(X_real, y_real), start=1):
    X_tr_u, y_tr_u = undersample_fold(X_real.iloc[tr], y_real[tr], random_state=RANDOM_STATE + fold)
    clf = make_model(y_tr_u, seed_offset=fold)
    clf.fit(X_tr_u, y_tr_u)
    probs = clf.predict_proba(X_real.iloc[va])[:, 1]
    oof_probs[va] = probs
    raw = clf.feature_importances_.astype(float)
    fold_imps[fold - 1] = raw / raw.sum() if raw.sum() > 0 else raw
    m = get_metrics(y_real[va], probs, DEFAULT_THR)
    m["fold"] = fold
    fold_metrics.append(m)

cv_summary = {}
print(f"\n{CV_FOLDS}-fold stratified CV on real train w/ in-fold Under 1:2 (threshold={DEFAULT_THR:.2f}):")
for k in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"):
    vals = np.array([m[k] for m in fold_metrics])
    cv_summary[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    print(f"  {k:10s}: {vals.mean():.4f} +/- {vals.std():.4f}")

# 3. Pick best threshold on leak-free real train OOF predictions
oof_default = get_metrics(y_real, oof_probs, DEFAULT_THR)
sweep_df = pd.DataFrame([
    {k: m[k] for k in ("threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn")}
    for m in (get_metrics(y_real, oof_probs, float(t)) for t in THR_GRID)
])
eligible = sweep_df[sweep_df["recall"] >= TARGET_RECALL]
if eligible.empty:
    tied = sweep_df[np.isclose(sweep_df["f1"], sweep_df["f1"].max())]
else:
    prec_tied = eligible[np.isclose(eligible["precision"], eligible["precision"].max())]
    tied = prec_tied[np.isclose(prec_tied["f1"], prec_tied["f1"].max())]
oof_thr = float(tied["threshold"].to_numpy()[len(tied) // 2])
oof_selected = get_metrics(y_real, oof_probs, oof_thr)

show_metrics("Real train OOF metrics (default)", oof_default)
show_metrics(f"Real train OOF metrics (selected for recall >= {TARGET_RECALL:.2f})", oof_selected)

# 4. Fit final model on undersampled 1:2 training CSV and check feature importances
model = make_model(y_train)
final_params = {**PARAMS, "scale_pos_weight": float(model.get_params()["scale_pos_weight"])}
model.fit(X_train, y_train)

raw = model.feature_importances_.astype(float)
final_imp = raw / raw.sum() if raw.sum() > 0 else raw
imp_df = pd.DataFrame({
    "feature": FEATURES,
    "final_importance": final_imp,
    "cv_mean_importance": fold_imps.mean(axis=0),
    "cv_std_importance": fold_imps.std(axis=0),
}).sort_values("final_importance", ascending=False).reset_index(drop=True)

print("\nFeature importances (normalized gain, sorted by final model):")
for _, r in imp_df.iterrows():
    print(f"  {r['feature']:30s} final={r['final_importance']:.4f}  cv={r['cv_mean_importance']:.4f} +/- {r['cv_std_importance']:.4f}")

# 5. Evaluate once on the official test set
test_probs = model.predict_proba(X_test)[:, 1]
test_default = get_metrics(y_test, test_probs, DEFAULT_THR)
test_selected = get_metrics(y_test, test_probs, oof_thr)

show_metrics("Official test metrics (default)", test_default)
show_metrics("Official test metrics (OOF-selected threshold)", test_selected)
print("\nTest classification report (OOF-selected threshold):")
print(classification_report(y_test, (test_probs >= oof_thr).astype(int), target_names=["NHS (0)", "HS (1)"], digits=4, zero_division=0))

# 6. Save all outputs (exact same files and format)
RUN_DIR.mkdir(parents=True, exist_ok=True)
metrics_payload = {
    "train_csv": str(TRAIN_CSV), "raw_train_csv_for_cv": str(RAW_TRAIN_CSV), "test_csv": str(TEST_CSV), "features": FEATURES,
    "balancing_method": "undersampling_1to2",
    "under_nhs_per_hs": UNDER_NHS_PER_HS,
    "cv_method": "5-fold stratified on all 439 real rows; RandomUnderSampler 1:2 inside each training fold",
    "lgbm_params": final_params, "cv_folds": CV_FOLDS, "target_recall": TARGET_RECALL,
    "data_summary": data_summary, "cv_fold_summary": cv_summary,
    "cv_folds_detail": fold_metrics, "oof_default": oof_default,
    "oof_selected": oof_selected, "test_default": test_default, "test_selected": test_selected,
}
joblib.dump({
    "model": model, "features": FEATURES, "label_col": "label",
    "lgbm_params": final_params, "default_threshold": DEFAULT_THR,
    "oof_threshold": oof_thr, "target_recall": TARGET_RECALL,
    "metrics_summary": metrics_payload,
}, RUN_DIR / "lgbm_model.joblib")
(RUN_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
imp_df.to_csv(RUN_DIR / "feature_importance.csv", index=False)
sweep_df.to_csv(RUN_DIR / "oof_threshold_sweep.csv", index=False)
pd.DataFrame({
    "file": test_df["file"], "label": test_df["label"], "prob_hs": test_probs,
    "pred_default_050": (test_probs >= DEFAULT_THR).astype(int),
    "pred_oof_threshold": (test_probs >= oof_thr).astype(int),
}).to_csv(RUN_DIR / "test_predictions.csv", index=False)