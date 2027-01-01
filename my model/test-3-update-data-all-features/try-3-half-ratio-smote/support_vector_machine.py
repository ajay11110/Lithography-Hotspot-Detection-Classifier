import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
FEATURES_DIR = BASE_DIR.parent / "output_features"
OUTPUT_DIR = BASE_DIR
TRAIN_CSV = FEATURES_DIR / "smote" / "ratio_1_to_2" / "iccad1_train_12features_smote_1to2.csv"
TEST_CSV = FEATURES_DIR / "iccad1_test_12features.csv"
RUN_DIR = OUTPUT_DIR / "svm"

FEATURES = [
    "center_corner_count", "center_corner_ratio", "min_concave_convex_dist",
    "center_gap_width_p10", "corner_to_wire_min_gap", "center_line_width_p10",
    "center_line_width_iqr", "tip_to_side_min_clearance", "center_iso_dense_gradient",
    "center_orientation_entropy", "dct_off_axis_energy_ratio", "aerial_min_nils_proxy",
]
DISTANCE_COLS = [
    "min_concave_convex_dist", "center_gap_width_p10", "corner_to_wire_min_gap",
    "center_line_width_p10", "center_line_width_iqr", "tip_to_side_min_clearance",
]
NON_DISTANCE_COLS = [c for c in FEATURES if c not in DISTANCE_COLS]
PATCH_DIAG_PX = math.hypot(1200, 1200)

RANDOM_STATE = 42
SMOTE_K_NEIGHBORS = 5
SMOTE_NHS_PER_HS = 2
CV_FOLDS = 5
CAL_FOLDS = 5
PERM_REPEATS = 10
TARGET_RECALL = 0.90
DEFAULT_THR = 0.50
THR_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)
SVC_PARAMS = {"kernel": "rbf", "C": 5.0, "gamma": "scale", "class_weight": "balanced", "random_state": RANDOM_STATE}


def smote_resample_fold(X_tr_df, y_tr, random_state):
    X_raw = X_tr_df.to_numpy(dtype=np.float64)
    n_orig = len(y_tr)
    orig_hs = int((y_tr == 1).sum())
    orig_nhs = int((y_tr == 0).sum())
    target_hs = int(round(orig_nhs / SMOTE_NHS_PER_HS))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    smote = SMOTE(
        sampling_strategy={1: target_hs},
        k_neighbors=min(SMOTE_K_NEIGHBORS, orig_hs - 1),
        random_state=random_state,
    )
    X_smote_scaled, y_smote = smote.fit_resample(X_scaled, y_tr)
    X_syn = np.clip(scaler.inverse_transform(X_smote_scaled[n_orig:]), 0.0, None)
    return pd.DataFrame(np.vstack([X_raw, X_syn]), columns=FEATURES), y_smote.astype(np.int64)


def build_pipeline(seed_offset=0):
    dist_pipe = Pipeline([
        ("clip", FunctionTransformer(np.clip, kw_args={"a_min": 0.0, "a_max": PATCH_DIAG_PX}, feature_names_out="one-to-one")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ])
    preprocessor = ColumnTransformer(
        [("dist", dist_pipe, DISTANCE_COLS), ("other", "passthrough", NON_DISTANCE_COLS)],
        verbose_feature_names_out=False,
    )
    cal_cv = StratifiedKFold(n_splits=CAL_FOLDS, shuffle=True, random_state=RANDOM_STATE + seed_offset)
    clf = CalibratedClassifierCV(
        estimator=SVC(**{**SVC_PARAMS, "random_state": RANDOM_STATE + seed_offset}),
        method="sigmoid", cv=cal_cv, ensemble=False,
    )
    return Pipeline([("preprocess", preprocessor), ("scaler", StandardScaler()), ("clf", clf)])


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
test_df = pd.read_csv(TEST_CSV)
if "is_synthetic" not in train_df.columns:
    raise ValueError(f"Expected 'is_synthetic' column in {TRAIN_CSV} for leak-free CV")
real_train_df = train_df[train_df["is_synthetic"] == 0].reset_index(drop=True)

data_summary = {}
print("Dataset summary:")
for key, name, df in [
    ("train", "Train (SMOTE 1:2)", train_df),
    ("train_real_cv", "Train (real only, for CV)", real_train_df),
    ("test", "Test (untouched)", test_df),
]:
    hs, nhs = int((df["label"] == 1).sum()), int((df["label"] == 0).sum())
    dup = int(df.duplicated(subset=FEATURES).sum())
    clipped = int((df[DISTANCE_COLS].to_numpy() > PATCH_DIAG_PX).any(axis=1).sum())
    ratio = nhs / hs if hs else float("inf")
    syn_note = ""
    extra = {}
    if "is_synthetic" in df.columns:
        real_hs = int(((df["label"] == 1) & (df["is_synthetic"] == 0)).sum())
        syn_hs = int(((df["label"] == 1) & (df["is_synthetic"] == 1)).sum())
        syn_note = f", real_HS={real_hs}, syn_HS={syn_hs}"
        extra = {"real_hs_count": real_hs, "synthetic_hs_count": syn_hs}
    print(f"{name}: rows={len(df)}, HS={hs}{syn_note}, NHS={nhs}, ratio=1:{ratio:.2f}, unique_feature_rows={len(df)-dup}, duplicate_rows={dup}, rows_exceeding_diag={clipped}")
    data_summary[key] = {
        "rows": len(df), "hs_count": hs, "nhs_count": nhs,
        "imbalance_ratio_nhs_per_hs": round(ratio, 4),
        "unique_feature_rows": len(df) - dup, "duplicate_feature_rows": dup,
        "rows_exceeding_diag": clipped,
        **extra,
    }

X_train, y_train = train_df[FEATURES], train_df["label"].to_numpy(dtype=np.int64)
X_real, y_real = real_train_df[FEATURES], real_train_df["label"].to_numpy(dtype=np.int64)
X_test, y_test = test_df[FEATURES], test_df["label"].to_numpy(dtype=np.int64)

# 2. Leak-free 5-fold stratified CV on real training rows (SMOTE 1:2 inside each fold) + permutation importance
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
oof_probs = np.zeros(len(y_real))
fold_metrics = []
fold_imps = np.zeros((CV_FOLDS, len(FEATURES)))

for fold, (tr, va) in enumerate(skf.split(X_real, y_real), start=1):
    X_tr_sm, y_tr_sm = smote_resample_fold(X_real.iloc[tr], y_real[tr], random_state=RANDOM_STATE + fold)
    pipe = build_pipeline(seed_offset=fold)
    pipe.fit(X_tr_sm, y_tr_sm)
    probs = pipe.predict_proba(X_real.iloc[va])[:, 1]
    oof_probs[va] = probs
    perm = permutation_importance(pipe, X_real.iloc[va], y_real[va],
                                  scoring="average_precision", n_repeats=PERM_REPEATS,
                                  random_state=RANDOM_STATE + fold)
    fold_imps[fold - 1] = perm.importances_mean
    m = get_metrics(y_real[va], probs, DEFAULT_THR)
    m["fold"] = fold
    fold_metrics.append(m)

cv_summary = {}
print(f"\n{CV_FOLDS}-fold stratified CV on real train w/ in-fold SMOTE 1:2 (threshold={DEFAULT_THR:.2f}):")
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

imp_df = pd.DataFrame({
    "feature": FEATURES,
    "cv_perm_pr_auc_mean": fold_imps.mean(axis=0),
    "cv_perm_pr_auc_std": fold_imps.std(axis=0),
}).sort_values("cv_perm_pr_auc_mean", ascending=False).reset_index(drop=True)
print("\nCV permutation importances (mean PR-AUC drop on validation folds):")
for _, r in imp_df.iterrows():
    print(f"  {r['feature']:30s} mean={r['cv_perm_pr_auc_mean']:+.4f} +/- {r['cv_perm_pr_auc_std']:.4f}")

# 4. Fit final calibrated SVM pipeline on full SMOTE 1:2 training CSV
final_pipe = build_pipeline(seed_offset=0)
final_pipe.fit(X_train, y_train)
n_support = int(final_pipe.named_steps["clf"].calibrated_classifiers_[0].estimator.n_support_.sum())
print(f"  Support vectors: {n_support} / {len(X_train)}")

# 5. Evaluate once on the official test set
test_probs = final_pipe.predict_proba(X_test)[:, 1]
test_default = get_metrics(y_test, test_probs, DEFAULT_THR)
test_selected = get_metrics(y_test, test_probs, oof_thr)

show_metrics("Official test metrics (default)", test_default)
show_metrics("Official test metrics (OOF-selected threshold)", test_selected)
print("\nTest classification report (OOF-selected threshold):")
print(classification_report(y_test, (test_probs >= oof_thr).astype(int), target_names=["NHS (0)", "HS (1)"], digits=4, zero_division=0))

# 6. Save all outputs (exact same files and format)
RUN_DIR.mkdir(parents=True, exist_ok=True)
metrics_payload = {
    "train_csv": str(TRAIN_CSV), "test_csv": str(TEST_CSV), "features": FEATURES,
    "distance_cols": DISTANCE_COLS, "patch_diag_px": PATCH_DIAG_PX,
    "balancing_method": "smote_1to2",
    "cv_method": "5-fold stratified on real rows only; StandardScaler + SMOTE 1:2 inside each training fold",
    "smote_k_neighbors": SMOTE_K_NEIGHBORS,
    "smote_nhs_per_hs": SMOTE_NHS_PER_HS,
    "svc_params": SVC_PARAMS, "calibration_folds": CAL_FOLDS,
    "n_support_vectors": n_support, "cv_folds": CV_FOLDS, "target_recall": TARGET_RECALL,
    "data_summary": data_summary, "cv_fold_summary": cv_summary,
    "cv_folds_detail": fold_metrics, "oof_default": oof_default,
    "oof_selected": oof_selected, "test_default": test_default, "test_selected": test_selected,
}
joblib.dump({
    "pipeline": final_pipe, "features": FEATURES, "distance_cols": DISTANCE_COLS,
    "patch_diag_px": PATCH_DIAG_PX, "label_col": "label", "svc_params": SVC_PARAMS,
    "calibration_folds": CAL_FOLDS, "default_threshold": DEFAULT_THR,
    "oof_threshold": oof_thr, "target_recall": TARGET_RECALL,
    "metrics_summary": metrics_payload,
}, RUN_DIR / "svm_model.joblib")
(RUN_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
imp_df.to_csv(RUN_DIR / "feature_importance.csv", index=False)
sweep_df.to_csv(RUN_DIR / "oof_threshold_sweep.csv", index=False)
pd.DataFrame({
    "file": test_df["file"], "label": test_df["label"], "prob_hs": test_probs,
    "pred_default_050": (test_probs >= DEFAULT_THR).astype(int),
    "pred_oof_threshold": (test_probs >= oof_thr).astype(int),
}).to_csv(RUN_DIR / "test_predictions.csv", index=False)