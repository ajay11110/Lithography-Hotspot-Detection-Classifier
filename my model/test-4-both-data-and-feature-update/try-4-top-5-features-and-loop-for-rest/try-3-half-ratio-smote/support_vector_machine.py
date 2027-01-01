import json
import math
import os
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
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
FEATURES_DIR = BASE_DIR.parent.parent.parent / "test-3-update-data-all-features" / "output_features"
OUTPUT_DIR = BASE_DIR
TRAIN_CSV = FEATURES_DIR / "smote" / "ratio_1_to_2" / "iccad1_train_12features_smote_1to2.csv"
TEST_CSV = FEATURES_DIR / "iccad1_test_12features.csv"
RUN_DIR = OUTPUT_DIR / "svm"

TOP_5_FEATURES = [
    "center_gap_width_p10",
    "min_concave_convex_dist",
    "dct_off_axis_energy_ratio",
    "corner_to_wire_min_gap",
    "aerial_min_nils_proxy",
]
REST_FEATURES = [
    "center_corner_ratio",
    "center_orientation_entropy",
    "center_line_width_iqr",
    "center_line_width_p10",
    "tip_to_side_min_clearance",
    "center_corner_count",
    "center_iso_dense_gradient",
]
ALL_DISTANCE_COLS = [
    "min_concave_convex_dist", "center_gap_width_p10", "corner_to_wire_min_gap",
    "center_line_width_p10", "center_line_width_iqr", "tip_to_side_min_clearance",
]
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
N_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))


def resample_fold(X_tr_df, y_tr, features, random_state):
    X_raw = X_tr_df.to_numpy(dtype=np.float64)
    n_orig = len(y_tr)
    orig_hs = int((y_tr == 1).sum())
    orig_nhs = int((y_tr == 0).sum())
    target_hs = int(round(orig_nhs / 2))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    smote = SMOTE(
        sampling_strategy={1: target_hs},
        k_neighbors=min(SMOTE_K_NEIGHBORS, orig_hs - 1),
        random_state=random_state,
    )
    X_smote_scaled, y_smote = smote.fit_resample(X_scaled, y_tr)
    X_syn = np.clip(scaler.inverse_transform(X_smote_scaled[n_orig:]), 0.0, None)
    return pd.DataFrame(np.vstack([X_raw, X_syn]), columns=features), y_smote.astype(np.int64)


def build_pipeline(features, seed_offset=0):
    dist_cols = [c for c in ALL_DISTANCE_COLS if c in features]
    non_dist_cols = [c for c in features if c not in ALL_DISTANCE_COLS]
    transformers = []
    if dist_cols:
        dist_pipe = Pipeline([
            ("clip", FunctionTransformer(np.clip, kw_args={"a_min": 0.0, "a_max": PATCH_DIAG_PX}, feature_names_out="one-to-one")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ])
        transformers.append(("dist", dist_pipe, dist_cols))
    if non_dist_cols:
        transformers.append(("other", "passthrough", non_dist_cols))
    preprocessor = ColumnTransformer(transformers, verbose_feature_names_out=False)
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


def select_oof_threshold(y_train, oof_probs):
    preds = oof_probs[:, None] >= THR_GRID[None, :]
    y_pos = y_train[:, None] == 1
    tp = np.sum(preds & y_pos, axis=0)
    fp = np.sum(preds & ~y_pos, axis=0)
    fn = np.sum(~preds & y_pos, axis=0)
    tn = np.sum(~preds & ~y_pos, axis=0)
    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1), 0.0)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    sweep_df = pd.DataFrame({
        "threshold": THR_GRID, "precision": prec, "recall": rec, "f1": f1,
        "tp": tp.astype(int), "fp": fp.astype(int), "fn": fn.astype(int), "tn": tn.astype(int),
    })
    eligible = sweep_df[sweep_df["recall"] >= TARGET_RECALL]
    if eligible.empty:
        tied = sweep_df[np.isclose(sweep_df["f1"], sweep_df["f1"].max())]
    else:
        prec_tied = eligible[np.isclose(eligible["precision"], eligible["precision"].max())]
        tied = prec_tied[np.isclose(prec_tied["f1"], prec_tied["f1"].max())]
    oof_thr = float(tied["threshold"].to_numpy()[len(tied) // 2])
    return oof_thr, sweep_df


def build_feature_combos():
    combos = []
    iteration = 1
    for k in range(len(REST_FEATURES) + 1):
        for added in combinations(REST_FEATURES, k):
            combos.append((iteration, k, list(added)))
            iteration += 1
    return combos


def summarize_by_k(results_df):
    rows = []
    for k, grp in results_df.groupby("k_added", sort=True):
        best = grp.sort_values(
            ["oof_precision", "oof_f1", "cv_pr_auc_mean", "cv_roc_auc_mean"],
            ascending=[False, False, False, False],
        ).iloc[0]
        rows.append({
            "k_added": int(k),
            "total_features": int(best["total_features"]),
            "num_combinations": int(len(grp)),
            "best_oof_added_features": best["added_features"],
            "best_oof_threshold": float(best["oof_threshold"]),
            "best_oof_precision": float(best["oof_precision"]),
            "best_oof_recall": float(best["oof_recall"]),
            "best_oof_f1": float(best["oof_f1"]),
            "best_oof_test_precision": float(best["test_precision"]),
            "best_oof_test_recall": float(best["test_recall"]),
            "best_oof_test_f1": float(best["test_f1"]),
            "mean_oof_precision": float(grp["oof_precision"].mean()),
            "mean_oof_recall": float(grp["oof_recall"].mean()),
            "mean_test_precision": float(grp["test_precision"].mean()),
            "mean_test_recall": float(grp["test_recall"].mean()),
            "mean_test_f1": float(grp["test_f1"].mean()),
            "max_test_precision": float(grp["test_precision"].max()),
        })
    return pd.DataFrame(rows)


def pick_best_iteration(results_df):
    eligible = results_df[results_df["oof_recall"] >= TARGET_RECALL]
    pool = eligible if not eligible.empty else results_df
    return pool.sort_values(
        ["oof_precision", "oof_f1", "cv_pr_auc_mean", "cv_roc_auc_mean", "total_features"],
        ascending=[False, False, False, False, True],
    ).iloc[0]


def make_combo_row(iteration, k, added, features, oof_thr, oof_sel, fold_metrics, test_sel, test_def):
    return {
        "iteration": iteration,
        "k_added": k,
        "total_features": len(features),
        "added_features": ";".join(added),
        "features": ";".join(features),
        "oof_threshold": oof_thr,
        "oof_precision": oof_sel["precision"],
        "oof_recall": oof_sel["recall"],
        "oof_f1": oof_sel["f1"],
        "oof_roc_auc": oof_sel["roc_auc"],
        "oof_pr_auc": oof_sel["pr_auc"],
        "oof_tp": oof_sel["tp"], "oof_fp": oof_sel["fp"], "oof_fn": oof_sel["fn"], "oof_tn": oof_sel["tn"],
        "cv_roc_auc_mean": float(np.mean([m["roc_auc"] for m in fold_metrics])),
        "cv_roc_auc_std": float(np.std([m["roc_auc"] for m in fold_metrics])),
        "cv_pr_auc_mean": float(np.mean([m["pr_auc"] for m in fold_metrics])),
        "cv_pr_auc_std": float(np.std([m["pr_auc"] for m in fold_metrics])),
        "cv_precision_mean": float(np.mean([m["precision"] for m in fold_metrics])),
        "cv_recall_mean": float(np.mean([m["recall"] for m in fold_metrics])),
        "cv_f1_mean": float(np.mean([m["f1"] for m in fold_metrics])),
        "test_precision": test_sel["precision"],
        "test_recall": test_sel["recall"],
        "test_f1": test_sel["f1"],
        "test_accuracy": test_sel["accuracy"],
        "test_specificity": test_sel["specificity"],
        "test_fpr": test_sel["fpr"],
        "test_roc_auc": test_sel["roc_auc"],
        "test_pr_auc": test_sel["pr_auc"],
        "test_tp": test_sel["tp"], "test_fp": test_sel["fp"], "test_fn": test_sel["fn"], "test_tn": test_sel["tn"],
        "test_def_precision": test_def["precision"],
        "test_def_recall": test_def["recall"],
        "test_def_f1": test_def["f1"],
        "test_def_fp": test_def["fp"],
        "test_def_fn": test_def["fn"],
    }


def run_combo(iteration, k, added, train_df, real_train_df, test_df, y_train, y_real, y_test, splits):
    features = TOP_5_FEATURES + added
    X_train = train_df[features]
    X_real = real_train_df[features]
    X_test = test_df[features]

    oof_probs = np.zeros(len(y_real))
    fold_metrics = []
    for fold, (tr, va) in enumerate(splits, start=1):
        X_tr_res, y_tr_res = resample_fold(X_real.iloc[tr], y_real[tr], features, random_state=RANDOM_STATE + fold)
        pipe = build_pipeline(features, seed_offset=fold)
        pipe.fit(X_tr_res, y_tr_res)
        probs = pipe.predict_proba(X_real.iloc[va])[:, 1]
        oof_probs[va] = probs
        fold_metrics.append(get_metrics(y_real[va], probs, DEFAULT_THR))

    oof_thr, _ = select_oof_threshold(y_real, oof_probs)
    oof_sel = get_metrics(y_real, oof_probs, oof_thr)

    final_pipe = build_pipeline(features, seed_offset=0)
    final_pipe.fit(X_train, y_train)
    test_probs = final_pipe.predict_proba(X_test)[:, 1]
    test_def = get_metrics(y_test, test_probs, DEFAULT_THR)
    test_sel = get_metrics(y_test, test_probs, oof_thr)
    return make_combo_row(iteration, k, added, features, oof_thr, oof_sel, fold_metrics, test_sel, test_def)


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    combo_csv = RUN_DIR / "feature_combination_results.csv"
    summary_csv = RUN_DIR / "k_level_summary.csv"

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    if "is_synthetic" not in train_df.columns:
        raise ValueError(f"Expected 'is_synthetic' column in {TRAIN_CSV} for leak-free CV")
    real_train_df = train_df[train_df["is_synthetic"] == 0].reset_index(drop=True)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    y_real = real_train_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(np.zeros(len(y_real)), y_real))

    all_combos = build_feature_combos()
    print(f"SVM RBF (SMOTE 1:2) | Fixed top 5 ({len(TOP_5_FEATURES)}) + combos of {len(REST_FEATURES)} rest -> {len(all_combos)} iterations (workers={N_WORKERS})")
    all_rows = []
    for k in range(len(REST_FEATURES) + 1):
        batch = [c for c in all_combos if c[1] == k]
        batch_rows = Parallel(n_jobs=min(N_WORKERS, len(batch)))(
            delayed(run_combo)(it, kk, added, train_df, real_train_df, test_df, y_train, y_real, y_test, splits)
            for it, kk, added in batch
        )
        all_rows.extend(batch_rows)
        results_df = pd.DataFrame(all_rows).sort_values("iteration").reset_index(drop=True)
        results_df.to_csv(combo_csv, index=False)
        best_k = pd.DataFrame(batch_rows).sort_values(
            ["oof_precision", "oof_f1", "cv_pr_auc_mean"], ascending=[False, False, False]
        ).iloc[0]
        print(
            f"  k={k} ({len(batch):2d} combos, {5+k:2d} feats) | "
            f"best_oof: P={best_k['oof_precision']:.4f} R={best_k['oof_recall']:.4f} thr={best_k['oof_threshold']:.2f} "
            f"-> test P={best_k['test_precision']:.4f} R={best_k['test_recall']:.4f} F1={best_k['test_f1']:.4f} | "
            f"added=[{best_k['added_features']}]"
        )

    k_summary_df = summarize_by_k(results_df)
    k_summary_df.to_csv(summary_csv, index=False)
    print(f"\nsaved: {combo_csv}")
    print(f"saved: {summary_csv}")

    best_row = pick_best_iteration(results_df)
    best_features = best_row["features"].split(";")
    best_added = best_row["added_features"].split(";") if best_row["added_features"] else []
    best_dist_cols = [c for c in ALL_DISTANCE_COLS if c in best_features]
    print(
        f"\nSelected best combo (leak-free OOF precision, recall>={TARGET_RECALL:.2f}):\n"
        f"  iter={int(best_row['iteration'])}  k_added={int(best_row['k_added'])}  total={len(best_features)}  added={best_added}"
    )

    data_summary = {}
    for key, name, df in [
        ("train", "Train (SMOTE 1:2)", train_df),
        ("train_real_cv", "Train (real only, for CV)", real_train_df),
        ("test", "Test (untouched)", test_df),
    ]:
        hs, nhs = int((df["label"] == 1).sum()), int((df["label"] == 0).sum())
        dup = int(df.duplicated(subset=best_features).sum())
        clipped = int((df[best_dist_cols].to_numpy() > PATCH_DIAG_PX).any(axis=1).sum()) if best_dist_cols else 0
        ratio = nhs / hs if hs else float("inf")
        extra = {}
        if "is_synthetic" in df.columns:
            real_hs = int(((df["label"] == 1) & (df["is_synthetic"] == 0)).sum())
            syn_hs = int(((df["label"] == 1) & (df["is_synthetic"] == 1)).sum())
            extra = {"real_hs_count": real_hs, "synthetic_hs_count": syn_hs}
        data_summary[key] = {
            "rows": len(df), "hs_count": hs, "nhs_count": nhs,
            "imbalance_ratio_nhs_per_hs": round(ratio, 4),
            "unique_feature_rows": len(df) - dup, "duplicate_feature_rows": dup,
            "rows_exceeding_diag": clipped,
            **extra,
        }

    X_train, X_real, X_test = train_df[best_features], real_train_df[best_features], test_df[best_features]
    oof_probs = np.zeros(len(y_real))
    fold_metrics = []
    fold_imps = np.zeros((CV_FOLDS, len(best_features)))

    for fold, (tr, va) in enumerate(splits, start=1):
        X_tr_res, y_tr_res = resample_fold(X_real.iloc[tr], y_real[tr], best_features, random_state=RANDOM_STATE + fold)
        pipe = build_pipeline(best_features, seed_offset=fold)
        pipe.fit(X_tr_res, y_tr_res)
        probs = pipe.predict_proba(X_real.iloc[va])[:, 1]
        oof_probs[va] = probs
        perm = permutation_importance(
            pipe, X_real.iloc[va], y_real[va],
            scoring="average_precision", n_repeats=PERM_REPEATS,
            random_state=RANDOM_STATE + fold,
        )
        fold_imps[fold - 1] = perm.importances_mean
        m = get_metrics(y_real[va], probs, DEFAULT_THR)
        m["fold"] = fold
        fold_metrics.append(m)

    cv_summary = {
        k: {"mean": float(np.mean([m[k] for m in fold_metrics])), "std": float(np.std([m[k] for m in fold_metrics]))}
        for k in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")
    }
    oof_default = get_metrics(y_real, oof_probs, DEFAULT_THR)
    oof_thr, sweep_df = select_oof_threshold(y_real, oof_probs)
    oof_selected = get_metrics(y_real, oof_probs, oof_thr)

    imp_df = pd.DataFrame({
        "feature": best_features,
        "cv_perm_pr_auc_mean": fold_imps.mean(axis=0),
        "cv_perm_pr_auc_std": fold_imps.std(axis=0),
    }).sort_values("cv_perm_pr_auc_mean", ascending=False).reset_index(drop=True)

    final_pipe = build_pipeline(best_features, seed_offset=0)
    final_pipe.fit(X_train, y_train)
    n_support = int(final_pipe.named_steps["clf"].calibrated_classifiers_[0].estimator.n_support_.sum())

    test_probs = final_pipe.predict_proba(X_test)[:, 1]
    test_default = get_metrics(y_test, test_probs, DEFAULT_THR)
    test_selected = get_metrics(y_test, test_probs, oof_thr)

    show_metrics("Best combo — Real train OOF (default)", oof_default)
    show_metrics(f"Best combo — Real train OOF (recall >= {TARGET_RECALL:.2f})", oof_selected)
    show_metrics("Best combo — Official test (default)", test_default)
    show_metrics("Best combo — Official test (OOF-selected threshold)", test_selected)
    print(f"  Support vectors: {n_support} / {len(X_train)}")
    print("\nTest classification report (best combo, OOF-selected threshold):")
    print(classification_report(y_test, (test_probs >= oof_thr).astype(int), target_names=["NHS (0)", "HS (1)"], digits=4, zero_division=0))

    top5_row = results_df[results_df["k_added"] == 0].iloc[0].to_dict()
    all12_row = results_df[results_df["k_added"] == len(REST_FEATURES)].iloc[0].to_dict()
    metrics_payload = {
        "train_csv": str(TRAIN_CSV), "test_csv": str(TEST_CSV),
        "balancing_method": "smote_1to2",
        "cv_method": "5-fold stratified on real rows only; StandardScaler + SMOTE 1:2 (on subset features) inside each training fold",
        "smote_k_neighbors": SMOTE_K_NEIGHBORS,
        "smote_nhs_per_hs": SMOTE_NHS_PER_HS,
        "features": best_features, "top_5_features": TOP_5_FEATURES,
        "rest_features": REST_FEATURES, "selected_added_features": best_added,
        "selected_iteration": int(best_row["iteration"]),
        "total_combinations_evaluated": int(len(results_df)),
        "selection_rule": "max oof_precision where oof_recall >= 0.90; tie-break oof_f1, cv_pr_auc_mean, cv_roc_auc_mean, min total_features",
        "combination_results_csv": str(combo_csv),
        "k_level_summary_csv": str(summary_csv),
        "top5_baseline": top5_row, "all12_baseline": all12_row,
        "distance_cols": best_dist_cols, "patch_diag_px": PATCH_DIAG_PX,
        "svc_params": SVC_PARAMS, "calibration_folds": CAL_FOLDS,
        "n_support_vectors": n_support, "cv_folds": CV_FOLDS, "target_recall": TARGET_RECALL,
        "data_summary": data_summary, "cv_fold_summary": cv_summary,
        "cv_folds_detail": fold_metrics, "oof_default": oof_default,
        "oof_selected": oof_selected, "test_default": test_default, "test_selected": test_selected,
    }
    joblib.dump({
        "pipeline": final_pipe, "features": best_features, "top_5_features": TOP_5_FEATURES,
        "selected_added_features": best_added, "distance_cols": best_dist_cols,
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


if __name__ == "__main__":
    main()
