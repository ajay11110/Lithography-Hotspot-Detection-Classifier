import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

BASE_DIR = Path(__file__).resolve().parent
PLOT_DIR = BASE_DIR / "comparison_plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("Random Forest", "random_forest", "feature_importance.csv", "#2166ac"),
    ("Logistic Regression", "logistic_regression", "feature_coefficients.csv", "#762a83"),
    ("SVM", "svm", "feature_importance.csv", "#d6604d"),
    ("XGBoost", "xgboost", "feature_importance.csv", "#4dac26"),
    ("LightGBM", "lightgbm", "feature_importance.csv", "#b35806"),
]

def save_plot(fig, name):
    path = PLOT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")

# 1. Load saved outputs and check test-row alignment
results, ref_files, ref_labels = {}, None, None
for name, subdir, imp_file, color in MODELS:
    d = BASE_DIR / subdir
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(d / "test_predictions.csv")
    imp = pd.read_csv(d / imp_file)
    labels = preds["label"].astype(int)
    if ref_files is None:
        ref_files, ref_labels = preds["file"], labels
    elif not preds["file"].equals(ref_files) or not labels.equals(ref_labels):
        raise ValueError(f"Test row alignment mismatch in {d / 'test_predictions.csv'}")
    results[name] = {
        "color": color, "metrics": metrics, "imp": imp,
        "probs": preds["prob_hs"].to_numpy(dtype=float),
    }

y_test = ref_labels.to_numpy(dtype=int)
hs, nhs = int((y_test == 1).sum()), int((y_test == 0).sum())
print(f"Loaded {len(results)} models | test={len(y_test)}, HS={hs}, NHS={nhs}, ratio=1:{nhs / hs:.2f}")

# 2. Diagnostics and leaderboard
print("\nProbability diagnostics (official test):")
rows = []
for name, r in results.items():
    p = r["probs"]
    td, ts, cv = r["metrics"]["test_default"], r["metrics"]["test_selected"], r["metrics"]["cv_fold_summary"]
    print(f"  {name:<20s} [{p.min():.4f}, {p.max():.4f}] mean={p.mean():.4f} | HS={p[y_test == 1].mean():.4f} NHS={p[y_test == 0].mean():.4f}")
    rows.append({
        "model": name, "oof_threshold": ts["threshold"],
        "test_roc_auc": ts["roc_auc"], "test_pr_auc": ts["pr_auc"],
        "test_sel_acc": ts["accuracy"], "test_sel_prec": ts["precision"],
        "test_sel_recall": ts["recall"], "test_sel_f1": ts["f1"],
        "test_sel_spec": ts["specificity"], "test_sel_fpr": ts["fpr"],
        "test_sel_tp": ts["tp"], "test_sel_fp": ts["fp"], "test_sel_fn": ts["fn"], "test_sel_tn": ts["tn"],
        "test_def_prec": td["precision"], "test_def_recall": td["recall"], "test_def_f1": td["f1"],
        "test_def_fp": td["fp"], "test_def_fn": td["fn"],
        "cv_roc_auc_mean": cv["roc_auc"]["mean"], "cv_roc_auc_std": cv["roc_auc"]["std"],
        "cv_pr_auc_mean": cv["pr_auc"]["mean"], "cv_pr_auc_std": cv["pr_auc"]["std"],
        "cv_f1_mean": cv["f1"]["mean"], "cv_f1_std": cv["f1"]["std"],
    })

lb = pd.DataFrame(rows).sort_values(["test_sel_f1", "test_pr_auc"], ascending=False).reset_index(drop=True)
lb.to_csv(PLOT_DIR / "comparison_summary.csv", index=False)
print("\nLeaderboard (OOF-selected threshold):")
print(lb[["model", "oof_threshold", "test_roc_auc", "test_pr_auc", "test_sel_prec", "test_sel_recall", "test_sel_f1", "test_sel_spec", "test_sel_tp", "test_sel_fp", "test_sel_fn"]].to_string(index=False))
print("\nDefault threshold (0.50):")
print(lb[["model", "test_def_prec", "test_def_recall", "test_def_f1", "test_def_fp", "test_def_fn"]].to_string(index=False))
print(f"\nsaved: {PLOT_DIR / 'comparison_summary.csv'}")

names = list(results.keys())
colors = [results[n]["color"] for n in names]
x = np.arange(len(names))

# 3. Probability histograms
fig, axes = plt.subplots(1, len(names), figsize=(3.9 * len(names), 3.6), sharex=True)
bins = np.linspace(0, 1, 31)
for ax, (name, r) in zip(axes, results.items()):
    p, thr = r["probs"], r["metrics"]["test_selected"]["threshold"]
    ax.hist(p[y_test == 0], bins=bins, alpha=0.55, color="#3b82b6", label="NHS", density=True)
    ax.hist(p[y_test == 1], bins=bins, alpha=0.55, color="#e05a47", label="HS", density=True)
    ax.axvline(0.50, color="#666666", ls=":", lw=1.1, label="0.50")
    ax.axvline(thr, color="black", ls="--", lw=1.3, label=f"OOF {thr:.2f}")
    ax.set(title=name, xlabel="P(HS)", xlim=(0, 1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, loc="upper center")
axes[0].set_ylabel("Density")
fig.suptitle("Predicted P(HS) Distributions on Official Test Set", fontsize=12, fontweight="bold", y=1.03)
fig.tight_layout()
save_plot(fig, "01_prob_histograms.png")

# 4. PR curves
fig, ax = plt.subplots(figsize=(7.6, 5.4))
prev = float(y_test.mean())
ax.axhline(prev, color="#777777", ls=":", lw=1.1, label=f"No-skill (HS={prev:.3f})")
for name, r in results.items():
    pr, rec, _ = precision_recall_curve(y_test, r["probs"])
    ts, td, c = r["metrics"]["test_selected"], r["metrics"]["test_default"], r["color"]
    ax.plot(rec, pr, color=c, lw=1.8, label=f"{name} (AP={ts['pr_auc']:.3f})")
    ax.scatter([ts["recall"]], [ts["precision"]], color=c, s=55, zorder=5, edgecolor="white", lw=0.8)
    ax.scatter([td["recall"]], [td["precision"]], facecolor="white", edgecolor=c, s=42, zorder=4, lw=1.3)
ax.scatter([], [], color="black", s=50, label="Filled dot = OOF-selected thr")
ax.scatter([], [], facecolor="white", edgecolor="black", s=42, lw=1.3, label="Hollow dot = default 0.50")
ax.set(xlim=(0, 1.01), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
ax.set_title("Precision-Recall Curves (Official Test Set)", fontsize=12, fontweight="bold")
ax.grid(alpha=0.25)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
save_plot(fig, "02_pr_curves.png")

# 5. ROC curves with zoomed inset
fig, ax = plt.subplots(figsize=(7.6, 5.4))
ax.plot([0, 1], [0, 1], "k--", lw=0.9, label="Random (AUC=0.500)")
inset = ax.inset_axes([0.36, 0.38, 0.59, 0.49])
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["probs"])
    ts, c = r["metrics"]["test_selected"], r["color"]
    ax.plot(fpr, tpr, color=c, lw=1.8, label=f"{name} (AUC={auc(fpr, tpr):.4f})")
    ax.scatter([ts["fpr"]], [ts["recall"]], color=c, s=50, zorder=5, edgecolor="white", lw=0.8)
    inset.plot(fpr, tpr, color=c, lw=1.6)
    inset.scatter([ts["fpr"]], [ts["recall"]], color=c, s=40, zorder=5, edgecolor="white", lw=0.7)
ax.scatter([], [], color="black", s=45, label="Dot = OOF-selected thr")
inset.set(xlim=(0, 0.08), ylim=(0.88, 1.005))
inset.set_title("Zoom: FPR ≤ 0.08, TPR ≥ 0.88", fontsize=8)
inset.tick_params(labelsize=7)
inset.grid(alpha=0.25)
ax.set(xlim=(-0.005, 1), ylim=(0, 1.02), xlabel="False Positive Rate", ylabel="True Positive Rate (Recall)")
ax.set_title("ROC Curves (Official Test Set)", fontsize=12, fontweight="bold")
ax.grid(alpha=0.25)
ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(0.98, 0.01), ncol=2)
fig.tight_layout()
save_plot(fig, "03_roc_curves.png")

# 6. Confusion matrices (OOF-selected vs default 0.50)
fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 6.8))
for col, (name, r) in enumerate(results.items()):
    for row, (key, tag) in enumerate([("test_selected", "OOF"), ("test_default", "Default")]):
        m, ax = r["metrics"][key], axes[row, col]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i, lbl_row in enumerate([["TN", "FP"], ["FN", "TP"]]):
            for j, lbl in enumerate(lbl_row):
                ax.text(j, i, f"{lbl}\n{cm[i, j]}\n({100 * norm[i, j]:.1f}%)", ha="center", va="center",
                        fontsize=9, fontweight="bold", color="white" if norm[i, j] >= 0.55 else "#111111")
        ax.set_xticks([0, 1], ["Pred NHS", "Pred HS"], fontsize=8)
        ax.set_yticks([0, 1], ["Actual NHS", "Actual HS"], fontsize=8)
        ax.set_title(f"{name}\n{tag} thr={m['threshold']:.2f} | Rec={m['recall']:.3f} Prec={m['precision']:.3f}", fontsize=9)
axes[0, 0].set_ylabel("OOF-Selected Threshold", fontsize=9, fontweight="bold")
axes[1, 0].set_ylabel("Default Threshold (0.50)", fontsize=9, fontweight="bold")
fig.suptitle("Confusion Matrices on Official Test Set (color = row %; count & % shown)", fontsize=12, fontweight="bold", y=1.01)
fig.tight_layout()
save_plot(fig, "04_confusion_matrices.png")

# 7. F1 bar (default vs OOF-selected)
f1_def = [results[n]["metrics"]["test_default"]["f1"] for n in names]
f1_sel = [results[n]["metrics"]["test_selected"]["f1"] for n in names]
thrs = [results[n]["metrics"]["test_selected"]["threshold"] for n in names]
fig, ax = plt.subplots(figsize=(8.4, 4.6))
b1 = ax.bar(x - 0.18, f1_def, width=0.36, color="#b8c4d0", edgecolor="#556677", lw=0.7, label="Default thr = 0.50")
b2 = ax.bar(x + 0.18, f1_sel, width=0.36, color=colors, edgecolor="#222222", lw=0.7, label="OOF-selected thr")
for bar, v in zip(b1, f1_def):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
for bar, v, t in zip(b2, f1_sel, thrs):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}\n(t={t:.2f})", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x, names, rotation=15, ha="right", fontsize=9)
ax.set(ylim=(0, 1.12), ylabel="F1 Score")
ax.set_title("Official Test F1 Score: Default (0.50) vs OOF-Selected Threshold", fontsize=12, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.99))
fig.tight_layout()
save_plot(fig, "05_f1_bar.png")

# 8. Multi-metric comparison (OOF-selected threshold)
metric_keys = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("accuracy", "Accuracy"),
               ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("specificity", "Specificity")]
xm, w = np.arange(len(metric_keys)), 0.8 / len(names)
fig, ax = plt.subplots(figsize=(11.5, 5.2))
for i, (name, c) in enumerate(zip(names, colors)):
    vals = [results[name]["metrics"]["test_selected"][k] for k, _ in metric_keys]
    bars = ax.bar(xm + (i - (len(names) - 1) / 2) * w, vals, width=w * 0.92, color=c, label=name)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
ax.set_xticks(xm, [lbl for _, lbl in metric_keys], fontsize=10)
ax.set(ylim=(0, 1.14), ylabel="Score")
ax.set_title("Official Test Metrics Comparison (OOF-Selected Threshold)", fontsize=12, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.00))
fig.tight_layout()
save_plot(fig, "06_metrics_comparison.png")

# 9. Generalization gap (5-fold CV vs Train OOF vs Official Test)
panels = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC (AP)"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1 Score")]
short_names = [n.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF") for n in names]
fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 4.4), sharey=True)
for ax, (k, lbl) in zip(axes, panels):
    cv_m = [results[n]["metrics"]["cv_fold_summary"][k]["mean"] for n in names]
    cv_s = [results[n]["metrics"]["cv_fold_summary"][k]["std"] for n in names]
    oof_v = [results[n]["metrics"]["oof_selected"][k] for n in names]
    tst_v = [results[n]["metrics"]["test_selected"][k] for n in names]
    ax.bar(x - 0.25, cv_m, width=0.25, yerr=cv_s, capsize=2.5, color="#4e79a7", label="5-fold CV (thr=0.50)")
    ax.bar(x, oof_v, width=0.25, color="#f28e2b", label="Train OOF (OOF thr)")
    ax.bar(x + 0.25, tst_v, width=0.25, color="#59a14f", label="Official Test (OOF thr)")
    for xi, v in zip(x + 0.25, tst_v):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x, short_names, rotation=25, ha="right", fontsize=8)
    ax.set(ylim=(0, 1.13), title=lbl)
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Score")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Generalization Gap: 5-Fold CV vs Train OOF vs Official Test", fontsize=12, fontweight="bold", y=1.10)
fig.tight_layout()
save_plot(fig, "07_cv_vs_test.png")

# 10. Feature importance / standardized coefficients
fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 5.2))
for ax, (name, r) in zip(axes, results.items()):
    df, c = r["imp"], r["color"]
    if "final_coef" in df.columns:
        df = df.sort_values("abs_final_coef")
        vals, stds = df["final_coef"].to_numpy(), df["cv_std_coef"].to_numpy()
        c, xlabel = ["#c44e52" if v >= 0 else "#4c72b0" for v in vals], "Std Coef (±CV std)\nred=HS+, blue=NHS+"
        ax.axvline(0, color="black", lw=0.8)
    elif "cv_perm_pr_auc_mean" in df.columns:
        df = df.sort_values("cv_perm_pr_auc_mean")
        vals, stds, xlabel = df["cv_perm_pr_auc_mean"].to_numpy(), df["cv_perm_pr_auc_std"].to_numpy(), "CV Perm ΔPR-AUC (±std)"
        ax.axvline(0, color="black", lw=0.8)
    else:
        df = df.sort_values("final_importance")
        vals, stds, xlabel = df["final_importance"].to_numpy(), df["cv_std_importance"].to_numpy(), "Importance (±CV std)"
    ax.barh(df["feature"].str.replace("center_", "c_", regex=False), vals, xerr=stds, capsize=2, color=c)
    ax.set(title=name, xlabel=xlabel)
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="x", alpha=0.25)
fig.suptitle("Feature Importance / Standardized Coefficients by Model (c_ = center_)", fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout()
save_plot(fig, "08_feature_importance.png")