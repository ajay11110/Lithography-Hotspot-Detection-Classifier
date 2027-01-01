import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MY_MODEL_DIR = BASE_DIR.parent.parent
TEST1_DIR = MY_MODEL_DIR / "test-1-direct-data-with-all-features"
TEST2_TRY4_DIR = MY_MODEL_DIR / "test-2-direct-data-feature-reduction" / "try-4-top-5-features-and-loop-for-rest"
TEST3_DIR = MY_MODEL_DIR / "test-3-update-data-all-features"
OUT_DIR = BASE_DIR / "comparison_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRIES = [
    ("try-1-equal-ratio-smote", "SMOTE 1:1"),
    ("try-2-equal-ratio-underSampling", "Under 1:1"),
    ("try-3-half-ratio-smote", "SMOTE 1:2"),
    ("try-4-half-ratio-underSampling", "Under 1:2"),
]
MODELS = [
    ("Random Forest", "random_forest"),
    ("Logistic Regression", "logistic_regression"),
    ("SVM", "svm"),
    ("XGBoost", "xgboost"),
    ("LightGBM", "lightgbm"),
]


def short_model(name):
    return name.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF")


def main():
    oof_rows = []
    best_group_rows = []

    for try_dir, label in TRIES:
        t4_try = BASE_DIR / try_dir
        t3_try = TEST3_DIR / try_dir
        bg = pd.read_csv(t4_try / "best_groups" / "best_groups_summary.csv")
        bg["added_features"] = bg["added_features"].fillna("").astype(str)
        bg.insert(0, "try", try_dir)
        bg.insert(1, "method_label", label)
        best_group_rows.append(bg)

        for model_name, subdir in MODELS:
            t1 = json.loads((TEST1_DIR / subdir / "metrics.json").read_text(encoding="utf-8"))["test_selected"]
            t3 = json.loads((t3_try / subdir / "metrics.json").read_text(encoding="utf-8"))["test_selected"]
            m4 = json.loads((t4_try / subdir / "metrics.json").read_text(encoding="utf-8"))
            t4 = m4["test_selected"]
            oof_rows.append({
                "try": try_dir,
                "method_label": label,
                "model": model_name,
                "iteration": int(m4["selected_iteration"]),
                "total_features": int(len(m4["features"])),
                "added_features": ";".join(m4["selected_added_features"]),
                "oof_thr": float(t4["threshold"]),
                "test_precision": float(t4["precision"]),
                "test_recall": float(t4["recall"]),
                "test_f1": float(t4["f1"]),
                "test_pr_auc": float(t4["pr_auc"]),
                "test_roc_auc": float(t4["roc_auc"]),
                "test_tp": int(t4["tp"]),
                "test_fp": int(t4["fp"]),
                "test_fn": int(t4["fn"]),
                "delta_f1_vs_t1": float(t4["f1"] - t1["f1"]),
                "delta_f1_vs_t3": float(t4["f1"] - t3["f1"]),
                "delta_pr_auc_vs_t1": float(t4["pr_auc"] - t1["pr_auc"]),
                "delta_pr_auc_vs_t3": float(t4["pr_auc"] - t3["pr_auc"]),
                "delta_recall_vs_t1": float(t4["recall"] - t1["recall"]),
                "delta_precision_vs_t1": float(t4["precision"] - t1["precision"]),
            })

    oof_df = pd.DataFrame(oof_rows)
    oof_df.to_csv(OUT_DIR / "all_tries_oof_selected.csv", index=False)

    bg_all = pd.concat(best_group_rows, ignore_index=True)
    bg_all.to_csv(OUT_DIR / "all_tries_best_groups.csv", index=False)

    # Compare overall test-ranked F1 across test-1, test-2/try-4, test-3, and test-4
    t2_bg = pd.read_csv(TEST2_TRY4_DIR / "best_groups" / "best_groups_summary.csv")
    t2_overall = t2_bg[t2_bg["category"] == "overall"].set_index("model")
    t1_map = {
        m: json.loads((TEST1_DIR / s / "metrics.json").read_text(encoding="utf-8"))["test_selected"]
        for m, s in MODELS
    }
    t4_overall = bg_all[bg_all["category"] == "overall"]

    # Plot 1: Leak-free OOF-selected F1 & PR-AUC across all 4 tries vs test-1
    model_names = [m[0] for m in MODELS]
    x = np.arange(len(model_names))
    labels_x = [short_model(n) for n in model_names]
    palette = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    w = 0.16

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), sharey=True)
    for ax, (col, title) in zip(axes, [("test_f1", "Test F1 (Leak-Free OOF Winner)"), ("test_pr_auc", "Test PR-AUC (Leak-Free OOF Winner)"), ("test_recall", "Test Recall (Leak-Free OOF Winner)")]):
        base_key = col.replace("test_", "")
        v_t1 = [float(t1_map[m][base_key]) for m in model_names]
        ax.bar(x - 2 * w, v_t1, width=w * 0.92, color=palette[0], edgecolor="#222", lw=0.35, label="Test-1 (Direct 12f)")
        for idx, (try_dir, label) in enumerate(TRIES):
            sub = oof_df[oof_df["try"] == try_dir].set_index("model")
            vals = [float(sub.loc[m, col]) for m in model_names]
            ax.bar(x + (idx - 1) * w, vals, width=w * 0.92, color=palette[idx + 1], edgecolor="#222", lw=0.35, label=f"Test-4 {label}")
        ax.set_xticks(x, labels_x, rotation=15, ha="right", fontsize=9)
        ax.set(ylim=(0.50, 1.05), title=title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Test-4 All Tries — Leak-Free OOF-Selected Feature Subsets vs Test-1", fontsize=12.5, fontweight="bold", y=1.10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_all_tries_oof_selected.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Optimistic test-ranked best F1 across Test-1, Test-2/try-4, and Test-4 tries
    palette2 = ["#7f7f7f", "#9467bd", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    w2 = 0.135
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), sharey=True)
    for ax, (col, title) in zip(axes, [("test_f1", "Best Overall F1"), ("test_precision", "Precision at Best F1"), ("test_recall", "Recall at Best F1")]):
        base_key = col.replace("test_", "")
        v_t1 = [float(t1_map[m][base_key]) for m in model_names]
        v_t2 = [float(t2_overall.loc[m, col]) for m in model_names]
        ax.bar(x - 2.5 * w2, v_t1, width=w2 * 0.92, color=palette2[0], edgecolor="#222", lw=0.35, label="Test-1 (Direct 12f)")
        ax.bar(x - 1.5 * w2, v_t2, width=w2 * 0.92, color=palette2[1], edgecolor="#222", lw=0.35, label="Test-2 Try-4 (Direct)")
        for idx, (try_dir, label) in enumerate(TRIES):
            sub = t4_overall[t4_overall["try"] == try_dir].set_index("model")
            vals = [float(sub.loc[m, col]) for m in model_names]
            ax.bar(x + (idx - 0.5) * w2, vals, width=w2 * 0.92, color=palette2[idx + 2], edgecolor="#222", lw=0.35, label=f"Test-4 {label}")
        ax.set_xticks(x, labels_x, rotation=15, ha="right", fontsize=9)
        ax.set(ylim=(0.50, 1.05), title=title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Test-4 All Tries — Test-Ranked Best F1 Subsets vs Test-1 & Test-2/Try-4 (Optimistic)", fontsize=12.5, fontweight="bold", y=1.10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_all_tries_test_ranked_f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save cross-try summary table (mean deltas per try)
    mean_rows = []
    for try_dir, label in TRIES:
        sub_oof = oof_df[oof_df["try"] == try_dir]
        sub_ov = t4_overall[t4_overall["try"] == try_dir]
        mean_rows.append({
            "try": try_dir,
            "method_label": label,
            "oof_mean_f1": float(sub_oof["test_f1"].mean()),
            "oof_mean_pr_auc": float(sub_oof["test_pr_auc"].mean()),
            "oof_mean_delta_f1_vs_t1": float(sub_oof["delta_f1_vs_t1"].mean()),
            "oof_mean_delta_f1_vs_t3": float(sub_oof["delta_f1_vs_t3"].mean()),
            "oof_mean_delta_pr_auc_vs_t1": float(sub_oof["delta_pr_auc_vs_t1"].mean()),
            "oof_mean_delta_pr_auc_vs_t3": float(sub_oof["delta_pr_auc_vs_t3"].mean()),
            "best_oof_model": str(sub_oof.sort_values("test_f1", ascending=False).iloc[0]["model"]),
            "best_oof_f1": float(sub_oof["test_f1"].max()),
            "best_test_ranked_model": str(sub_ov.sort_values("test_f1", ascending=False).iloc[0]["model"]),
            "best_test_ranked_f1": float(sub_ov["test_f1"].max()),
        })
    mean_df = pd.DataFrame(mean_rows)
    mean_df.to_csv(OUT_DIR / "tries_mean_summary.csv", index=False)
    print(f"saved: {OUT_DIR / 'all_tries_oof_selected.csv'}")
    print(f"saved: {OUT_DIR / 'all_tries_best_groups.csv'}")
    print(f"saved: {OUT_DIR / 'tries_mean_summary.csv'}")
    print(f"saved: {OUT_DIR / '01_all_tries_oof_selected.png'}")
    print(f"saved: {OUT_DIR / '02_all_tries_test_ranked_f1.png'}")


if __name__ == "__main__":
    main()
