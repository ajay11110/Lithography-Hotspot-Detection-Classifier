import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CUR_DIR = Path(__file__).resolve().parent
BASE_DIR = CUR_DIR.parent.parent / "test-1-direct-data-with-all-features"
OUT_DIR = CUR_DIR / "comparison_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("Random Forest", "random_forest"),
    ("Logistic Regression", "logistic_regression"),
    ("SVM", "svm"),
    ("XGBoost", "xgboost"),
    ("LightGBM", "lightgbm"),
]


def load_test_selected(root: Path, subdir: str) -> dict:
    return json.loads((root / subdir / "metrics.json").read_text(encoding="utf-8"))["test_selected"]


def plot_grouped(df: pd.DataFrame, metrics: list[tuple[str, str]], out_name: str, title: str) -> None:
    x = np.arange(len(df))
    short = [n.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF") for n in df["model"]]
    w = 0.36
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.4), sharey=True)
    if len(metrics) == 1:
        axes = [axes]

    for ax, (key, label) in zip(axes, metrics):
        v12, v11 = df[f"{key}_12"].to_numpy(), df[f"{key}_11"].to_numpy()
        b1 = ax.bar(x - w / 2, v12, width=w, color="#4e79a7", label="12 features (test-1)")
        b2 = ax.bar(x + w / 2, v11, width=w, color="#f28e2b", label="11 features (try-3-cohens-d)")
        for bar, v in zip(b1, v12):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        for bar, v in zip(b2, v11):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x, short, rotation=15, ha="right", fontsize=9)
        ax.set(ylim=(0, 1.12), title=label)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Score")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.09)
    fig.tight_layout()
    path = OUT_DIR / out_name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


def main() -> None:
    rows = []
    for name, subdir in MODELS:
        m12 = load_test_selected(BASE_DIR, subdir)
        m11 = load_test_selected(CUR_DIR, subdir)
        rows.append({
            "model": name,
            "thr_12": m12["threshold"], "thr_11": m11["threshold"],
            "recall_12": m12["recall"], "recall_11": m11["recall"], "recall_delta": m11["recall"] - m12["recall"],
            "precision_12": m12["precision"], "precision_11": m11["precision"], "precision_delta": m11["precision"] - m12["precision"],
            "f1_12": m12["f1"], "f1_11": m11["f1"], "f1_delta": m11["f1"] - m12["f1"],
            "pr_auc_12": m12["pr_auc"], "pr_auc_11": m11["pr_auc"], "pr_auc_delta": m11["pr_auc"] - m12["pr_auc"],
            "roc_auc_12": m12["roc_auc"], "roc_auc_11": m11["roc_auc"], "roc_auc_delta": m11["roc_auc"] - m12["roc_auc"],
            "tp_12": m12["tp"], "tp_11": m11["tp"],
            "fp_12": m12["fp"], "fp_11": m11["fp"],
            "fn_12": m12["fn"], "fn_11": m11["fn"],
        })

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "comparison_vs_baseline.csv"
    df.to_csv(csv_path, index=False)

    print("Official Test — OOF-selected threshold (12-feat vs 11-feat):")
    cols = ["model", "thr_12", "thr_11", "recall_12", "recall_11", "recall_delta",
            "precision_12", "precision_11", "precision_delta", "fp_12", "fp_11", "fn_12", "fn_11"]
    print(df[cols].round(4).to_string(index=False))
    print(f"\nsaved: {csv_path}")

    plot_grouped(
        df,
        [("recall", "Recall (OOF thr)"), ("precision", "Precision (OOF thr)")],
        "01_recall_precision_compare.png",
        "Official Test: 12 Features vs 11 Features (OOF-Selected Threshold)",
    )
    plot_grouped(
        df,
        [("f1", "F1 (OOF thr)"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")],
        "02_f1_auc_compare.png",
        "Official Test: F1, PR-AUC, and ROC-AUC (12 vs 11 Features)",
    )


if __name__ == "__main__":
    main()
