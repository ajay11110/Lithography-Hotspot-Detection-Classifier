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
        v_base, v_under = df[f"{key}_base"].to_numpy(), df[f"{key}_under"].to_numpy()
        b1 = ax.bar(x - w / 2, v_base, width=w, color="#4e79a7", label="Direct 1:3.43 (test-1)")
        b2 = ax.bar(x + w / 2, v_under, width=w, color="#f28e2b", label="Under 1:2 (try-4)")
        for bar, v in zip(b1, v_base):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        for bar, v in zip(b2, v_under):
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
        m_base = load_test_selected(BASE_DIR, subdir)
        m_under = load_test_selected(CUR_DIR, subdir)
        rows.append({
            "model": name,
            "thr_base": m_base["threshold"], "thr_under": m_under["threshold"],
            "recall_base": m_base["recall"], "recall_under": m_under["recall"], "recall_delta": m_under["recall"] - m_base["recall"],
            "precision_base": m_base["precision"], "precision_under": m_under["precision"], "precision_delta": m_under["precision"] - m_base["precision"],
            "f1_base": m_base["f1"], "f1_under": m_under["f1"], "f1_delta": m_under["f1"] - m_base["f1"],
            "pr_auc_base": m_base["pr_auc"], "pr_auc_under": m_under["pr_auc"], "pr_auc_delta": m_under["pr_auc"] - m_base["pr_auc"],
            "roc_auc_base": m_base["roc_auc"], "roc_auc_under": m_under["roc_auc"], "roc_auc_delta": m_under["roc_auc"] - m_base["roc_auc"],
            "tp_base": m_base["tp"], "tp_under": m_under["tp"],
            "fp_base": m_base["fp"], "fp_under": m_under["fp"],
            "fn_base": m_base["fn"], "fn_under": m_under["fn"],
        })

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "comparison_vs_baseline.csv"
    df.to_csv(csv_path, index=False)

    print("Official Test — OOF-selected threshold (test-1 direct vs try-4 Under 1:2):")
    cols = ["model", "thr_base", "thr_under", "recall_base", "recall_under", "recall_delta",
            "precision_base", "precision_under", "precision_delta", "fp_base", "fp_under", "fn_base", "fn_under"]
    print(df[cols].round(4).to_string(index=False))
    print(f"\nsaved: {csv_path}")

    plot_grouped(
        df,
        [("recall", "Recall (OOF thr)"), ("precision", "Precision (OOF thr)")],
        "01_recall_precision_compare.png",
        "Official Test: Direct (test-1) vs Under 1:2 (OOF-Selected Threshold)",
    )
    plot_grouped(
        df,
        [("f1", "F1 (OOF thr)"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")],
        "02_f1_auc_compare.png",
        "Official Test: F1, PR-AUC, and ROC-AUC (Direct vs Under 1:2)",
    )


if __name__ == "__main__":
    main()
