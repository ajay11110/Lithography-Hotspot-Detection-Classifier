import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

BASE_DIR = Path(__file__).resolve().parent
MY_MODEL_DIR = BASE_DIR.parent
OUT_DIR = BASE_DIR / "comparison_plots"

CANDIDATES = [
    ("test-1 RF (12f)", MY_MODEL_DIR / "test-1-direct-data-with-all-features" / "random_forest"),
    ("test-3 SMOTE1:2 SVM (12f)", MY_MODEL_DIR / "test-3-update-data-all-features" / "try-3-half-ratio-smote" / "svm"),
    ("test-4 SMOTE1:2 SVM (8f)", MY_MODEL_DIR / "test-4-both-data-and-feature-update" / "try-4-top-5-features-and-loop-for-rest" / "try-3-half-ratio-smote" / "svm"),
    ("test-4 SMOTE1:1 RF (8f)", MY_MODEL_DIR / "test-4-both-data-and-feature-update" / "try-4-top-5-features-and-loop-for-rest" / "try-1-equal-ratio-smote" / "random_forest"),
    ("CNN v1 (1200x1200 GAP)", BASE_DIR / "cnn_outputs"),
    ("CNN v2 (512 3ch+Grid+Focal)", BASE_DIR / "cnn_outputs_v2"),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for name, d in CANDIDATES:
        if not (d / "metrics.json").exists():
            continue
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["test_selected"]
        rows.append({
            "model": name, "thr": m["threshold"], "recall": m["recall"],
            "precision": m["precision"], "f1": m["f1"],
            "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
        })
        preds.append((name, pd.read_csv(d / "test_predictions.csv")))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "cnn_vs_ml_summary.csv", index=False)
    print(df.round(4).to_string(index=False))

    x = np.arange(len(df))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    for i, (col, lbl) in enumerate([("recall", "Recall"), ("precision", "Precision"), ("f1", "F1")]):
        bars = ax.bar(x + (i - 1) * w, df[col], width=w * 0.9, label=lbl)
        for b, v in zip(bars, df[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x, df["model"], rotation=15, ha="right", fontsize=8.5)
    ax.set(ylim=(0, 1.12), ylabel="Score", title="Official Test: CNN v1/v2 vs Best ML Models (OOF Threshold)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for name, p in preds:
        y, s = p["label"].to_numpy(), p["prob_hs"].to_numpy()
        prec, rec, _ = precision_recall_curve(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        ax1.plot(rec, prec, label=f"{name} ({average_precision_score(y, s):.3f})")
        ax2.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, s):.3f})")
    ax1.set(xlabel="Recall", ylabel="Precision", title="PR Curves")
    ax2.set(xlabel="FPR", ylabel="TPR", title="ROC Curves")
    ax1.grid(alpha=0.25); ax2.grid(alpha=0.25)
    ax1.legend(fontsize=7.5); ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_pr_roc_overlay.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plots and CSV to: {OUT_DIR}")


if __name__ == "__main__":
    main()
