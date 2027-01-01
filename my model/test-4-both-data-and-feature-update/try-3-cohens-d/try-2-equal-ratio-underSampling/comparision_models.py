import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CUR_DIR = Path(__file__).resolve().parent
MY_MODEL_DIR = CUR_DIR.parent.parent.parent
TEST1_DIR = MY_MODEL_DIR / "test-1-direct-data-with-all-features"
TEST2_DIR = MY_MODEL_DIR / "test-2-direct-data-feature-reduction" / "try-3-cohens-d"
TEST3_DIR = MY_MODEL_DIR / "test-3-update-data-all-features" / "try-2-equal-ratio-underSampling"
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


def build_df(ref_dir: Path, ref_tag: str) -> pd.DataFrame:
    rows = []
    for name, subdir in MODELS:
        mr = load_test_selected(ref_dir, subdir)
        mc = load_test_selected(CUR_DIR, subdir)
        rows.append({
            "model": name,
            f"thr_{ref_tag}": mr["threshold"], "thr_t4": mc["threshold"],
            f"recall_{ref_tag}": mr["recall"], "recall_t4": mc["recall"], "recall_delta": mc["recall"] - mr["recall"],
            f"precision_{ref_tag}": mr["precision"], "precision_t4": mc["precision"], "precision_delta": mc["precision"] - mr["precision"],
            f"f1_{ref_tag}": mr["f1"], "f1_t4": mc["f1"], "f1_delta": mc["f1"] - mr["f1"],
            f"pr_auc_{ref_tag}": mr["pr_auc"], "pr_auc_t4": mc["pr_auc"], "pr_auc_delta": mc["pr_auc"] - mr["pr_auc"],
            f"roc_auc_{ref_tag}": mr["roc_auc"], "roc_auc_t4": mc["roc_auc"], "roc_auc_delta": mc["roc_auc"] - mr["roc_auc"],
            f"tp_{ref_tag}": mr["tp"], "tp_t4": mc["tp"],
            f"fp_{ref_tag}": mr["fp"], "fp_t4": mc["fp"],
            f"fn_{ref_tag}": mr["fn"], "fn_t4": mc["fn"],
        })
    return pd.DataFrame(rows)


def plot_grouped(df: pd.DataFrame, ref_tag: str, ref_label: str, metrics: list[tuple[str, str]], out_name: str, title: str) -> None:
    x = np.arange(len(df))
    short = [n.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF") for n in df["model"]]
    w = 0.36
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.4), sharey=True)
    if len(metrics) == 1:
        axes = [axes]
    for ax, (key, label) in zip(axes, metrics):
        vr, vt4 = df[f"{key}_{ref_tag}"].to_numpy(), df[f"{key}_t4"].to_numpy()
        b1 = ax.bar(x - w / 2, vr, width=w, color="#4e79a7", label=ref_label)
        b2 = ax.bar(x + w / 2, vt4, width=w, color="#f28e2b", label="Cohen d 11f + Under 1:1")
        for bar, v in zip(b1, vr):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        for bar, v in zip(b2, vt4):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x, short, rotation=15, ha="right", fontsize=9)
        ax.set(ylim=(0, 1.12), title=label)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.09)
    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df1 = build_df(TEST1_DIR, "ref")
    df1.to_csv(OUT_DIR / "compare_vs_test1.csv", index=False)
    plot_grouped(df1, "ref", "Test-1 (Direct 12f)", [("recall", "Recall"), ("precision", "Precision")], "01_vs_test1_recall_precision.png", "Cohen d 11f + Under 1:1 vs Test-1 (OOF thr)")
    plot_grouped(df1, "ref", "Test-1 (Direct 12f)", [("f1", "F1"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")], "02_vs_test1_f1_auc.png", "Cohen d 11f + Under 1:1 vs Test-1: F1 & AUC")

    df2 = build_df(TEST2_DIR, "ref")
    df2.to_csv(OUT_DIR / "compare_vs_test2.csv", index=False)

    df3 = build_df(TEST3_DIR, "ref")
    df3.to_csv(OUT_DIR / "compare_vs_test3.csv", index=False)
    plot_grouped(df3, "ref", "Test-3 (Under 1:1 12f)", [("recall", "Recall"), ("precision", "Precision")], "03_vs_test3_recall_precision.png", "Cohen d 11f + Under 1:1 vs Test-3 (OOF thr)")
    plot_grouped(df3, "ref", "Test-3 (Under 1:1 12f)", [("f1", "F1"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")], "04_vs_test3_f1_auc.png", "Cohen d 11f + Under 1:1 vs Test-3: F1 & AUC")
    print("Saved comparison CSVs and plots to:", OUT_DIR)


if __name__ == "__main__":
    main()
