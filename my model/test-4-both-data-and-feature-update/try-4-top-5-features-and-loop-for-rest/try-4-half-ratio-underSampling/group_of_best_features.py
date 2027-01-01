import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "best_groups"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRY_LABEL = "Random Undersampling 1:2"

MODELS = [
    ("Random Forest", "random_forest"),
    ("Logistic Regression", "logistic_regression"),
    ("SVM", "svm"),
    ("XGBoost", "xgboost"),
    ("LightGBM", "lightgbm"),
]

CATEGORIES = [
    ("highest_precision", "Highest Precision", "#2b8cbe"),
    ("highest_recall", "Highest Recall", "#e6550d"),
    ("overall", "Overall (Best F1)", "#31a354"),
]


def short_feat(name):
    return name.replace("center_", "c_")


def pick_best(df, cat_key):
    if cat_key == "highest_precision":
        sort_cols = ["test_precision", "test_recall", "test_f1", "test_pr_auc", "total_features"]
    elif cat_key == "highest_recall":
        sort_cols = ["test_recall", "test_precision", "test_f1", "test_pr_auc", "total_features"]
    elif cat_key == "overall":
        sort_cols = ["test_f1", "test_precision", "test_recall", "test_pr_auc", "total_features"]
    else:
        raise ValueError(f"Unknown category: {cat_key}")
    return df.sort_values(sort_cols, ascending=[False, False, False, False, True]).iloc[0]


def save_metrics_plot(summary_df):
    model_names = [m[0] for m in MODELS]
    short_names = [n.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF") for n in model_names]
    x = np.arange(len(model_names))
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), sharey=True)
    for ax, (col, title) in zip(axes, [("test_precision", "Precision"), ("test_recall", "Recall"), ("test_f1", "F1 Score")]):
        for i, (cat_key, label, color) in enumerate(CATEGORIES):
            vals = [float(summary_df[(summary_df["model"] == m) & (summary_df["category"] == cat_key)].iloc[0][col]) for m in model_names]
            feats = [int(summary_df[(summary_df["model"] == m) & (summary_df["category"] == cat_key)].iloc[0]["total_features"]) for m in model_names]
            bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.9, color=color, edgecolor="#222222", lw=0.4, label=label)
            for bar, v, nf in zip(bars, vals, feats):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f} ({nf}f)", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax.set_xticks(x, short_names, rotation=15, ha="right", fontsize=9)
        ax.set(ylim=(0.45, 1.15), title=title)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Best Feature Groups — {TRY_LABEL} (Test Precision, Recall, and F1)", fontsize=12, fontweight="bold", y=1.10)
    fig.tight_layout()
    path = OUT_DIR / "01_best_groups_metrics.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


def save_table_plot(summary_df):
    cat_labels = {k: lbl for k, lbl, _ in CATEGORIES}
    rows = []
    for _, r in summary_df.iterrows():
        added = r["added_features"]
        added_txt = ", ".join(short_feat(f) for f in added.split(";")) if added else "(none)"
        rows.append([
            r["model"].replace("Logistic Regression", "LogReg").replace("Random Forest", "RF"),
            cat_labels[r["category"]],
            f"{int(r['iteration'])}",
            f"{int(r['total_features'])}",
            f"{r['oof_threshold']:.2f}",
            f"{r['test_precision']:.4f}",
            f"{r['test_recall']:.4f}",
            f"{r['test_f1']:.4f}",
            f"{r['test_pr_auc']:.4f}",
            f"{r['test_roc_auc']:.4f}",
            f"{int(r['test_fp'])} / {int(r['test_fn'])}",
            textwrap.fill(added_txt, width=54),
        ])

    headers = ["Model", "Category", "Iter", "Feats", "Thr", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "FP / FN", "Added Features (c_ = center_)"]
    col_widths = [0.072, 0.128, 0.036, 0.040, 0.040, 0.062, 0.058, 0.058, 0.058, 0.062, 0.062, 0.324]

    fig, ax = plt.subplots(figsize=(17.5, 8.4))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, colWidths=col_widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.6)
    table.scale(1.0, 2.1)

    for (ri, ci), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.6)
        if ri == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            block = (ri - 1) // 3
            cell.set_facecolor("#f7f9fb" if block % 2 == 0 else "#ffffff")
            if ci == 11:
                cell.set_text_props(ha="left")
                cell.PAD = 0.02

    ax.set_title(f"Best Feature Groups Summary — {TRY_LABEL} (Test-Ranked: Optimistic)", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    path = OUT_DIR / "02_best_groups_table.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


def main():
    records = []
    oof_records = []
    for model_name, subdir in MODELS:
        csv_path = BASE_DIR / subdir / "feature_combination_results.csv"
        df = pd.read_csv(csv_path)
        df["added_features"] = df["added_features"].fillna("").astype(str)
        for cat_key, _, _ in CATEGORIES:
            row = pick_best(df, cat_key).to_dict()
            records.append({"model": model_name, "category": cat_key, **row})

        metrics = json.loads((BASE_DIR / subdir / "metrics.json").read_text(encoding="utf-8"))
        sel_iter = int(metrics["selected_iteration"])
        oof_row = df[df["iteration"] == sel_iter].iloc[0].to_dict()
        oof_records.append({"model": model_name, **oof_row})

    summary_df = pd.DataFrame(records)
    csv_out = OUT_DIR / "best_groups_summary.csv"
    summary_df.to_csv(csv_out, index=False)
    print(f"saved: {csv_out}")

    oof_df = pd.DataFrame(oof_records)
    oof_out = OUT_DIR / "oof_selected_summary.csv"
    oof_df.to_csv(oof_out, index=False)
    print(f"saved: {oof_out}")

    save_metrics_plot(summary_df)
    save_table_plot(summary_df)


if __name__ == "__main__":
    main()
