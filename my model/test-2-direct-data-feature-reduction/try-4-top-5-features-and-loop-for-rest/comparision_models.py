import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TEST1_DIR = BASE_DIR.parent.parent / "test-1-direct-data-with-all-features"
OUT_DIR = BASE_DIR / "comparison_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("Random Forest", "random_forest"),
    ("Logistic Regression", "logistic_regression"),
    ("SVM", "svm"),
    ("XGBoost", "xgboost"),
    ("LightGBM", "lightgbm"),
]

# Order requested: Best Precision -> Best Recall -> Overall (Best F1)
CATEGORIES = [
    ("highest_precision", "Best Precision", "#2b8cbe"),
    ("highest_recall", "Best Recall", "#e6550d"),
    ("overall", "Overall (Best F1)", "#31a354"),
]


def short_model(name):
    return name.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF")


def pick_best(df, cat_key):
    if cat_key == "highest_precision":
        cols = ["test_precision", "test_recall", "test_f1", "test_pr_auc", "total_features"]
    elif cat_key == "highest_recall":
        cols = ["test_recall", "test_precision", "test_f1", "test_pr_auc", "total_features"]
    elif cat_key == "overall":
        cols = ["test_f1", "test_precision", "test_recall", "test_pr_auc", "total_features"]
    else:
        raise ValueError(f"Unknown category: {cat_key}")
    return df.sort_values(cols, ascending=[False, False, False, False, True]).iloc[0]


def save_plot(fig, filename):
    path = OUT_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")


def build_comparison_df():
    rows = []
    for model_name, subdir in MODELS:
        t1_metrics = json.loads((TEST1_DIR / subdir / "metrics.json").read_text(encoding="utf-8"))
        t1 = t1_metrics["test_selected"]

        t4_df = pd.read_csv(BASE_DIR / subdir / "feature_combination_results.csv")
        t4_df["added_features"] = t4_df["added_features"].fillna("").astype(str)

        for cat_key, _, _ in CATEGORIES:
            r = pick_best(t4_df, cat_key)
            rows.append({
                "model": model_name,
                "category": cat_key,
                "try4_iteration": int(r["iteration"]),
                "try4_features": int(r["total_features"]),
                "try4_added_features": r["added_features"],
                "test1_thr": float(t1["threshold"]),
                "try4_thr": float(r["oof_threshold"]),
                "test1_precision": float(t1["precision"]),
                "try4_precision": float(r["test_precision"]),
                "delta_precision": float(r["test_precision"] - t1["precision"]),
                "test1_recall": float(t1["recall"]),
                "try4_recall": float(r["test_recall"]),
                "delta_recall": float(r["test_recall"] - t1["recall"]),
                "test1_f1": float(t1["f1"]),
                "try4_f1": float(r["test_f1"]),
                "delta_f1": float(r["test_f1"] - t1["f1"]),
                "test1_pr_auc": float(t1["pr_auc"]),
                "try4_pr_auc": float(r["test_pr_auc"]),
                "delta_pr_auc": float(r["test_pr_auc"] - t1["pr_auc"]),
                "test1_roc_auc": float(t1["roc_auc"]),
                "try4_roc_auc": float(r["test_roc_auc"]),
                "delta_roc_auc": float(r["test_roc_auc"] - t1["roc_auc"]),
                "test1_tp": int(t1["tp"]),
                "try4_tp": int(r["test_tp"]),
                "test1_fp": int(t1["fp"]),
                "try4_fp": int(r["test_fp"]),
                "delta_fp": int(r["test_fp"] - t1["fp"]),
                "test1_fn": int(t1["fn"]),
                "try4_fn": int(r["test_fn"]),
                "delta_fn": int(r["test_fn"] - t1["fn"]),
            })
    return pd.DataFrame(rows)


def plot_metrics_grid(comp_df):
    model_names = [m[0] for m in MODELS]
    labels_x = [short_model(n) for n in model_names]
    x = np.arange(len(model_names))
    w = 0.36
    metrics = [
        ("precision", "Test Precision"),
        ("recall", "Test Recall"),
        ("f1", "Test F1"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.4), sharex=True, sharey=True)
    for ri, (cat_key, cat_lbl, cat_color) in enumerate(CATEGORIES):
        sub = comp_df[comp_df["category"] == cat_key]
        for ci, (mkey, mtitle) in enumerate(metrics):
            ax = axes[ri, ci]
            v1 = [float(sub[sub["model"] == m].iloc[0][f"test1_{mkey}"]) for m in model_names]
            v4 = [float(sub[sub["model"] == m].iloc[0][f"try4_{mkey}"]) for m in model_names]
            nf = [int(sub[sub["model"] == m].iloc[0]["try4_features"]) for m in model_names]

            b1 = ax.bar(x - w / 2, v1, width=w, color="#9e9e9e", edgecolor="#333333", lw=0.45,
                        label="Test-1 (12 feats)" if (ri == 0 and ci == 0) else None)
            b4 = ax.bar(x + w / 2, v4, width=w, color=cat_color, edgecolor="#222222", lw=0.45,
                        label="Try-4 (selected)" if (ri == 0 and ci == 0) else None)

            for bar, val in zip(b1, v1):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}",
                        ha="center", va="bottom", fontsize=6.6, rotation=90, color="#333333")
            for bar, val, nfeat in zip(b4, v4, nf):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f} ({nfeat}f)",
                        ha="center", va="bottom", fontsize=6.6, rotation=90, fontweight="bold")

            if ri == 0:
                ax.set_title(mtitle, fontsize=11, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{cat_lbl}\nScore", fontsize=9.5, fontweight="bold")
            if ri == 2:
                ax.set_xticks(x, labels_x, rotation=15, ha="right", fontsize=9)
            ax.set_ylim(0.50, 1.15)
            ax.grid(axis="y", alpha=0.25)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#9e9e9e", edgecolor="#333333", lw=0.5, label="Test-1 (All 12 features)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORIES[0][2], edgecolor="#222222", lw=0.5, label="Try-4: Best Precision"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORIES[1][2], edgecolor="#222222", lw=0.5, label="Try-4: Best Recall"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORIES[2][2], edgecolor="#222222", lw=0.5, label="Try-4: Overall (Best F1)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Official Test Comparison: Try-4 vs Test-1 (12 Features)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_plot(fig, "01_try4_vs_test1_metrics.png")


def plot_deltas(comp_df):
    model_names = [m[0] for m in MODELS]
    labels_x = [short_model(n) for n in model_names]
    x = np.arange(len(model_names))
    w = 0.25
    metric_specs = [
        ("delta_precision", "Δ Precision (Try-4 − Test-1)"),
        ("delta_recall", "Δ Recall (Try-4 − Test-1)"),
        ("delta_f1", "Δ F1 (Try-4 − Test-1)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
    for ax, (col, title) in zip(axes, metric_specs):
        ax.axhline(0, color="#222222", lw=0.9)
        for i, (cat_key, cat_lbl, cat_color) in enumerate(CATEGORIES):
            sub = comp_df[comp_df["category"] == cat_key]
            vals = [float(sub[sub["model"] == m].iloc[0][col]) for m in model_names]
            bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.9, color=cat_color, edgecolor="#222222", lw=0.4, label=cat_lbl)
            for bar, v in zip(bars, vals):
                offset = 0.0025 if v >= 0 else -0.0025
                va = "bottom" if v >= 0 else "top"
                ax.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.3f}",
                        ha="center", va=va, fontsize=6.4, rotation=90)
        ax.set_xticks(x, labels_x, rotation=15, ha="right", fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(-0.155, 0.155)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Change (Try-4 − Test-1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Test Score Change: Try-4 Minus Test-1 (Positive = Better)", fontsize=12.5, fontweight="bold", y=1.10)
    fig.tight_layout()
    save_plot(fig, "02_try4_vs_test1_deltas.png")


def plot_comparison_table(comp_df):
    cat_labels = {k: lbl for k, lbl, _ in CATEGORIES}
    rows = []
    for _, r in comp_df.iterrows():
        rows.append([
            short_model(r["model"]),
            cat_labels[r["category"]],
            f"#{int(r['try4_iteration'])} ({int(r['try4_features'])}f)",
            f"{r['test1_precision']:.4f} → {r['try4_precision']:.4f} ({r['delta_precision']:+.4f})",
            f"{r['test1_recall']:.4f} → {r['try4_recall']:.4f} ({r['delta_recall']:+.4f})",
            f"{r['test1_f1']:.4f} → {r['try4_f1']:.4f} ({r['delta_f1']:+.4f})",
            f"{r['test1_pr_auc']:.4f} → {r['try4_pr_auc']:.4f}",
            f"{int(r['test1_fp'])}→{int(r['try4_fp'])} ({int(r['delta_fp']):+d})",
            f"{int(r['test1_fn'])}→{int(r['try4_fn'])} ({int(r['delta_fn']):+d})",
        ])

    headers = [
        "Model", "Category", "Try-4",
        "Precision (T1 → T4, Δ)", "Recall (T1 → T4, Δ)", "F1 (T1 → T4, Δ)",
        "PR-AUC (T1 → T4)", "FP (T1→T4)", "FN (T1→T4)",
    ]
    col_widths = [0.068, 0.115, 0.068, 0.178, 0.178, 0.168, 0.105, 0.062, 0.058]

    fig, ax = plt.subplots(figsize=(18.0, 6.8))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, colWidths=col_widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.6)
    table.scale(1.0, 1.8)

    delta_cols = {3: "delta_precision", 4: "delta_recall", 5: "delta_f1", 7: "delta_fp", 8: "delta_fn"}
    for (ri, ci), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.6)
        if ri == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            block = (ri - 1) // 3
            cell.set_facecolor("#f7f9fb" if block % 2 == 0 else "#ffffff")
            if ci in delta_cols:
                d = comp_df.iloc[ri - 1][delta_cols[ci]]
                good = (d < 0) if ci in (7, 8) else (d > 0)
                bad = (d > 0) if ci in (7, 8) else (d < 0)
                if good:
                    cell.set_text_props(color="#1b7837", fontweight="bold")
                elif bad:
                    cell.set_text_props(color="#b2182b")

    ax.set_title("Official Test Comparison Table: Test-1 (T1, 12 Features) vs Try-4 (T4)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    save_plot(fig, "03_try4_vs_test1_table.png")


def main():
    comp_df = build_comparison_df()
    csv_out = OUT_DIR / "compare_try4_vs_test1.csv"
    comp_df.to_csv(csv_out, index=False)
    print(f"saved: {csv_out}")

    show_cols = [
        "model", "category", "try4_iteration", "try4_features",
        "test1_precision", "try4_precision", "delta_precision",
        "test1_recall", "try4_recall", "delta_recall",
        "test1_f1", "try4_f1", "delta_f1",
        "test1_fp", "try4_fp", "test1_fn", "try4_fn",
    ]
    print("\nOfficial test comparison — Try-4 (Best Precision, Best Recall, Overall) vs Test-1 (12 features):")
    print(comp_df[show_cols].round(4).to_string(index=False))

    plot_metrics_grid(comp_df)
    plot_deltas(comp_df)
    plot_comparison_table(comp_df)


if __name__ == "__main__":
    main()
