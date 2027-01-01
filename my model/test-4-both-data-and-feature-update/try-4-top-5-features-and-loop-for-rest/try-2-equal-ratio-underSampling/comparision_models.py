import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TEST1_DIR = BASE_DIR.parent.parent.parent / "test-1-direct-data-with-all-features"
TEST3_DIR = BASE_DIR.parent.parent.parent / "test-3-update-data-all-features" / "try-2-equal-ratio-underSampling"
OUT_DIR = BASE_DIR / "comparison_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRY_TITLE = "Random Undersampling 1:1"

MODELS = [
    ("Random Forest", "random_forest"),
    ("Logistic Regression", "logistic_regression"),
    ("SVM", "svm"),
    ("XGBoost", "xgboost"),
    ("LightGBM", "lightgbm"),
]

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


def build_comparison_df(ref_dir, ref_tag):
    rows = []
    for model_name, subdir in MODELS:
        ref_metrics = json.loads((ref_dir / subdir / "metrics.json").read_text(encoding="utf-8"))
        ref = ref_metrics["test_selected"]
        t4_df = pd.read_csv(BASE_DIR / subdir / "feature_combination_results.csv")
        t4_df["added_features"] = t4_df["added_features"].fillna("").astype(str)

        for cat_key, _, _ in CATEGORIES:
            r = pick_best(t4_df, cat_key)
            rows.append({
                "model": model_name,
                "category": cat_key,
                "t4_iteration": int(r["iteration"]),
                "t4_features": int(r["total_features"]),
                "t4_added_features": r["added_features"],
                f"{ref_tag}_thr": float(ref["threshold"]),
                "t4_thr": float(r["oof_threshold"]),
                f"{ref_tag}_precision": float(ref["precision"]),
                "t4_precision": float(r["test_precision"]),
                "delta_precision": float(r["test_precision"] - ref["precision"]),
                f"{ref_tag}_recall": float(ref["recall"]),
                "t4_recall": float(r["test_recall"]),
                "delta_recall": float(r["test_recall"] - ref["recall"]),
                f"{ref_tag}_f1": float(ref["f1"]),
                "t4_f1": float(r["test_f1"]),
                "delta_f1": float(r["test_f1"] - ref["f1"]),
                f"{ref_tag}_pr_auc": float(ref["pr_auc"]),
                "t4_pr_auc": float(r["test_pr_auc"]),
                "delta_pr_auc": float(r["test_pr_auc"] - ref["pr_auc"]),
                f"{ref_tag}_roc_auc": float(ref["roc_auc"]),
                "t4_roc_auc": float(r["test_roc_auc"]),
                "delta_roc_auc": float(r["test_roc_auc"] - ref["roc_auc"]),
                f"{ref_tag}_tp": int(ref["tp"]),
                "t4_tp": int(r["test_tp"]),
                f"{ref_tag}_fp": int(ref["fp"]),
                "t4_fp": int(r["test_fp"]),
                "delta_fp": int(r["test_fp"] - ref["fp"]),
                f"{ref_tag}_fn": int(ref["fn"]),
                "t4_fn": int(r["test_fn"]),
                "delta_fn": int(r["test_fn"] - ref["fn"]),
            })
    return pd.DataFrame(rows)


def plot_metrics_grid(comp_df, ref_tag, ref_label, filename):
    model_names = [m[0] for m in MODELS]
    labels_x = [short_model(n) for n in model_names]
    x = np.arange(len(model_names))
    w = 0.36
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.4), sharex=True, sharey=True)
    for ri, (cat_key, cat_lbl, cat_color) in enumerate(CATEGORIES):
        sub = comp_df[comp_df["category"] == cat_key]
        for ci, (mkey, mtitle) in enumerate([("precision", "Test Precision"), ("recall", "Test Recall"), ("f1", "Test F1")]):
            ax = axes[ri, ci]
            vr = [float(sub[sub["model"] == m].iloc[0][f"{ref_tag}_{mkey}"]) for m in model_names]
            v4 = [float(sub[sub["model"] == m].iloc[0][f"t4_{mkey}"]) for m in model_names]
            nf = [int(sub[sub["model"] == m].iloc[0]["t4_features"]) for m in model_names]
            b1 = ax.bar(x - w / 2, vr, width=w, color="#9e9e9e", edgecolor="#333333", lw=0.45)
            b4 = ax.bar(x + w / 2, v4, width=w, color=cat_color, edgecolor="#222222", lw=0.45)
            for bar, val in zip(b1, vr):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90, color="#333333")
            for bar, val, nfeat in zip(b4, v4, nf):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f} ({nfeat}f)", ha="center", va="bottom", fontsize=6.6, rotation=90, fontweight="bold")
            if ri == 0:
                ax.set_title(mtitle, fontsize=11, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{cat_lbl}\nScore", fontsize=9.5, fontweight="bold")
            if ri == 2:
                ax.set_xticks(x, labels_x, rotation=15, ha="right", fontsize=9)
            ax.set_ylim(0.45, 1.15)
            ax.grid(axis="y", alpha=0.25)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#9e9e9e", edgecolor="#333333", lw=0.5, label=ref_label),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORIES[0][2], edgecolor="#222222", lw=0.5, label="Test-4: Best Precision"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORIES[1][2], edgecolor="#222222", lw=0.5, label="Test-4: Best Recall"),
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORIES[2][2], edgecolor="#222222", lw=0.5, label="Test-4: Overall (Best F1)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(f"Official Test Comparison: Test-4 ({TRY_TITLE}) vs {ref_label}", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_plot(fig, filename)


def plot_deltas(comp_df, ref_label, filename):
    model_names = [m[0] for m in MODELS]
    labels_x = [short_model(n) for n in model_names]
    x = np.arange(len(model_names))
    w = 0.25
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
    for ax, (col, title) in zip(axes, [("delta_precision", "Δ Precision"), ("delta_recall", "Δ Recall"), ("delta_f1", "Δ F1")]):
        ax.axhline(0, color="#222222", lw=0.9)
        for i, (cat_key, cat_lbl, cat_color) in enumerate(CATEGORIES):
            sub = comp_df[comp_df["category"] == cat_key]
            vals = [float(sub[sub["model"] == m].iloc[0][col]) for m in model_names]
            bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.9, color=cat_color, edgecolor="#222222", lw=0.4, label=cat_lbl)
            for bar, v in zip(bars, vals):
                offset = 0.003 if v >= 0 else -0.003
                va = "bottom" if v >= 0 else "top"
                ax.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.3f}", ha="center", va=va, fontsize=6.4, rotation=90)
        ax.set_xticks(x, labels_x, rotation=15, ha="right", fontsize=9)
        ax.set_title(f"{title} (Test-4 − {ref_label})", fontsize=10, fontweight="bold")
        ax.set_ylim(-0.18, 0.18)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(f"Change (Test-4 − {ref_label})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Test Score Change: Test-4 ({TRY_TITLE}) Minus {ref_label}", fontsize=12.5, fontweight="bold", y=1.10)
    fig.tight_layout()
    save_plot(fig, filename)


def plot_table(comp_df, ref_tag, ref_short, filename):
    cat_labels = {k: lbl for k, lbl, _ in CATEGORIES}
    rows = []
    for _, r in comp_df.iterrows():
        rows.append([
            short_model(r["model"]),
            cat_labels[r["category"]],
            f"#{int(r['t4_iteration'])} ({int(r['t4_features'])}f)",
            f"{r[f'{ref_tag}_precision']:.4f} → {r['t4_precision']:.4f} ({r['delta_precision']:+.4f})",
            f"{r[f'{ref_tag}_recall']:.4f} → {r['t4_recall']:.4f} ({r['delta_recall']:+.4f})",
            f"{r[f'{ref_tag}_f1']:.4f} → {r['t4_f1']:.4f} ({r['delta_f1']:+.4f})",
            f"{r[f'{ref_tag}_pr_auc']:.4f} → {r['t4_pr_auc']:.4f}",
            f"{int(r[f'{ref_tag}_fp'])}→{int(r['t4_fp'])} ({int(r['delta_fp']):+d})",
            f"{int(r[f'{ref_tag}_fn'])}→{int(r['t4_fn'])} ({int(r['delta_fn']):+d})",
        ])
    headers = [
        "Model", "Category", "Test-4",
        f"Precision ({ref_short} → T4, Δ)", f"Recall ({ref_short} → T4, Δ)", f"F1 ({ref_short} → T4, Δ)",
        f"PR-AUC ({ref_short} → T4)", f"FP ({ref_short}→T4)", f"FN ({ref_short}→T4)",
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
    ax.set_title(f"Official Test Comparison: {ref_short} vs Test-4 {TRY_TITLE} (T4)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    save_plot(fig, filename)


def build_oof_vs_refs():
    rows = []
    for model_name, subdir in MODELS:
        t1 = json.loads((TEST1_DIR / subdir / "metrics.json").read_text(encoding="utf-8"))["test_selected"]
        t3 = json.loads((TEST3_DIR / subdir / "metrics.json").read_text(encoding="utf-8"))["test_selected"]
        m4 = json.loads((BASE_DIR / subdir / "metrics.json").read_text(encoding="utf-8"))
        t4 = m4["test_selected"]
        rows.append({
            "model": model_name,
            "t4_iteration": int(m4["selected_iteration"]),
            "t4_features": int(len(m4["features"])),
            "t4_added_features": ";".join(m4["selected_added_features"]),
            "t1_thr": t1["threshold"], "t3_thr": t3["threshold"], "t4_thr": t4["threshold"],
            "t1_precision": t1["precision"], "t3_precision": t3["precision"], "t4_precision": t4["precision"],
            "t1_recall": t1["recall"], "t3_recall": t3["recall"], "t4_recall": t4["recall"],
            "t1_f1": t1["f1"], "t3_f1": t3["f1"], "t4_f1": t4["f1"],
            "t1_pr_auc": t1["pr_auc"], "t3_pr_auc": t3["pr_auc"], "t4_pr_auc": t4["pr_auc"],
            "t1_roc_auc": t1["roc_auc"], "t3_roc_auc": t3["roc_auc"], "t4_roc_auc": t4["roc_auc"],
            "t1_fp": t1["fp"], "t3_fp": t3["fp"], "t4_fp": t4["fp"],
            "t1_fn": t1["fn"], "t3_fn": t3["fn"], "t4_fn": t4["fn"],
            "delta_f1_vs_t1": t4["f1"] - t1["f1"],
            "delta_f1_vs_t3": t4["f1"] - t3["f1"],
            "delta_pr_auc_vs_t1": t4["pr_auc"] - t1["pr_auc"],
            "delta_pr_auc_vs_t3": t4["pr_auc"] - t3["pr_auc"],
        })
    return pd.DataFrame(rows)


def main():
    oof_df = build_oof_vs_refs()
    oof_df.to_csv(OUT_DIR / "compare_oof_selected_vs_t1_t3.csv", index=False)
    print(f"saved: {OUT_DIR / 'compare_oof_selected_vs_t1_t3.csv'}")

    c1 = build_comparison_df(TEST1_DIR, "test1")
    c1.to_csv(OUT_DIR / "compare_test4_vs_test1.csv", index=False)
    plot_metrics_grid(c1, "test1", "Test-1 (Direct 12f)", "01_vs_test1_metrics.png")
    plot_deltas(c1, "Test-1", "02_vs_test1_deltas.png")
    plot_table(c1, "test1", "T1", "03_vs_test1_table.png")

    c3 = build_comparison_df(TEST3_DIR, "test3")
    c3.to_csv(OUT_DIR / "compare_test4_vs_test3.csv", index=False)
    plot_metrics_grid(c3, "test3", f"Test-3 ({TRY_TITLE} 12f)", "04_vs_test3_metrics.png")
    plot_deltas(c3, "Test-3", "05_vs_test3_deltas.png")
    plot_table(c3, "test3", "T3", "06_vs_test3_table.png")


if __name__ == "__main__":
    main()
