import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MY_MODEL_DIR = BASE_DIR.parent
TEST1_DIR = MY_MODEL_DIR / "test-1-direct-data-with-all-features"
TEST2_DIR = MY_MODEL_DIR / "test-2-direct-data-feature-reduction"
TEST3_DIR = MY_MODEL_DIR / "test-3-update-data-all-features"
OUT_DIR = BASE_DIR / "comparison_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILTER_TRIES = [
    ("try-1-correlation", "Corr (11f)"),
    ("try-2-mutual-information", "MI (11f)"),
    ("try-3-cohens-d", "Cohen's d (11f)"),
    ("try-4-top-5-features-and-loop-for-rest", "Top5+Loop (OOF)"),
]
DATASET_TRIES = [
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


def load_sel(root: Path, subdir: str) -> dict:
    return json.loads((root / subdir / "metrics.json").read_text(encoding="utf-8"))


def plot_heatmap(matrix_df: pd.DataFrame, title: str, fmt: str, out_name: str, cmap: str = "YlGn", vmin=None, vmax=None) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    data = matrix_df.to_numpy(dtype=float)
    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    ax.set_xticks(np.arange(len(matrix_df.columns)), matrix_df.columns, fontsize=9.5)
    ax.set_yticks(np.arange(len(matrix_df.index)), matrix_df.index, fontsize=9.5)
    mid = (np.nanmax(data) + np.nanmin(data)) / 2.0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            color = "white" if val > mid + 0.15 * (np.nanmax(data) - np.nanmin(data)) else "black"
            ax.text(j, i, fmt.format(val), ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t1 = {m: load_sel(TEST1_DIR, s)["test_selected"] for m, s in MODELS}
    all_rows = []
    cell_rows = []

    for ft_dir, ft_lbl in FILTER_TRIES:
        for ds_dir, ds_lbl in DATASET_TRIES:
            cell_dir = BASE_DIR / ft_dir / ds_dir
            t2_dir = TEST2_DIR / ft_dir
            t3_dir = TEST3_DIR / ds_dir
            sub_rows = []
            for mname, subdir in MODELS:
                m4 = load_sel(cell_dir, subdir)
                r4 = m4["test_selected"]
                r1 = t1[mname]
                r2 = load_sel(t2_dir, subdir)["test_selected"]
                r3 = load_sel(t3_dir, subdir)["test_selected"]
                row = {
                    "feature_try": ft_dir,
                    "feature_label": ft_lbl,
                    "dataset_try": ds_dir,
                    "dataset_label": ds_lbl,
                    "model": mname,
                    "n_features": int(len(m4["features"])),
                    "oof_thr": float(r4["threshold"]),
                    "test_precision": float(r4["precision"]),
                    "test_recall": float(r4["recall"]),
                    "test_f1": float(r4["f1"]),
                    "test_pr_auc": float(r4["pr_auc"]),
                    "test_roc_auc": float(r4["roc_auc"]),
                    "test_tp": int(r4["tp"]),
                    "test_fp": int(r4["fp"]),
                    "test_fn": int(r4["fn"]),
                    "delta_f1_vs_t1": float(r4["f1"] - r1["f1"]),
                    "delta_f1_vs_t2": float(r4["f1"] - r2["f1"]),
                    "delta_f1_vs_t3": float(r4["f1"] - r3["f1"]),
                    "delta_pr_auc_vs_t1": float(r4["pr_auc"] - r1["pr_auc"]),
                    "delta_pr_auc_vs_t3": float(r4["pr_auc"] - r3["pr_auc"]),
                }
                all_rows.append(row)
                sub_rows.append(row)

            sdf = pd.DataFrame(sub_rows)
            best_f1 = sdf.sort_values(["test_f1", "test_precision", "test_recall"], ascending=False).iloc[0]
            best_r = sdf.sort_values(["test_recall", "test_precision", "test_f1"], ascending=False).iloc[0]
            best_p = sdf.sort_values(["test_precision", "test_recall", "test_f1"], ascending=False).iloc[0]
            cell_rows.append({
                "feature_try": ft_dir,
                "feature_label": ft_lbl,
                "dataset_try": ds_dir,
                "dataset_label": ds_lbl,
                "mean_f1": float(sdf["test_f1"].mean()),
                "mean_pr_auc": float(sdf["test_pr_auc"].mean()),
                "mean_roc_auc": float(sdf["test_roc_auc"].mean()),
                "mean_delta_f1_vs_t1": float(sdf["delta_f1_vs_t1"].mean()),
                "mean_delta_f1_vs_t3": float(sdf["delta_f1_vs_t3"].mean()),
                "best_f1_model": str(best_f1["model"]),
                "best_f1": float(best_f1["test_f1"]),
                "best_f1_recall": float(best_f1["test_recall"]),
                "best_f1_precision": float(best_f1["test_precision"]),
                "best_f1_thr": float(best_f1["oof_thr"]),
                "best_f1_nfeat": int(best_f1["n_features"]),
                "best_recall_model": str(best_r["model"]),
                "best_recall": float(best_r["test_recall"]),
                "best_recall_precision": float(best_r["test_precision"]),
                "best_precision_model": str(best_p["model"]),
                "best_precision": float(best_p["test_precision"]),
                "best_precision_recall": float(best_p["test_recall"]),
            })

    all_df = pd.DataFrame(all_rows)
    cell_df = pd.DataFrame(cell_rows)
    all_df.to_csv(OUT_DIR / "all_16_combos_all_models_oof.csv", index=False)
    cell_df.to_csv(OUT_DIR / "all_16_combos_cell_summary_oof.csv", index=False)

    row_order = [lbl for _, lbl in FILTER_TRIES]
    col_order = [lbl for _, lbl in DATASET_TRIES]

    # Include baselines in separate summary row inside CSV
    mat_best_f1 = cell_df.pivot(index="feature_label", columns="dataset_label", values="best_f1").reindex(index=row_order, columns=col_order)
    mat_mean_f1 = cell_df.pivot(index="feature_label", columns="dataset_label", values="mean_f1").reindex(index=row_order, columns=col_order)
    mat_mean_prauc = cell_df.pivot(index="feature_label", columns="dataset_label", values="mean_pr_auc").reindex(index=row_order, columns=col_order)
    mat_best_prec = cell_df.pivot(index="feature_label", columns="dataset_label", values="best_precision").reindex(index=row_order, columns=col_order)
    mat_best_rec = cell_df.pivot(index="feature_label", columns="dataset_label", values="best_recall").reindex(index=row_order, columns=col_order)

    plot_heatmap(mat_best_f1, "Test-4 4×4 Matrix: Best Model Test F1 (Leak-Free OOF Selection)", "{:.4f}", "01_matrix_best_f1_oof.png")
    plot_heatmap(mat_mean_f1, "Test-4 4×4 Matrix: Mean Test F1 Across 5 Models (Leak-Free OOF)", "{:.4f}", "02_matrix_mean_f1_oof.png")
    plot_heatmap(mat_mean_prauc, "Test-4 4×4 Matrix: Mean Test PR-AUC Across 5 Models (Leak-Free OOF)", "{:.4f}", "03_matrix_mean_pr_auc_oof.png")
    plot_heatmap(mat_best_prec, "Test-4 4×4 Matrix: Best Model Test Precision (Leak-Free OOF)", "{:.4f}", "04_matrix_best_precision_oof.png", cmap="PuBu")
    plot_heatmap(mat_best_rec, "Test-4 4×4 Matrix: Best Model Test Recall (Leak-Free OOF)", "{:.4f}", "05_matrix_best_recall_oof.png", cmap="Oranges")

    # Also build Test-4 try-4 optimistic test-ranked summary table alongside
    t4_dir = BASE_DIR / "try-4-top-5-features-and-loop-for-rest"
    opt_rows = []
    for ds_dir, ds_lbl in DATASET_TRIES:
        bg = pd.read_csv(t4_dir / ds_dir / "best_groups" / "best_groups_summary.csv")
        bg.insert(0, "dataset_try", ds_dir)
        bg.insert(1, "dataset_label", ds_lbl)
        opt_rows.append(bg)
    opt_df = pd.concat(opt_rows, ignore_index=True)
    opt_df.to_csv(OUT_DIR / "try4_optimistic_best_groups_all_datasets.csv", index=False)

    # Bar chart comparing top leak-free OOF winner per dataset across all 4 feature methods vs Test-3 (12f)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), sharey=True)
    x = np.arange(len(DATASET_TRIES))
    w = 0.16
    colors = ["#7f7f7f", "#4e79a7", "#f28e2b", "#e15759", "#59a14f"]
    t3_best_f1 = [max(load_sel(TEST3_DIR / d, s)["test_selected"]["f1"] for _, s in MODELS) for d, _ in DATASET_TRIES]
    t3_mean_f1 = [float(np.mean([load_sel(TEST3_DIR / d, s)["test_selected"]["f1"] for _, s in MODELS])) for d, _ in DATASET_TRIES]

    for ax, (metric_col, ref_vals, title) in zip(
        axes,
        [("best_f1", t3_best_f1, "Best Model F1 (Leak-Free OOF)"), ("mean_f1", t3_mean_f1, "Mean F1 Across 5 Models (Leak-Free OOF)")],
    ):
        ax.bar(x - 2 * w, ref_vals, width=w * 0.92, color=colors[0], edgecolor="#222", lw=0.4, label="Test-3 (All 12f)")
        for idx, (ft_dir, ft_lbl) in enumerate(FILTER_TRIES):
            vals = [float(cell_df[(cell_df["feature_try"] == ft_dir) & (cell_df["dataset_try"] == d)].iloc[0][metric_col]) for d, _ in DATASET_TRIES]
            ax.bar(x + (idx - 1) * w, vals, width=w * 0.92, color=colors[idx + 1], edgecolor="#222", lw=0.4, label=ft_lbl)
        ax.set_xticks(x, col_order, fontsize=9.5)
        ax.set(ylim=(0.65, 0.92), title=title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Official Test F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Test-4 (4 Feature Methods × 4 Balanced Datasets) vs Test-3 (12 Features)", fontsize=12.5, fontweight="bold", y=1.10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "06_all_16_vs_test3_f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved 4x4 matrix CSVs and plots to:", OUT_DIR)
    print("\n=== Cell Summary (Leak-Free OOF) ===")
    cols = ["feature_label", "dataset_label", "mean_f1", "mean_pr_auc", "best_f1_model", "best_f1", "best_f1_recall", "best_f1_precision"]
    print(cell_df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
