from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "correlation_results"
DATA_DIR = SCRIPT_DIR.parent.parent.parent / "test-3-update-data-all-features" / "output_features"
TRAIN_CSV = DATA_DIR / "undersampling" / "ratio_1_to_1" / "iccad1_train_12features_under_1to1.csv"
TEST_CSV = DATA_DIR / "iccad1_test_12features.csv"
DROP_COLS = ["file", "split", "label", "is_synthetic"]

BIN_EDGES = np.round(np.arange(0.0, 1.01, 0.1), 1)
BIN_LABELS = [f"{BIN_EDGES[i]:.1f}-{BIN_EDGES[i + 1]:.1f}" for i in range(len(BIN_EDGES) - 1)]


def save_heatmap(corr: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation")
    ticks = np.arange(len(corr.columns))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr.index, fontsize=9)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            val = corr.iat[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pairwise_bins(corr: pd.DataFrame, split_name: str) -> pd.DataFrame:
    cols = corr.columns
    rows = [
        (split_name, cols[i], cols[j], float(corr.iat[i, j]))
        for i in range(len(cols))
        for j in range(i + 1, len(cols))
    ]
    df_pairs = pd.DataFrame(rows, columns=["split", "feature_1", "feature_2", "corr"])
    df_pairs["abs_corr"] = df_pairs["corr"].abs().clip(0.0, 1.0)
    df_pairs["bin"] = pd.cut(df_pairs["abs_corr"], bins=BIN_EDGES, labels=BIN_LABELS, include_lowest=True, right=True)
    return df_pairs.sort_values("abs_corr", ascending=True).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    features = [c for c in train.columns if c not in DROP_COLS]
    combined = pd.concat([train[[*features, "label"]], test[[*features, "label"]]], ignore_index=True)

    all_pairs = []
    bin_counts = pd.DataFrame({"bin": BIN_LABELS})
    for name, df in [("train", train), ("test", test), ("combined", combined)]:
        corr = df[features].corr(method="pearson")
        save_heatmap(corr, f"Feature Correlation Heatmap — Random Undersampling 1:1 ({name}, n={len(df)})", OUT_DIR / f"{name}_correlation_heatmap.png")
        pairs = pairwise_bins(corr, name)
        all_pairs.append(pairs)
        counts = pairs["bin"].value_counts().reindex(BIN_LABELS, fill_value=0)
        bin_counts[f"{name}_count"] = counts.values

    pairs_df = pd.concat(all_pairs, ignore_index=True)[["split", "bin", "feature_1", "feature_2", "corr", "abs_corr"]]
    pairs_df.to_csv(OUT_DIR / "correlation_pairs_bins.csv", index=False)
    bin_counts.to_csv(OUT_DIR / "correlation_bin_counts.csv", index=False)
    print("Saved heatmaps and bin CSVs to:", OUT_DIR)
    print(bin_counts.to_string(index=False))


if __name__ == "__main__":
    main()
