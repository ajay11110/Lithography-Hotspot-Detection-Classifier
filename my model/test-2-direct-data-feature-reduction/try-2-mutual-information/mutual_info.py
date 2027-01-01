from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "mutual_info_results"
DATA_DIR = SCRIPT_DIR.parent.parent / "output_features"
TRAIN_CSV = DATA_DIR / "iccad1_train_12features.csv"
TEST_CSV = DATA_DIR / "iccad1_test_12features.csv"
DROP_COLS = ["file", "split", "label"]
RANDOM_STATE = 42


def save_bar_chart(df: pd.DataFrame, out_path: Path) -> None:
    plot_df = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_df))
    h = 0.26

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    series = [
        ("train_mi", f"train", "#4e79a7", h),
        ("test_mi", f"test", "#f28e2b", 0.0),
        ("combined_mi", f"combined", "#59a14f", -h),
    ]
    for col, label, color, offset in series:
        bars = ax.barh(y + offset, plot_df[col], height=h, color=color, label=label)
        for bar, val in zip(bars, plot_df[col]):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                    va="center", ha="left", fontsize=7.5)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature"], fontsize=9)
    ax.set_xlabel("Mutual Information with label (nats)")
    ax.set_title("Feature Mutual Information Scores (sorted by train MI)", fontsize=12)
    ax.set_xlim(0, df["train_mi"].max() * 1.16)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    combined = pd.concat([train, test], ignore_index=True)
    features = [c for c in train.columns if c not in DROP_COLS]

    scores = pd.DataFrame({"feature": features})
    for name, df in [("train", train), ("test", test), ("combined", combined)]:
        scores[f"{name}_mi"] = mutual_info_classif(
            df[features], df["label"], random_state=RANDOM_STATE
        )

    scores = scores.sort_values("train_mi", ascending=False).reset_index(drop=True)
    csv_path = OUT_DIR / "mutual_info_scores.csv"
    chart_path = OUT_DIR / "mutual_info_bar.png"
    scores.to_csv(csv_path, index=False)
    save_bar_chart(scores, chart_path)

    print("Saved mutual information results to:", OUT_DIR)
    print("\nMutual information with label (sorted by train_mi):")
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
