from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "cohens_d_results"
DATA_DIR = SCRIPT_DIR.parent.parent / "output_features"
TRAIN_CSV = DATA_DIR / "iccad1_train_12features.csv"
TEST_CSV = DATA_DIR / "iccad1_test_12features.csv"
DROP_COLS = ["file", "split", "label"]


def cohens_d(df: pd.DataFrame, feature: str) -> float:
    hs = df.loc[df["label"] == 1, feature].to_numpy(dtype=float)
    nhs = df.loc[df["label"] == 0, feature].to_numpy(dtype=float)
    n1, n0 = len(hs), len(nhs)
    var_p = ((n1 - 1) * hs.var(ddof=1) + (n0 - 1) * nhs.var(ddof=1)) / (n1 + n0 - 2)
    sd_p = np.sqrt(var_p)
    return float((hs.mean() - nhs.mean()) / sd_p) if sd_p > 0 else 0.0


def save_bar_chart(df: pd.DataFrame, out_path: Path) -> None:
    plot_df = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot_df))
    h = 0.26

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    series = [
        ("train_abs_d", "train", "#4e79a7", h),
        ("test_abs_d", "test", "#f28e2b", 0.0),
        ("combined_abs_d", "combined", "#59a14f", -h),
    ]
    for col, label, color, offset in series:
        bars = ax.barh(y + offset, plot_df[col], height=h, color=color, label=label)
        for bar, val in zip(bars, plot_df[col]):
            ax.text(val + 0.04, bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
                    va="center", ha="left", fontsize=7.5)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["feature"], fontsize=9)
    ax.set_xlabel("|Cohen's d| (HS vs NHS)")
    ax.set_title("Feature |Cohen's d| Effect Size (sorted by train |d|)", fontsize=12)
    max_val = df[["train_abs_d", "test_abs_d", "combined_abs_d"]].to_numpy().max()
    ax.set_xlim(0, max_val * 1.15)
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
        vals = [cohens_d(df, f) for f in features]
        scores[f"{name}_d"] = vals
        scores[f"{name}_abs_d"] = np.abs(vals)

    scores = scores.sort_values("train_abs_d", ascending=False).reset_index(drop=True)
    csv_path = OUT_DIR / "cohens_d_scores.csv"
    chart_path = OUT_DIR / "cohens_d_bar.png"
    scores.to_csv(csv_path, index=False)
    save_bar_chart(scores, chart_path)

    print("Saved Cohen's d results to:", OUT_DIR)
    print("\nCohen's d (HS - NHS, sorted by train_abs_d):")
    cols = ["feature", "train_d", "train_abs_d", "test_d", "test_abs_d", "combined_d", "combined_abs_d"]
    print(scores[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
