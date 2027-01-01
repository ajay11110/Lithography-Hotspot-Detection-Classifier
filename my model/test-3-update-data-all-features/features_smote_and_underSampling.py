"""Create 4 balanced 12-feature TRAIN CSVs (SMOTE & RandomUnderSampler x 1:2 & 1:1).

Reuses the exact 12-feature schema (and extractor if --extract-raw is set)
from `my model/features_12.py`. The official TEST set is kept completely
untouched (no SMOTE, no undersampling; original 1:20.70 distribution).

Outputs under `output_features/`:
- smote/ratio_1_to_2/iccad1_train_12features_smote_1to2.csv
- smote/ratio_1_to_1/iccad1_train_12features_smote_1to1.csv
- undersampling/ratio_1_to_2/iccad1_train_12features_under_1to2.csv
- undersampling/ratio_1_to_1/iccad1_train_12features_under_1to1.csv
- iccad1_test_12features.csv  (untouched copy of official test set)
- balancing_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import imblearn
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MY_MODEL_DIR = BASE_DIR.parent
if str(MY_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MY_MODEL_DIR))

from features_12 import FEATURE_NAMES, FeatureConfig, extract_split  # noqa: E402

DEFAULT_RAW_FEATURES_DIR = MY_MODEL_DIR / "output_features"
DEFAULT_DATA_ROOT = MY_MODEL_DIR / "iccad-official" / "iccad1"
DEFAULT_OUT_DIR = BASE_DIR / "output_features"

# Methods x Ratios applied to TRAIN only (HS : NHS = 1 : nhs_per_hs)
METHODS = ("smote", "undersampling")
RATIOS = (
    ("ratio_1_to_2", "1to2", 2),
    ("ratio_1_to_1", "1to1", 1),
)


def load_or_extract_split(
    split: str,
    raw_features_dir: Path,
    data_root: Path,
    extract_raw: bool,
) -> pd.DataFrame:
    csv_path = raw_features_dir / f"iccad1_{split}_12features.csv"
    if not extract_raw and csv_path.exists():
        df = pd.read_csv(csv_path)
        missing = [c for c in ["file", *FEATURE_NAMES, "label"] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in {csv_path}: {missing}")
        if "split" not in df.columns:
            df["split"] = split
        return df[["file", "split", *FEATURE_NAMES, "label"]].copy()

    print(f"Extracting raw 12 features for '{split}' via features_12.extract_split ...")
    df, audit = extract_split(data_root, split, FeatureConfig(), label_col="label")
    print(f"  extracted {split}: {audit}")
    return df


def apply_smote(
    df: pd.DataFrame,
    nhs_per_hs: int,
    random_state: int,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, dict]:
    X_raw = df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_raw = df["label"].to_numpy(dtype=np.int64)
    n_orig = len(df)
    orig_hs = int((y_raw == 1).sum())
    orig_nhs = int((y_raw == 0).sum())
    target_hs = int(round(orig_nhs / nhs_per_hs))

    if target_hs < orig_hs:
        raise ValueError(f"train: target_hs ({target_hs}) < original HS ({orig_hs})")

    # Fit scaler on train only so SMOTE k-NN weights all 12 features equally
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    smote = SMOTE(
        sampling_strategy={1: target_hs},
        k_neighbors=min(k_neighbors, orig_hs - 1),
        random_state=random_state,
    )
    X_smote_scaled, y_smote = smote.fit_resample(X_scaled, y_raw)
    n_syn = len(y_smote) - n_orig

    # Keep original real rows exact; inverse-transform only synthetic rows
    X_syn = np.clip(scaler.inverse_transform(X_smote_scaled[n_orig:]), 0.0, None)
    X_out = np.vstack([X_raw, X_syn])

    files = list(df["file"].astype(str)) + [f"synthetic_train_hs_{i:04d}" for i in range(1, n_syn + 1)]
    is_syn = np.concatenate([np.zeros(n_orig, dtype=np.int64), np.ones(n_syn, dtype=np.int64)])

    out_df = pd.DataFrame(X_out, columns=FEATURE_NAMES)
    out_df.insert(0, "split", "train")
    out_df.insert(0, "file", files)
    out_df["label"] = y_smote.astype(np.int64)
    out_df["is_synthetic"] = is_syn

    return out_df, _build_meta("train", "smote", orig_hs, orig_nhs, out_df)


def apply_undersampling(
    df: pd.DataFrame,
    nhs_per_hs: int,
    random_state: int,
) -> tuple[pd.DataFrame, dict]:
    X_raw = df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_raw = df["label"].to_numpy(dtype=np.int64)
    orig_hs = int((y_raw == 1).sum())
    orig_nhs = int((y_raw == 0).sum())
    target_nhs = int(orig_hs * nhs_per_hs)

    if target_nhs > orig_nhs:
        raise ValueError(f"train: target_nhs ({target_nhs}) > original NHS ({orig_nhs})")

    rus = RandomUnderSampler(
        sampling_strategy={0: target_nhs, 1: orig_hs},
        random_state=random_state,
    )
    rus.fit_resample(X_raw, y_raw)
    keep_idx = np.sort(rus.sample_indices_)

    out_df = df.iloc[keep_idx][["file", "split", *FEATURE_NAMES, "label"]].copy().reset_index(drop=True)
    out_df["is_synthetic"] = 0

    return out_df, _build_meta("train", "undersampling", orig_hs, orig_nhs, out_df)


def _build_meta(split: str, method: str, orig_hs: int, orig_nhs: int, out_df: pd.DataFrame) -> dict:
    final_hs = int((out_df["label"] == 1).sum())
    final_nhs = int((out_df["label"] == 0).sum())
    return {
        "split": split,
        "method": method,
        "original_rows": int(orig_hs + orig_nhs),
        "original_hs": orig_hs,
        "original_nhs": orig_nhs,
        "original_ratio_hs_to_nhs": f"1:{orig_nhs / orig_hs:.2f}",
        "final_rows": int(len(out_df)),
        "final_hs": final_hs,
        "final_nhs": final_nhs,
        "real_hs_kept": int(((out_df["label"] == 1) & (out_df["is_synthetic"] == 0)).sum()),
        "synthetic_hs_added": int(((out_df["label"] == 1) & (out_df["is_synthetic"] == 1)).sum()),
        "real_nhs_kept": int(((out_df["label"] == 0) & (out_df["is_synthetic"] == 0)).sum()),
        "final_ratio_hs_to_nhs": f"1:{final_nhs / final_hs:.2f}",
        "nan_count": int(out_df[FEATURE_NAMES].isna().sum().sum()),
        "inf_count": int(np.isinf(out_df[FEATURE_NAMES].to_numpy()).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate balanced TRAIN CSVs (SMOTE & RandomUnderSampler, 1:2 and 1:1) while keeping TEST untouched.")
    parser.add_argument("--raw-features-dir", type=Path, default=DEFAULT_RAW_FEATURES_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--extract-raw", action="store_true", help="Re-extract raw features from PNGs via features_12.py")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--k-neighbors", type=int, default=5)
    args = parser.parse_args()

    train_df = load_or_extract_split("train", args.raw_features_dir, args.data_root, args.extract_raw)
    test_df = load_or_extract_split("test", args.raw_features_dir, args.data_root, args.extract_raw)

    tr_hs, tr_nhs = int((train_df["label"] == 1).sum()), int((train_df["label"] == 0).sum())
    te_hs, te_nhs = int((test_df["label"] == 1).sum()), int((test_df["label"] == 0).sum())
    print(f"Loaded raw train: rows={len(train_df):4d}  HS={tr_hs:3d}  NHS={tr_nhs:4d}  ratio=1:{tr_nhs / tr_hs:.2f}")
    print(f"Loaded raw test : rows={len(test_df):4d}  HS={te_hs:3d}  NHS={te_nhs:4d}  ratio=1:{te_nhs / te_hs:.2f} (untouched)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_out = args.out_dir / "iccad1_test_12features.csv"
    test_df.to_csv(test_out, index=False)

    summary_meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Balancing applied to TRAIN only. Official TEST set is kept untouched.",
        "methods": {
            "smote": "StandardScaler (fit on train) -> imblearn SMOTE -> inverse_transform (synthetic only, clamped >= 0)",
            "undersampling": "imblearn RandomUnderSampler (real rows preserved exact, sorted index order)",
        },
        "features": FEATURE_NAMES,
        "random_state": args.random_state,
        "k_neighbors": args.k_neighbors,
        "versions": {
            "imblearn": imblearn.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "test_untouched": {
            "rows": int(len(test_df)),
            "hs": te_hs,
            "nhs": te_nhs,
            "ratio_hs_to_nhs": f"1:{te_nhs / te_hs:.2f}",
            "output_csv": str(test_out),
        },
        "train_outputs": {},
    }

    for method in METHODS:
        short_m = "smote" if method == "smote" else "under"
        summary_meta["train_outputs"][method] = {}
        print(f"\n=== {method.upper()} (TRAIN ONLY) ===")
        for ratio_dir, tag, nhs_per_hs in RATIOS:
            sub_dir = args.out_dir / method / ratio_dir
            sub_dir.mkdir(parents=True, exist_ok=True)
            if method == "smote":
                bal_df, meta = apply_smote(train_df, nhs_per_hs, args.random_state, args.k_neighbors)
            else:
                bal_df, meta = apply_undersampling(train_df, nhs_per_hs, args.random_state)
            out_csv = sub_dir / f"iccad1_train_12features_{short_m}_{tag}.csv"
            bal_df.to_csv(out_csv, index=False)
            meta["output_csv"] = str(out_csv)
            summary_meta["train_outputs"][method][ratio_dir] = meta
            print(
                f"  {ratio_dir} train: {meta['final_rows']:3d} rows "
                f"(HS={meta['final_hs']:3d} [{meta['real_hs_kept']} real + {meta['synthetic_hs_added']} syn], "
                f"NHS={meta['final_nhs']:3d}, {meta['final_ratio_hs_to_nhs']}) -> {out_csv.relative_to(args.out_dir)}"
            )

    print(f"\nUntouched test saved: {test_out.relative_to(args.out_dir)} ({len(test_df)} rows, 1:{te_nhs / te_hs:.2f})")
    meta_path = args.out_dir / "balancing_meta.json"
    meta_path.write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")
    print(f"saved: {meta_path}")


if __name__ == "__main__":
    main()
