"""Local CLI pipeline for ICCAD1 lithography-aware 12-feature extraction.

Same code and workflow as features_extract.ipynb, adapted for local device
execution (uses ProcessPoolExecutor safely under __main__).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from scipy.fft import dctn
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# Names of all 12 extracted features (matched by comments below)
FEATURE_NAMES = [
    "center_corner_count",         # Feature 1
    "center_corner_ratio",         # Feature 2
    "min_concave_convex_dist",     # Feature 3
    "center_gap_width_p10",        # Feature 4
    "corner_to_wire_min_gap",      # Feature 5
    "center_line_width_p10",       # Feature 6
    "center_line_width_iqr",       # Feature 7
    "tip_to_side_min_clearance",   # Feature 8
    "center_iso_dense_gradient",   # Feature 9
    "center_orientation_entropy",  # Feature 10
    "dct_off_axis_energy_ratio",   # Feature 11
    "aerial_min_nils_proxy",       # Feature 12
]

_KERNEL_3X3_SQUARE = np.ones((3, 3), dtype=np.uint8)
_KERNEL_3X3_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters governing the 12-feature extractor."""

    w_min_px: float = 51.0
    center_frac: float = 0.30
    tip_width_mult: float = 4.0
    min_tip_w_px: int = 2
    psf_sigma_mult: float = 0.50
    sigma_rho_frac: float = 0.12
    rho_downsample: int = 4
    out_pts_mode: str = "center"  # "all" or "center"
    nils_edge_mode: str = "outside"  # "outside" or "both"
    nils_normalize: bool = True  # True -> dimensionless NILS (w_min * |grad|/I)
    nils_percentile: float = 5.0


def _read_binary_mask(img_path: str | Path) -> tuple[np.ndarray, bool]:
    raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Failed to read image: {img_path}")
    uniq = np.unique(raw)
    strictly_binary = bool(np.all((uniq == 0) | (uniq == 255)))
    mask = (raw > 127).astype(np.uint8)
    return mask, strictly_binary


def _center_bounds(h: int, w: int, center_frac: float) -> tuple[int, int, int, int]:
    if not (0.0 < center_frac <= 1.0):
        raise ValueError(f"center_frac must be in (0, 1], got {center_frac}")
    pad_y = int(round(h * (1.0 - center_frac) / 2.0))
    pad_x = int(round(w * (1.0 - center_frac) / 2.0))
    y0, y1 = pad_y, h - pad_y
    x0, x1 = pad_x, w - pad_x
    if y1 <= y0 or x1 <= x0:
        raise ValueError(f"Invalid center window for shape {(h, w)} and center_frac={center_frac}")
    return y0, y1, x0, x1


# Helper for Feature 4 (center_gap_width_p10), Feature 6 (center_line_width_p10), Feature 7 (center_line_width_iqr)
def _ridge_widths(mask_u8: np.ndarray, center_mask: np.ndarray) -> np.ndarray:
    if not mask_u8.any():
        return np.empty(0, dtype=np.float32)
    dt = cv2.distanceTransform(mask_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dil = cv2.dilate(dt, _KERNEL_3X3_SQUARE)
    ridge = (dt >= dil - 1e-5) & (mask_u8 > 0) & center_mask
    return 2.0 * dt[ridge]


# Helper for Feature 8: tip_to_side_min_clearance
def _compute_tip_clearance(
    I: np.ndarray,
    convex_map: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    w_min_px: float,
    tip_width_mult: float,
    min_tip_w_px: int,
    diag: float,
) -> float:
    max_tip_w = max(min_tip_w_px, int(round(tip_width_mult * w_min_px)))
    min_clr = diag
    ys, xs = np.where(convex_map)
    if ys.size == 0:
        return min_clr

    # Horizontal line-end caps (facing UP or DOWN)
    by_row: dict[int, list[int]] = {}
    for y, x in zip(ys.tolist(), xs.tolist()):
        by_row.setdefault(y, []).append(x)

    for y, col_list in by_row.items():
        if not (y0 <= y < y1) or len(col_list) < 2:
            continue
        col_list.sort()
        for a, b in zip(col_list, col_list[1:]):
            width = b - a
            if not (min_tip_w_px <= width <= max_tip_w):
                continue
            mid_x = (a + b) // 2
            if not (x0 <= mid_x < x1):
                continue

            if (
                I[y + 1, a + 1 : b + 1].all()
                and not I[y, a : b + 2].any()
                and I[y + 1, a] == 0
                and I[y + 1, b + 1] == 0
            ):
                strip = I[: y + 1, a + 1 : b + 1][::-1, :]
                hits = np.flatnonzero(strip.any(axis=1))
                if hits.size > 0:
                    min_clr = min(min_clr, float(hits[0]))
            elif (
                I[y, a + 1 : b + 1].all()
                and not I[y + 1, a : b + 2].any()
                and I[y, a] == 0
                and I[y, b + 1] == 0
            ):
                strip = I[y + 1 :, a + 1 : b + 1]
                hits = np.flatnonzero(strip.any(axis=1))
                if hits.size > 0:
                    min_clr = min(min_clr, float(hits[0]))

    # Vertical line-end caps (facing LEFT or RIGHT)
    by_col: dict[int, list[int]] = {}
    for y, x in zip(ys.tolist(), xs.tolist()):
        by_col.setdefault(x, []).append(y)

    for x, row_list in by_col.items():
        if not (x0 <= x < x1) or len(row_list) < 2:
            continue
        row_list.sort()
        for a, b in zip(row_list, row_list[1:]):
            width = b - a
            if not (min_tip_w_px <= width <= max_tip_w):
                continue
            mid_y = (a + b) // 2
            if not (y0 <= mid_y < y1):
                continue

            if (
                I[a + 1 : b + 1, x + 1].all()
                and not I[a : b + 2, x].any()
                and I[a, x + 1] == 0
                and I[b + 1, x + 1] == 0
            ):
                strip = I[a + 1 : b + 1, : x + 1][:, ::-1]
                hits = np.flatnonzero(strip.any(axis=0))
                if hits.size > 0:
                    min_clr = min(min_clr, float(hits[0]))
            elif (
                I[a + 1 : b + 1, x].all()
                and not I[a : b + 2, x + 1].any()
                and I[a, x] == 0
                and I[b + 1, x] == 0
            ):
                strip = I[a + 1 : b + 1, x + 1 :]
                hits = np.flatnonzero(strip.any(axis=0))
                if hits.size > 0:
                    min_clr = min(min_clr, float(hits[0]))

    return min_clr


# Helper for Feature 5: corner_to_wire_min_gap
def _corner_to_wire_min_gap(
    I: np.ndarray,
    c_coords: np.ndarray,
    diag: float,
) -> float:
    if len(c_coords) == 0:
        return diag
    num_labels, labels = cv2.connectedComponents(I, connectivity=4)
    if num_labels <= 2:
        return diag

    comp_to_metal_pts: dict[int, list[tuple[int, int]]] = {}
    for y, x in c_coords.tolist():
        patch = labels[y : y + 2, x : x + 2]
        pys, pxs = np.where(patch > 0)
        if pys.size == 0:
            continue
        cid = int(patch[pys[0], pxs[0]])
        bucket = comp_to_metal_pts.setdefault(cid, [])
        for dy, dx in zip(pys.tolist(), pxs.tolist()):
            if int(patch[dy, dx]) == cid:
                bucket.append((y + dy, x + dx))

    min_gap = diag
    for cid, pts in comp_to_metal_pts.items():
        not_other = ((labels == 0) | (labels == cid)).astype(np.uint8)
        if (not_other == 0).any():
            dist_other = cv2.distanceTransform(not_other, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            py = np.fromiter((p[0] for p in pts), dtype=np.intp, count=len(pts))
            px = np.fromiter((p[1] for p in pts), dtype=np.intp, count=len(pts))
            min_d = float(dist_other[py, px].min())
            if min_d < min_gap:
                min_gap = min_d

    return min_gap


def extract_features_from_mask(
    I: np.ndarray,
    config: FeatureConfig | None = None,
) -> dict[str, float]:
    cfg = config or FeatureConfig()
    if I.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {I.shape}")
    I_u8 = (I > 0).astype(np.uint8)
    H, W = I_u8.shape
    diag = float(np.hypot(H, W))

    y0, y1, x0, x1 = _center_bounds(H, W, cfg.center_frac)
    center_mask = np.zeros((H, W), dtype=bool)
    center_mask[y0:y1, x0:x1] = True

    # --- Group A: Exact 2x2 Manhattan Corners (Features 1, 2, 3) ---
    S = I_u8[:-1, :-1] + I_u8[:-1, 1:] + I_u8[1:, :-1] + I_u8[1:, 1:]
    convex_map = S == 1
    concave_map = S == 3
    all_corners = convex_map | concave_map

    c_mask_2x2 = center_mask[:-1, :-1]
    center_corners = all_corners & c_mask_2x2

    # Feature 1: center_corner_count
    center_corner_count = int(center_corners.sum())
    # Feature 2: center_corner_ratio
    total_corner_count = int(all_corners.sum())
    center_corner_ratio = (
        float(center_corner_count / total_corner_count) if total_corner_count > 0 else 0.0
    )

    # Feature 3: min_concave_convex_dist
    in_pts = np.argwhere(concave_map & c_mask_2x2)
    out_map = (convex_map & c_mask_2x2) if cfg.out_pts_mode == "center" else convex_map
    out_pts = np.argwhere(out_map)
    if len(in_pts) > 0 and len(out_pts) > 0:
        min_concave_convex_dist = float(cdist(in_pts, out_pts).min())
    else:
        min_concave_convex_dist = diag

    # --- Group B: Spur-Free EDT Ridges & Clearances (Features 4, 5, 6, 7, 8) ---
    # Feature 4: center_gap_width_p10
    inv_I_u8 = 1 - I_u8
    center_gaps = _ridge_widths(inv_I_u8, center_mask)
    center_gap_width_p10 = float(np.percentile(center_gaps, 10)) if center_gaps.size > 0 else diag

    # Feature 6: center_line_width_p10 & Feature 7: center_line_width_iqr
    center_widths = _ridge_widths(I_u8, center_mask)
    if center_widths.size > 0:
        center_line_width_p10 = float(np.percentile(center_widths, 10))
        q75, q25 = np.percentile(center_widths, [75, 25])
        center_line_width_iqr = float(q75 - q25)
    else:
        center_line_width_p10 = float(W)
        center_line_width_iqr = 0.0

    # Feature 5: corner_to_wire_min_gap
    c_coords = np.argwhere(center_corners)
    corner_to_wire_min_gap = _corner_to_wire_min_gap(I_u8, c_coords, diag)

    # Feature 8: tip_to_side_min_clearance
    tip_to_side_min_clearance = _compute_tip_clearance(
        I_u8,
        convex_map,
        y0,
        y1,
        x0,
        x1,
        cfg.w_min_px,
        cfg.tip_width_mult,
        cfg.min_tip_w_px,
        diag,
    )

    # --- Group C: Iso-Dense Gradient & Orientation Entropy (Features 9, 10) ---
    # Feature 9: center_iso_dense_gradient
    ds = max(1, int(cfg.rho_downsample))
    I_f = I_u8.astype(np.float32)
    if ds > 1:
        small_h = max(8, H // ds)
        small_w = max(8, W // ds)
        I_small = cv2.resize(I_f, (small_w, small_h), interpolation=cv2.INTER_AREA)
        scale_y = H / small_h
        scale_x = W / small_w
        sigma_rho = max(0.5, cfg.sigma_rho_frac * small_w)
        rho = cv2.GaussianBlur(
            I_small,
            ksize=(0, 0),
            sigmaX=sigma_rho,
            sigmaY=sigma_rho,
            borderType=cv2.BORDER_REFLECT_101,
        )
        ry, rx = np.gradient(rho)
        grad_rho = np.hypot(rx / scale_x, ry / scale_y)
        sy0, sy1, sx0, sx1 = _center_bounds(small_h, small_w, cfg.center_frac)
        center_iso_dense_gradient = float(grad_rho[sy0:sy1, sx0:sx1].mean())
    else:
        sigma_rho = max(0.5, cfg.sigma_rho_frac * W)
        rho = cv2.GaussianBlur(
            I_f,
            ksize=(0, 0),
            sigmaX=sigma_rho,
            sigmaY=sigma_rho,
            borderType=cv2.BORDER_REFLECT_101,
        )
        ry, rx = np.gradient(rho)
        center_iso_dense_gradient = float(np.hypot(rx, ry)[center_mask].mean())

    # Feature 10: center_orientation_entropy
    crop_I = I_u8[y0:y1, x0:x1].astype(np.int32)
    eh = float(np.abs(crop_I[1:, :] - crop_I[:-1, :]).sum())
    ev = float(np.abs(crop_I[:, 1:] - crop_I[:, :-1]).sum())
    total_e = eh + ev
    if total_e > 0.0:
        ent = 0.0
        for p in (eh / total_e, ev / total_e):
            if p > 0.0:
                ent -= p * np.log2(p)
        center_orientation_entropy = float(np.clip(ent, 0.0, 1.0))
    else:
        center_orientation_entropy = 0.0

    # --- Group D: 2D DCT & Aerial NILS Proxy (Features 11, 12) ---
    # Feature 11: dct_off_axis_energy_ratio
    D = dctn(crop_I.astype(np.float64), type=2, norm="ortho")
    E = D * D
    total_ac = float(E.sum() - E[0, 0])
    dct_off_axis_energy_ratio = float(E[1:, 1:].sum() / total_ac) if total_ac > 1e-12 else 0.0

    # Feature 12: aerial_min_nils_proxy
    sigma_psf = max(1.0, cfg.psf_sigma_mult * cfg.w_min_px)
    aerial = cv2.GaussianBlur(
        I_f,
        ksize=(0, 0),
        sigmaX=sigma_psf,
        sigmaY=sigma_psf,
        borderType=cv2.BORDER_REFLECT_101,
    )
    ay, ax = np.gradient(aerial)
    grad_mag = np.hypot(ax, ay)

    dilated = cv2.dilate(I_u8, _KERNEL_3X3_CROSS)
    outside_edges = (dilated ^ I_u8).astype(bool)
    if cfg.nils_edge_mode == "both":
        eroded = cv2.erode(I_u8, _KERNEL_3X3_CROSS)
        inside_edges = (I_u8 ^ eroded).astype(bool)
        edges = (outside_edges | inside_edges) & center_mask
    elif cfg.nils_edge_mode == "outside":
        edges = outside_edges & center_mask
    else:
        raise ValueError(f"Unknown nils_edge_mode: {cfg.nils_edge_mode}")

    scale_nils = cfg.w_min_px if cfg.nils_normalize else 1.0
    if edges.any():
        nils_vals = scale_nils * grad_mag[edges] / (aerial[edges] + 1e-6)
        aerial_min_nils_proxy = float(np.percentile(nils_vals, cfg.nils_percentile))
    else:
        aerial_min_nils_proxy = float(scale_nils * np.sqrt(2.0 / np.pi) / sigma_psf)

    return {
        "center_corner_count": float(center_corner_count),
        "center_corner_ratio": center_corner_ratio,
        "min_concave_convex_dist": min_concave_convex_dist,
        "center_gap_width_p10": center_gap_width_p10,
        "corner_to_wire_min_gap": corner_to_wire_min_gap,
        "center_line_width_p10": center_line_width_p10,
        "center_line_width_iqr": center_line_width_iqr,
        "tip_to_side_min_clearance": tip_to_side_min_clearance,
        "center_iso_dense_gradient": center_iso_dense_gradient,
        "center_orientation_entropy": center_orientation_entropy,
        "dct_off_axis_energy_ratio": dct_off_axis_energy_ratio,
        "aerial_min_nils_proxy": aerial_min_nils_proxy,
    }


def _extract_worker(args: tuple[str, int, str, str, dict]) -> dict:
    path_str, label, rel_file, split, cfg_dict = args
    cfg = FeatureConfig(**cfg_dict)
    I, strictly_binary = _read_binary_mask(path_str)
    feats = extract_features_from_mask(I, cfg)
    return {
        "file": rel_file,
        "split": split,
        **feats,
        "label": label,
        "_h": int(I.shape[0]),
        "_w": int(I.shape[1]),
        "_strictly_binary": strictly_binary,
        "_empty_or_full": bool(I.sum() == 0 or I.sum() == I.size),
    }


def list_iccad_files(data_root: Path, split: str) -> list[tuple[Path, int, str]]:
    if split == "train":
        sub_dirs = [(1, "train/train_hs"), (0, "train/train_nhs")]
    elif split == "test":
        sub_dirs = [(1, "test/test_hs"), (0, "test/test_nhs")]
    else:
        raise ValueError(f"split must be 'train' or 'test', got {split}")

    items: list[tuple[Path, int, str]] = []
    for label, sub in sub_dirs:
        folder = data_root / sub
        if not folder.exists():
            raise FileNotFoundError(f"Expected folder not found: {folder}")
        for p in sorted(folder.glob("*.png")):
            items.append((p, label, p.relative_to(data_root).as_posix()))
    return items


def extract_split(
    data_root: Path,
    split: str,
    config: FeatureConfig,
    workers: int | None = None,
    limit: int | None = None,
    label_col: str = "label",
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict]:
    items = list_iccad_files(data_root, split)
    if limit is not None:
        hs = [it for it in items if it[1] == 1]
        nhs = [it for it in items if it[1] == 0]
        half = max(1, limit // 2)
        items = hs[:half] + nhs[: max(1, limit - half)]

    cfg_dict = asdict(config)
    tasks = [(str(p), lbl, rel, split, cfg_dict) for p, lbl, rel in items]

    n_workers = workers if workers is not None else max(1, min(8, (os.cpu_count() or 2) - 1))
    rows: list[dict] = []
    t0 = time.perf_counter()
    if n_workers <= 1 or len(tasks) <= 16:
        for task in tqdm(tasks, desc=f"Extracting {split}", disable=not show_progress):
            rows.append(_extract_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            chunk = max(1, min(16, len(tasks) // (n_workers * 4) or 1))
            it = ex.map(_extract_worker, tasks, chunksize=chunk)
            for res in tqdm(it, total=len(tasks), desc=f"Extracting {split}", disable=not show_progress):
                rows.append(res)
    elapsed = time.perf_counter() - t0

    df_raw = pd.DataFrame(rows)
    shapes = sorted({(int(r["_h"]), int(r["_w"])) for _, r in df_raw.iterrows()})
    audit = {
        "split": split,
        "count": int(len(df_raw)),
        "hs_count": int((df_raw["label"] == 1).sum()),
        "nhs_count": int((df_raw["label"] == 0).sum()),
        "unique_shapes": [list(s) for s in shapes],
        "non_binary_count": int((~df_raw["_strictly_binary"]).sum()),
        "empty_or_full_count": int(df_raw["_empty_or_full"].sum()),
        "nan_count": int(df_raw[FEATURE_NAMES].isna().sum().sum()),
        "inf_count": int(np.isinf(df_raw[FEATURE_NAMES].to_numpy()).sum()),
        "elapsed_sec": round(elapsed, 2),
    }

    cols = ["file", "split", *FEATURE_NAMES, "label"]
    df = df_raw[cols].copy()
    if label_col != "label":
        df = df.rename(columns={"label": label_col})
    return df, audit


def measure_train_geometry(
    data_root: Path,
    stride: int = 8,
    max_images: int | None = None,
) -> dict:
    items = list_iccad_files(data_root, "train")
    if max_images is not None:
        items = items[:max_images]

    line_runs: list[int] = []
    gap_runs: list[int] = []
    shapes: set[tuple[int, int]] = set()
    non_binary = 0

    def _collect_runs_1d(arr: np.ndarray, ones_out: list[int], zeros_out: list[int]) -> None:
        if arr.size < 3:
            return
        diffs = np.flatnonzero(arr[1:] != arr[:-1]) + 1
        if diffs.size < 2:
            return
        starts, ends = diffs[:-1], diffs[1:]
        lengths = ends - starts
        vals = arr[starts]
        ones_out.extend(lengths[vals == 1].tolist())
        zeros_out.extend(lengths[vals == 0].tolist())

    for p, _, _ in tqdm(items, desc="Calibrating geometry (train only)"):
        I, is_bin = _read_binary_mask(p)
        if not is_bin:
            non_binary += 1
        shapes.add((int(I.shape[0]), int(I.shape[1])))
        for y in range(0, I.shape[0], stride):
            _collect_runs_1d(I[y, :], line_runs, gap_runs)
        for x in range(0, I.shape[1], stride):
            _collect_runs_1d(I[:, x], line_runs, gap_runs)

    def _summarize(vals: list[int]) -> dict:
        if not vals:
            return {}
        arr = np.asarray(vals, dtype=np.int32)
        uniq, cnts = np.unique(arr, return_counts=True)
        top_idx = np.argsort(cnts)[::-1][:5]
        return {
            "count": int(arr.size),
            "min": int(arr.min()),
            "p1": float(np.percentile(arr, 1)),
            "p5": float(np.percentile(arr, 5)),
            "p10": float(np.percentile(arr, 10)),
            "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)),
            "max": int(arr.max()),
            "top_modes": [
                {"px": int(uniq[i]), "count": int(cnts[i]), "share": round(float(cnts[i] / arr.size), 4)}
                for i in top_idx
            ],
        }

    line_stats = _summarize(line_runs)
    gap_stats = _summarize(gap_runs)
    rec_w_min = float(line_stats["top_modes"][0]["px"]) if line_stats else 51.0
    if line_stats:
        major_modes = [m for m in line_stats["top_modes"] if m["px"] >= 15 and m["share"] >= 0.05]
        if major_modes:
            rec_w_min = float(min(m["px"] for m in major_modes))

    return {
        "train_images_scanned": int(len(items)),
        "unique_shapes": [list(s) for s in sorted(shapes)],
        "non_binary_images": non_binary,
        "white_line_runs_px": line_stats,
        "black_gap_runs_px": gap_stats,
        "recommended_w_min_px": rec_w_min,
    }


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0


def uni_stats(vals: np.ndarray, y: np.ndarray) -> dict:
    d = cohens_d(vals[y == 1], vals[y == 0])
    auc = roc_auc_score(y, vals) if np.std(vals) > 0 else 0.5
    return {"cohens_d": round(d, 4), "abs_d": round(abs(d), 4), "uni_auc": round(max(auc, 1.0 - auc), 4)}


def eval_cv(df: pd.DataFrame, label_col: str = "label") -> dict:
    X = df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = df[label_col].to_numpy(dtype=np.int32)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1
    )
    return {
        "lr_auc": round(float(cross_val_score(lr, X, y, cv=cv, scoring="roc_auc").mean()), 4),
        "lr_ap": round(float(cross_val_score(lr, X, y, cv=cv, scoring="average_precision").mean()), 4),
        "rf_auc": round(float(cross_val_score(rf, X, y, cv=cv, scoring="roc_auc").mean()), 4),
        "rf_ap": round(float(cross_val_score(rf, X, y, cv=cv, scoring="average_precision").mean()), 4),
    }


def run_unit_tests() -> None:
    # 1. Rectangle: 4 corners, no ~2px corner spurs in width
    I_rect = np.zeros((400, 400), dtype=np.uint8)
    I_rect[175:225, 100:300] = 1
    f_rect = extract_features_from_mask(I_rect, FeatureConfig(w_min_px=51.0, center_frac=0.6))
    assert f_rect["center_corner_count"] == 4.0
    assert abs(f_rect["center_line_width_p10"] - 50.0) <= 1.0
    assert f_rect["center_line_width_iqr"] <= 1.0

    # 2. Diagonal corners must not trigger a fake tip
    I_fp = np.zeros((200, 200), dtype=np.uint8)
    I_fp[100:120, 90:93] = 1
    I_fp[80:100, 94:100] = 1
    f_fp = extract_features_from_mask(I_fp, FeatureConfig(w_min_px=20.0, center_frac=0.5))
    assert f_fp["tip_to_side_min_clearance"] == np.hypot(200, 200)

    # 3. Offset tip-to-side obstacle (gap = 20 px)
    I_tip = np.zeros((200, 200), dtype=np.uint8)
    I_tip[100:160, 90:110] = 1
    I_tip[70:80, 105:130] = 1
    f_tip = extract_features_from_mask(I_tip, FeatureConfig(w_min_px=20.0, center_frac=0.5))
    assert abs(f_tip["tip_to_side_min_clearance"] - 20.0) < 1e-6

    # 4. Pure 1D bars: 0 corners, 0 entropy, 0 off-axis DCT
    I_1d = np.zeros((400, 400), dtype=np.uint8)
    for y in range(40, 360, 100):
        I_1d[y : y + 50, :] = 1
    f_1d = extract_features_from_mask(I_1d, FeatureConfig(w_min_px=51.0, center_frac=0.6))
    assert f_1d["center_corner_count"] == 0.0
    assert f_1d["center_orientation_entropy"] == 0.0
    assert f_1d["dct_off_axis_energy_ratio"] < 1e-12

    # 5. Blank and full images stay finite
    for arr in [np.zeros((200, 200), np.uint8), np.ones((200, 200), np.uint8)]:
        fv = extract_features_from_mask(arr, FeatureConfig())
        assert all(np.isfinite(v) for v in fv.values())

    print("All 5 unit tests passed.")


def tune_parameters(data_root: Path, workers: int | None = None) -> dict:
    """Calibrate w_min_px and tune feature params strictly on iccad1/train."""
    geom = measure_train_geometry(data_root, stride=8)
    w_min = float(geom["recommended_w_min_px"])

    # Sweep center_frac (M_c)
    mc_results = []
    for mc in [0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        df_mc, _ = extract_split(
            data_root, "train", FeatureConfig(w_min_px=w_min, center_frac=mc), workers=workers, show_progress=False
        )
        mc_results.append({"center_frac": mc, "window_px": int(round(mc * 1200)), **eval_cv(df_mc)})
    best_mc = max(mc_results, key=lambda r: 0.5 * (r["lr_auc"] + r["rf_auc"]))["center_frac"]

    # Load train masks once for feature-specific sweeps
    items = list_iccad_files(data_root, "train")
    masks = [_read_binary_mask(p)[0] for p, _, _ in items]
    y = np.array([lbl for _, lbl, _ in items], dtype=np.int32)
    H, W = masks[0].shape
    diag = float(np.hypot(H, W))
    y0, y1, x0, x1 = _center_bounds(H, W, best_mc)
    c_mask = np.zeros((H, W), dtype=bool)
    c_mask[y0:y1, x0:x1] = True
    c_mask_2x2 = c_mask[:-1, :-1]
    convex_maps = [(m[:-1, :-1] + m[:-1, 1:] + m[1:, :-1] + m[1:, 1:]) == 1 for m in masks]
    concave_maps = [(m[:-1, :-1] + m[:-1, 1:] + m[1:, :-1] + m[1:, 1:]) == 3 for m in masks]

    # Sweep Feature 3: min_concave_convex_dist outer-corner scope
    out_pts_results = []
    for mode in ["all", "center"]:
        vals = np.array([
            float(cdist(np.argwhere(ccv & c_mask_2x2), np.argwhere(cvx & c_mask_2x2) if mode == "center" else np.argwhere(cvx)).min())
            if (ccv & c_mask_2x2).any() and ((cvx & c_mask_2x2) if mode == "center" else cvx).any() else diag
            for cvx, ccv in zip(convex_maps, concave_maps)
        ])
        out_pts_results.append({"out_pts_mode": mode, "coverage": round(float((vals < diag - 1e-6).mean()), 4), **uni_stats(vals, y)})

    # Sweep Feature 8: tip_to_side_min_clearance max tip width
    tip_results = []
    for mult in [1.5, 2.0, 2.5, 3.0, 4.0]:
        vals = np.array([_compute_tip_clearance(m, cvx, y0, y1, x0, x1, w_min, mult, 2, diag) for m, cvx in zip(masks, convex_maps)])
        tip_results.append({"tip_width_mult": mult, "max_tip_w_px": int(round(mult * w_min)), "coverage": round(float((vals < diag - 1e-6).mean()), 4), **uni_stats(vals, y)})

    # Sweep Feature 9: center_iso_dense_gradient smoothing scale
    rho_results = []
    sh, sw = H // 4, W // 4
    sy0, sy1, sx0, sx1 = _center_bounds(sh, sw, best_mc)
    smasks = [cv2.resize(m.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) for m in masks]
    for srf in [0.04, 0.06, 0.08, 0.12, 0.16, 0.20, 0.25]:
        sr = max(0.5, srf * sw)
        vals = np.array([
            float(np.hypot(*(np.gradient(cv2.GaussianBlur(sm, (0, 0), sr, sr, borderType=cv2.BORDER_REFLECT_101))[::-1]))[sy0:sy1, sx0:sx1].mean())
            for sm in smasks
        ])
        rho_results.append({"sigma_rho_frac": srf, "sigma_px": round(srf * W, 1), **uni_stats(vals, y)})

    # Sweep Feature 12: aerial_min_nils_proxy PSF blur and edge side
    nils_results = []
    mfs = [m.astype(np.float32) for m in masks]
    out_e = [((cv2.dilate(m, _KERNEL_3X3_CROSS) ^ m).astype(bool) & c_mask) for m in masks]
    both_e = [(((cv2.dilate(m, _KERNEL_3X3_CROSS) ^ m) | (m ^ cv2.erode(m, _KERNEL_3X3_CROSS))).astype(bool) & c_mask) for m in masks]
    for psm in [0.25, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20]:
        sp = max(1.0, psm * w_min)
        fb = float(w_min * np.sqrt(2.0 / np.pi) / sp)
        vo, vb = np.empty(len(mfs)), np.empty(len(mfs))
        for i, mf in enumerate(mfs):
            ae = cv2.GaussianBlur(mf, (0, 0), sp, sp, borderType=cv2.BORDER_REFLECT_101)
            ay, ax = np.gradient(ae)
            gm = np.hypot(ax, ay)
            vo[i] = float(np.percentile(w_min * gm[out_e[i]] / (ae[out_e[i]] + 1e-6), 5)) if out_e[i].any() else fb
            vb[i] = float(np.percentile(w_min * gm[both_e[i]] / (ae[both_e[i]] + 1e-6), 5)) if both_e[i].any() else fb
        for em, vv in [("outside", vo), ("both", vb)]:
            nils_results.append({"nils_edge_mode": em, "psf_sigma_mult": psm, "sigma_psf_px": round(sp, 2), **uni_stats(vv, y)})

    best_nils = max(nils_results, key=lambda r: (r["uni_auc"], r["abs_d"]))
    tuned_config = {
        "w_min_px": w_min,
        "center_frac": best_mc,
        "tip_width_mult": max(tip_results, key=lambda r: (r["uni_auc"], r["coverage"]))["tip_width_mult"],
        "min_tip_w_px": 2,
        "psf_sigma_mult": best_nils["psf_sigma_mult"],
        "sigma_rho_frac": max(rho_results, key=lambda r: (r["uni_auc"], r["abs_d"]))["sigma_rho_frac"],
        "rho_downsample": 4,
        "out_pts_mode": max(out_pts_results, key=lambda r: (r["uni_auc"], r["abs_d"]))["out_pts_mode"],
        "nils_edge_mode": best_nils["nils_edge_mode"],
        "nils_normalize": True,
        "nils_percentile": 5.0,
    }
    return {
        "geometry_train_only": geom,
        "center_frac_sweep": mc_results,
        "out_pts_mode_sweep": out_pts_results,
        "tip_width_mult_sweep": tip_results,
        "sigma_rho_frac_sweep": rho_results,
        "nils_sweep": nils_results,
        "tuned_config": tuned_config,
    }


def evaluate_baseline_rf(train_df: pd.DataFrame, test_df: pd.DataFrame, label_col: str = "label") -> None:
    y_tr = train_df[label_col].to_numpy(dtype=np.int32)
    rows = []
    for col in FEATURE_NAMES:
        x = train_df[col].to_numpy(dtype=np.float64)
        rows.append({
            "feature": col,
            **uni_stats(x, y_tr),
            "train_hs_med": round(float(np.median(x[y_tr == 1])), 4),
            "train_nhs_med": round(float(np.median(x[y_tr == 0])), 4),
        })
    print("\nTrain-only feature separability:")
    print(pd.DataFrame(rows).sort_values("uni_auc", ascending=False).to_string(index=False))

    X_tr = train_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    X_te = test_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_te = test_df[label_col].to_numpy(dtype=np.int32)
    rf = RandomForestClassifier(
        n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced", max_features="sqrt", min_samples_leaf=1
    )
    rf.fit(X_tr, y_tr)
    prob = rf.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)  # fixed default threshold; no test tuning
    cm = confusion_matrix(y_te, pred, labels=[1, 0])
    print("\nHeld-out test RF (threshold=0.5, no test tuning):")
    print({
        "accuracy": round(float((pred == y_te).mean()), 4),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
        "avg_precision": round(float(average_precision_score(y_te, prob)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_te, pred)), 4),
        "cm_rows_HS_NHS_cols_HS_NHS": cm.tolist(),
    })
    imp = pd.Series(rf.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    print("\nRF feature importances:")
    print(imp.to_string())


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Local ICCAD1 12-feature pipeline (twin of features_extract.ipynb).")
    default_root = Path(__file__).resolve().parent / "iccad-official" / "iccad1"
    default_out = Path(__file__).resolve().parent / "output_features"

    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--config-json", type=Path, default=None)
    parser.add_argument("--retune", action="store_true")
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=["both", "train", "test"], default="both")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = args.out_dir / "train_tuning_summary.json"
    cfg_path = args.out_dir / "tuned_config.json"
    train_csv = args.out_dir / "iccad1_train_12features.csv"
    test_csv = args.out_dir / "iccad1_test_12features.csv"

    # 1. Unit tests
    run_unit_tests()

    # 2. Ask whether to retune or reuse saved/built-in tuned parameters
    if args.config_json is not None:
        tuned_config = json.loads(args.config_json.read_text(encoding="utf-8"))
        do_tune = False
        print(f"Using config from: {args.config_json}")
    elif args.retune:
        do_tune = True
    elif args.no_tune or args.limit is not None:
        do_tune = False
    else:
        ans = input("Run tuning again and update parameters? (y/n) [n]: ").strip().lower()
        do_tune = ans in ("y", "yes")

    if do_tune:
        summary = tune_parameters(args.data_root, workers=args.workers)
        tuned_config = summary["tuned_config"]
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        cfg_path.write_text(json.dumps(tuned_config, indent=2), encoding="utf-8")
        print(f"Tuning complete. Saved updated parameters to: {cfg_path}")
    elif args.config_json is None:
        if cfg_path.exists():
            tuned_config = json.loads(cfg_path.read_text(encoding="utf-8"))
            print(f"Using saved tuned parameters from: {cfg_path}")
        elif summary_json.exists():
            tuned_config = json.loads(summary_json.read_text(encoding="utf-8"))["tuned_config"]
            cfg_path.write_text(json.dumps(tuned_config, indent=2), encoding="utf-8")
            print(f"Using saved tuned parameters from: {summary_json}")
        else:
            tuned_config = asdict(FeatureConfig())
            print("Using built-in tuned parameters from FeatureConfig.")

    cfg = FeatureConfig(**tuned_config)
    print("Active FeatureConfig:", json.dumps(asdict(cfg), indent=2))

    # 3. Extract CSVs if retuned, forced, missing, or smoke test
    need_extract = (
        do_tune
        or args.force_extract
        or args.limit is not None
        or not (train_csv.exists() and test_csv.exists())
    )
    if need_extract:
        meta: dict = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "data_root": str(args.data_root.resolve()),
            "config": asdict(cfg),
            "versions": {"cv2": cv2.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "splits": {},
        }
        splits = ["train", "test"] if args.split == "both" else [args.split]
        for sp in splits:
            df, audit = extract_split(
                args.data_root, sp, cfg, workers=args.workers, limit=args.limit, label_col=args.label_col
            )
            out_csv = args.out_dir / f"iccad1_{sp}_12features.csv"
            df.to_csv(out_csv, index=False)
            audit["output_csv"] = str(out_csv.resolve())
            meta["splits"][sp] = audit
            print(f"{sp}: saved {len(df)} rows to {out_csv} ({audit['elapsed_sec']}s, NaN={audit['nan_count']}, Inf={audit['inf_count']})")
        meta_path = args.out_dir / "extraction_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"meta saved to {meta_path}")
    else:
        print("Loaded existing CSVs (skipped re-extraction).")

    # 4. Integrity checks & optional RF baseline
    if args.split == "both" and train_csv.exists() and test_csv.exists():
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)
        assert train_df[FEATURE_NAMES].isna().sum().sum() == 0
        assert test_df[FEATURE_NAMES].isna().sum().sum() == 0
        assert not np.isinf(train_df[FEATURE_NAMES].to_numpy()).any()
        assert not np.isinf(test_df[FEATURE_NAMES].to_numpy()).any()
        if args.limit is None:
            assert len(train_df) == 439 and len(test_df) == 4905
        print("Train:", train_df.shape, "| Test:", test_df.shape)
        if not args.skip_baseline and args.limit is None:
            evaluate_baseline_rf(train_df, test_df, label_col=args.label_col)


if __name__ == "__main__":
    main()
