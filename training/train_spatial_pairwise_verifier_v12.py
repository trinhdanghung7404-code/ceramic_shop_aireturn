"""
training/train_spatial_pairwise_verifier_v12.py
==============================================
Upgrades SpatialPairwiseVerifier (V11 -> V12) for Real Handheld Phone Generalization:
  1. Reuses V11 16x16x384 D1-D4 + intact_30 + cce7ffe0 + grazing/ramp cache (zero holdout leak).
  2. Mines audited Real-Phone Hard Negatives from non-holdout upload views (with sift_rmse unlocked
     up to 2.8 + stand-boundary masking + _tile_oversized_bbox for large contours).
  3. Synthesizes Multi-Vase 3D Cylindrical Phone-Regime Positives & Negatives across all 20 vases
     (Vase3DSurfaceModel-style 3D azimuth/elevation parallax + scale shrinkage + JPEG/ISO optics)
     so both Y=0 and Y=1..3 exist in the tilted phone regime (eliminating B22 overfitting and
     Domain-Class Confounding shortcuts).
  4. Runs 5-Fold Unseen-Vase GroupKFold CV + Leave-One-Session-Out Phone CV, calibrating two
     separate leak-free Split Conformal thresholds:
       - conformal_tau       (studio/homography regime: sift_rmse <= 1.2, alpha=0.005)
       - conformal_tau_phone (handheld 3D phone regime: sift_rmse > 1.2, alpha=0.015)

STRICT HOLDOUT PURITY:
  - Excludes D5_Intricate_Artistry completely (contains synthetic strokes added to ret only).
  - Excludes FORBIDDEN_INTACT_FILES {intact_11_B14_left.png, intact_21_B2_front_raw.jpg}.
  - Excludes FORBIDDEN_UPLOAD_SESSIONS {391b5fd1, e5a41425, 45144e17, 01d95c31, d5fb7b1b}.
  - Excludes 02b2aaa6, 66379f44, b85d5279 and defective/contaminated upload views.
"""

import argparse
import contextlib
import gc
import io
import inspect
import json
import math
import os
import random
import shutil
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TORCH_HOME", r"E:\Ceramic_Defect_Benchmark\cache\torch")
os.environ.setdefault("HF_HOME", r"E:\Ceramic_Defect_Benchmark\cache\huggingface")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import core.pipeline as pl_mod
from core.classifier import CLASS_NAMES, SpatialPairwiseVerifier
from core.pipeline import ReferencePipeline, resolve_profile_id
from training.train_spatial_pairwise_verifier import (
    FORBIDDEN_INTACT_FILES,
    FORBIDDEN_UPLOAD_SESSIONS,
    PROFILES_DIR,
    UPLOADS_DIR,
    align_pair_like_pipeline,
    assign_balanced_vase_folds,
    compute_metrics,
    load_dinov2_backbone,
    set_seed,
    standardize_image_with_bbox,
)
from training.train_spatial_pairwise_verifier_v11 import (
    DATASET_CACHE_PATH as V11_DATASET_CACHE_PATH,
    _bbox_gap,
    _bbox_iou,
    _clamp_box,
    _extract_p2_contours,
    compute_conformal_tau,
    compute_lab_k3_1024,
    make_crop_pair_v11,
)

V12_DELTA_CACHE_PATH = os.path.join(BENCHMARK_ROOT, "cache", "spatial_pairwise_dataset_v12_phone3d_delta.pt")
OUT_MODEL_PATH = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier.pt")
V11_BACKUP_MODEL_PATH = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier_v11_backup.pt")
FOLDS_DIR = os.path.join(BASE_DIR, "models", "v12_folds")

# Additional upload sessions kept strictly out of V12 training/calibration
EXTRA_EXCLUDED_SESSIONS = {"02b2aaa6", "66379f44", "b85d5279"}

# Visually verified clean intact non-holdout customer upload views ONLY:
REAL_PHONE_CLEAN_SPECS: List[Tuple[str, str, str, str]] = [
    ("a6221fba", "B22", "front", "customer_front_processed.png"),
    ("a6221fba", "B22", "back",  "customer_back_processed.png"),
    ("a6221fba", "B22", "left",  "customer_left_processed.png"),
    ("a6221fba", "B22", "right", "customer_right_processed.png"),

    ("c1bb00b9", "B22", "front", "customer_front_processed.png"),
    ("c1bb00b9", "B22", "back",  "customer_back_processed.png"),
    ("c1bb00b9", "B22", "left",  "customer_left_processed.png"),
    ("c1bb00b9", "B22", "right", "customer_right_processed.png"),

    ("SESSION-1795882457096-7623", "B22", "front", "customer_front_processed.png"),
    ("SESSION-1795882457096-7623", "B22", "back",  "customer_back_processed.png"),
    ("SESSION-1795882457096-7623", "B22", "left",  "customer_left_processed.png"),
    ("SESSION-1795882457096-7623", "B22", "right", "customer_right_processed.png"),

    ("82281fcd", "B6",  "front", "customer_front_processed.png"),
    ("82281fcd", "B6",  "back",  "customer_back_processed.png"),
    ("82281fcd", "B6",  "left",  "customer_left_processed.png"),
    ("82281fcd", "B6",  "right", "customer_right_processed.png"),

    ("2b12c014", "B22", "front", "customer_front_processed.png"),
    ("2b12c014", "B22", "back",  "customer_back_processed.png"),
    ("2b12c014", "B22", "left",  "customer_left_processed.png"),
    # 2b12c014/right excluded (blue pen mark)

    ("b4b3df28", "B22", "front", "customer_front_processed.png"),
    ("b4b3df28", "B22", "left",  "customer_left_processed.png"),
    # b4b3df28/back,right excluded (cyan ribbon)

    ("d711adbf", "B22", "front", "customer_front_processed.png"),
    ("d711adbf", "B22", "back",  "customer_back_processed.png"),
    ("d711adbf", "B22", "right", "customer_right_processed.png"),
    # d711adbf/left excluded (left-rim background clip)

    ("f8afcd76", "B22", "front", "customer_front_processed.png"),
    ("f8afcd76", "B22", "back",  "customer_back_processed.png"),
    ("f8afcd76", "B22", "right", "customer_right_processed.png"),
    # f8afcd76/left excluded (left-rim background clip)
]


def _extract_cylindrical_profile(fg_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, int]:
    h, w = fg_mask.shape[:2]
    ys = np.where(fg_mask > 0)[0]
    if len(ys) < 20:
        return np.full(h, w / 2.0, np.float32), np.full(h, w / 4.0, np.float32), 0, h - 1
    y_top, y_bot = int(ys.min()), int(ys.max())
    xc = np.full(h, w / 2.0, dtype=np.float32)
    rad = np.zeros(h, dtype=np.float32)
    for y in range(y_top, y_bot + 1):
        xs = np.where(fg_mask[y] > 0)[0]
        if len(xs) >= 10:
            xc[y] = 0.5 * (float(xs[0]) + float(xs[-1]))
            rad[y] = max(8.0, 0.5 * (float(xs[-1]) - float(xs[0])))
    valid = np.where(rad > 0)[0]
    if len(valid) > 15:
        k = np.ones(15, dtype=np.float32) / 15.0
        rad[valid] = np.convolve(np.pad(rad[valid], 7, mode="edge"), k, mode="valid")
        xc[valid] = np.convolve(np.pad(xc[valid], 7, mode="edge"), k, mode="valid")
    return xc, rad, y_top, y_bot


def warp_3d_phone_sample(
    img_bgr: np.ndarray,
    fg_mask: np.ndarray,
    gt_bbox: Optional[Tuple[int, int, int, int]],
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """
    Simulates real handheld 3D camera viewpoint shift around a curved vase + scale shrinkage +
    phone exposure/noise/JPEG compression. Cannot be inverted by planar 2D homography, matching
    real smartphone sift_rmse (~1.4-2.6 px) and context bijection (~0.30-0.45) across all 20 SKUs.
    """
    h, w = img_bgr.shape[:2]
    xc, rad, y_top, y_bot = _extract_cylindrical_profile(fg_mask)
    h_vase = max(20.0, float(y_bot - y_top))

    # 3D camera pose offsets (yaw & pitch)
    dphi = math.radians(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 11.5))
    dpsi = math.radians(rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 7.5))
    scale_s = rng.uniform(0.66, 0.92)
    rot_deg = rng.uniform(-3.0, 3.0)
    tx = rng.uniform(-16.0, 16.0)
    ty = rng.uniform(-18.0, 10.0)

    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    # Inverse cylindrical parallax map in source coordinates
    rad_2d = np.maximum(10.0, rad)[:, None]
    xc_2d = xc[:, None]
    dx_norm = np.clip((gx - xc_2d) / rad_2d, -0.985, 0.985)
    th = np.arcsin(dx_norm)
    cos_th = np.sqrt(np.maximum(0.0, 1.0 - dx_norm * dx_norm))

    # Interior taper so silhouette boundary transitions smoothly without jagged spikes
    dist_in = cv2.distanceTransform((fg_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    inside_w = np.clip(dist_in / 14.0, 0.0, 1.0).astype(np.float32)

    dx_3d = -rad_2d * (np.sin(th - dphi) - np.sin(th)) * inside_w
    dy_3d = -rad_2d * cos_th * math.sin(dpsi) * inside_w

    # Apply global similarity scale/rotation + slight perspective keystone around vase center
    cx_v = float(np.median(xc[y_top:y_bot + 1]))
    cy_v = 0.5 * (y_top + y_bot)
    M_inv = cv2.getRotationMatrix2D((cx_v, cy_v), -rot_deg, 1.0 / scale_s)
    M_inv[0, 2] -= tx / scale_s
    M_inv[1, 2] -= ty / scale_s

    gx_a = M_inv[0, 0] * gx + M_inv[0, 1] * gy + M_inv[0, 2]
    gy_a = M_inv[1, 0] * gx + M_inv[1, 1] * gy + M_inv[1, 2]

    # Sample 3D field at transformed coordinates (recomputing cylindrical params on destination approx by remap)
    # Using destination coordinate approximation keeps map smooth & single-pass
    src_x = (gx_a + dx_3d).astype(np.float32)
    src_y = (gy_a + dy_3d).astype(np.float32)

    warped_bgr = cv2.remap(img_bgr, src_x, src_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    warped_fg = cv2.remap(fg_mask, src_x, src_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    warped_bbox = None
    if gt_bbox is not None:
        bx, by, bw, bh = [int(v) for v in gt_bbox]
        gt_m = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(gt_m, (max(0, bx), max(0, by)), (min(w - 1, bx + bw), min(h - 1, by + bh)), 255, -1)
        gt_m = cv2.bitwise_and(gt_m, fg_mask)
        w_gtm = cv2.remap(gt_m, src_x, src_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ys_g, xs_g = np.where(w_gtm > 0)
        if len(ys_g) >= 12:
            x0g, y0g = int(xs_g.min()), int(ys_g.min())
            x1g, y1g = int(xs_g.max()) + 1, int(ys_g.max()) + 1
            warped_bbox = (x0g, y0g, max(6, x1g - x0g), max(6, y1g - y0g))

    # Optional synthetic dark pedestal underneath bottom 10% (mimics wooden stand captures)
    if rng.random() < 0.65:
        ys_wf = np.where(warped_fg > 0)[0]
        if len(ys_wf) > 40:
            yb_w = int(ys_wf.max())
            xs_bot = np.where(warped_fg[max(0, yb_w - 8)] > 0)[0]
            if len(xs_bot) >= 10:
                cx_b = int(0.5 * (xs_bot[0] + xs_bot[-1]))
                rx_b = max(40, int(0.58 * (xs_bot[-1] - xs_bot[0])))
                ry_b = rng.randint(18, 34)
                cy_b = min(h - ry_b - 2, yb_w + ry_b // 2)
                st_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.ellipse(st_mask, (cx_b, cy_b), (rx_b, ry_b), 0, 0, 360, 255, -1)
                stand_zone = (st_mask > 0) & ((warped_fg == 0) | (gy >= yb_w - rng.randint(6, 14)))
                st_col = np.array([rng.randint(35, 62), rng.randint(45, 75), rng.randint(68, 105)], dtype=np.uint8)
                warped_bgr[stand_zone] = st_col
                warped_fg[stand_zone] = 255

    # Phone radiometric variation: gain + color temp + smooth vertical light ramp + ISO noise + JPEG
    out_f = warped_bgr.astype(np.float32)
    fg_b = warped_fg > 0
    g_lum = rng.uniform(0.86, 1.12)
    out_f[..., 0] *= g_lum * rng.uniform(0.94, 1.05)
    out_f[..., 1] *= g_lum
    out_f[..., 2] *= g_lum * rng.uniform(0.95, 1.06)
    # Subtle side lighting gradient across vase
    ramp = (1.0 + rng.uniform(-0.14, 0.14) * ((gx - w / 2.0) / (w / 2.0)))[..., None]
    out_f = np.clip(out_f * ramp + np.random.normal(0.0, rng.uniform(1.2, 2.5), out_f.shape).astype(np.float32), 0.0, 255.0).astype(np.uint8)
    out_f[~fg_b] = [255, 255, 255]

    # JPEG compression artifacts
    q = rng.randint(74, 92)
    _, enc = cv2.imencode(".jpg", out_f, [cv2.IMWRITE_JPEG_QUALITY, q])
    out_jpg = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    out_jpg[~fg_b] = [255, 255, 255]
    return out_jpg, warped_fg, warped_bbox


def _compute_alignment_rmse(ret_bgr: np.ndarray, ref_bgr: np.ndarray, ref_fg: np.ndarray) -> Tuple[float, float, str]:
    """Fast check of SIFT RMSE + IoU matching align_pair_like_pipeline."""
    sift = cv2.SIFT_create(nfeatures=2500)
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)
    if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
        return 99.0, 0.0, "SILHOUETTE_FALLBACK"
    matches = sorted(cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(des1, des2), key=lambda m: m.distance)
    if len(matches) < 12:
        return 99.0, 0.0, "SILHOUETTE_FALLBACK"
    sp = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dp = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M4, inl4 = cv2.estimateAffinePartial2D(sp, dp, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    n4 = int(inl4.sum()) if inl4 is not None else 0
    if M4 is None or n4 < 12:
        return 99.0, 0.0, "SILHOUETTE_FALLBACK"
    m4b = inl4.ravel().astype(bool)
    rmse = float(np.sqrt(np.mean(np.sum((cv2.transform(sp[m4b], M4) - dp[m4b]) ** 2, axis=-1))))
    method = "SIFT_RANSAC"
    M_best, H_best = M4, None
    if n4 >= 25:
        M6, inl6 = cv2.estimateAffine2D(sp, dp, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        n6 = int(inl6.sum()) if inl6 is not None else 0
        if M6 is not None and n6 >= max(25, int(0.95 * n4)):
            m6b = inl6.ravel().astype(bool)
            r6 = float(np.sqrt(np.mean(np.sum((cv2.transform(sp[m6b], M6) - dp[m6b]) ** 2, axis=-1))))
            if r6 < rmse * 0.85:
                M_best, rmse, method = M6, r6, "SIFT_AFFINE6"
        H8, inl8 = cv2.findHomography(sp, dp, cv2.RANSAC, 5.0)
        n8 = int(inl8.sum()) if inl8 is not None else 0
        if H8 is not None and n8 >= max(35, n4):
            m8b = inl8.ravel().astype(bool)
            r8 = float(np.sqrt(np.mean(np.sum((cv2.perspectiveTransform(sp[m8b], H8) - dp[m8b]) ** 2, axis=-1))))
            if r8 < rmse * 0.80:
                H_best, rmse, method = H8, r8, "SIFT_HOMOGRAPHY"
    return rmse, 0.0, method


_W_PROF_V12: Dict[str, Any] = {}
_W_PIPE_V12 = None
_W_UNLOCKED_V12 = None
_W_CAPTURED_V12: List[Dict[str, Any]] = []


def _w_v12_synth_init():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _w_get_prof_v12(pid: str) -> Optional[Dict[str, Any]]:
    if pid not in _W_PROF_V12:
        pp = os.path.join(PROFILES_DIR, f"{pid}_profile.pt")
        _W_PROF_V12[pid] = torch.load(pp, map_location="cpu", weights_only=False) if os.path.exists(pp) else None
    return _W_PROF_V12[pid]


def _make_tiled_crop_pairs_v12(
    ret_bgr_phot: np.ndarray,
    ref_aligned: np.ndarray,
    bbox: Tuple[int, int, int, int],
    max_tiles: int = 3,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract crop pairs using ReferencePipeline._tile_oversized_bbox + make_crop_pair_v11."""
    tiles = ReferencePipeline._tile_oversized_bbox(bbox, active_mask=None, max_tiles=max_tiles)
    out = []
    for tb, _ in tiles:
        pair = make_crop_pair_v11(ret_bgr_phot, ref_aligned, tb)
        if pair is not None:
            out.append(pair)
    return out


def _w_process_3d_neg(args: Tuple[str, str, int, int]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]]:
    vase_id, slot, var_idx, seed_i = args
    rng = random.Random(seed_i)
    np.random.seed(seed_i % (2**31 - 1))
    pid = f"{vase_id}_{slot}"
    prof = _w_get_prof_v12(pid)
    if prof is None:
        return []

    try:
        ref_bgr = prof["reference_bgr"].copy()
        ref_fg = prof["fg_mask"].copy()
        ret_bgr, ret_fg, _ = warp_3d_phone_sample(ref_bgr, ref_fg, None, rng)
        rmse, _, method = _compute_alignment_rmse(ret_bgr, ref_bgr, ref_fg)
        if method == "SILHOUETTE_FALLBACK" or rmse > 3.5:
            return []

        ret_bgr_phot, ref_aligned, common_vase, valid_mask = align_pair_like_pipeline(ret_bgr, ret_fg, prof)
        # Apply wooden stand mask identical to pipeline.py#L1381-1392
        p_lab = cv2.cvtColor(ref_aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
        r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ys_ref = np.where(ref_fg > 0)[0]
        if len(ys_ref) > 10:
            y_rt, h_rv = float(ys_ref.min()), float(max(10, ys_ref.max() - ys_ref.min()))
            y_nc = np.clip((np.arange(1024)[:, None] - y_rt) / h_rv, 0.0, 1.0)
            st_raw = ((y_nc >= 0.84) & (r_lab[..., 0] < 160.0) & (p_lab[..., 0] >= 195.0)) | ((y_nc >= 0.93) & (r_lab[..., 0] < 185.0) & (p_lab[..., 0] >= 205.0))
            st_m = cv2.dilate(st_raw.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            valid_mask = valid_mask & (~st_m)

        if int(np.count_nonzero(valid_mask)) < 500:
            return []

        dE_k3, d_sob = compute_lab_k3_1024(ret_bgr_phot, ref_aligned, valid_mask)
        p2_list = _extract_p2_contours(dE_k3, valid_mask)
        p2_list.sort(key=lambda c: c["p90"] * math.log1p(c["area"]), reverse=True)

        results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]] = []
        for c in p2_list[:8]:
            for rp in _make_tiled_crop_pairs_v12(ret_bgr_phot, ref_aligned, c["bbox"], max_tiles=2):
                results.append((rp[0], rp[1], rp[2], 0, vase_id, f"3d_phone_neg:{vase_id}_{slot}_v{var_idx}"))
                if len(results) >= 10:
                    return results
        return results
    finally:
        gc.collect()


def _w_process_3d_pos(args: Tuple[str, Dict[str, Any], int]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]]:
    sc, rec, seed_i = args
    rng = random.Random(seed_i)
    np.random.seed(seed_i % (2**31 - 1))
    vase_id = rec["vase_id"]
    view_name = rec["view_name"]
    pid = f"{vase_id}_{view_name}"
    prof = _w_get_prof_v12(pid)
    if prof is None:
        return []

    try:
        ret_bgr_0, ret_fg_0, mapped_bbox_0 = standardize_image_with_bbox(rec["image_path"], rec["bbox_xywh"])
        if mapped_bbox_0 is None:
            return []
        ret_bgr, ret_fg, mapped_bbox = warp_3d_phone_sample(ret_bgr_0, ret_fg_0, mapped_bbox_0, rng)
        if mapped_bbox is None:
            return []

        rmse, _, method = _compute_alignment_rmse(ret_bgr, prof["reference_bgr"], prof["fg_mask"])
        if method == "SILHOUETTE_FALLBACK" or rmse > 3.5:
            return []

        ret_bgr_phot, ref_aligned, common_vase, valid_mask = align_pair_like_pipeline(ret_bgr, ret_fg, prof)
        if int(np.count_nonzero(valid_mask)) < 500:
            return []

        cls_map = {"crack": 1, "chip": 2, "stain": 3}
        gt_cls = cls_map[rec["defect_type"]]
        results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]] = []

        # Primary 3D-warped GT crop (tiled if oversized)
        for pp in _make_tiled_crop_pairs_v12(ret_bgr_phot, ref_aligned, mapped_bbox, max_tiles=2):
            results.append((pp[0], pp[1], pp[2], gt_cls, vase_id, f"3d_phone_pos_{sc}"))

        # Also extract matching P2 contour around the 3D-warped defect if available
        dE_k3, _ = compute_lab_k3_1024(ret_bgr_phot, ref_aligned, valid_mask)
        p2_list = _extract_p2_contours(dE_k3, valid_mask)
        best_p2, best_iou = None, 0.0
        for c in p2_list:
            iou = _bbox_iou(c["bbox"], mapped_bbox)
            if (iou >= 0.08 or _bbox_gap(c["bbox"], mapped_bbox) <= 16.0) and iou < 0.75 and iou > best_iou:
                best_iou, best_p2 = iou, c
        if best_p2 is not None:
            for pp in _make_tiled_crop_pairs_v12(ret_bgr_phot, ref_aligned, best_p2["bbox"], max_tiles=2):
                results.append((pp[0], pp[1], pp[2], gt_cls, vase_id, f"3d_phone_pos_p2_{sc}"))
        return results
    finally:
        gc.collect()


def _w_real_phone_init():
    global _W_PIPE_V12, _W_UNLOCKED_V12, _W_CAPTURED_V12
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    _W_PIPE_V12 = ReferencePipeline()
    _W_CAPTURED_V12 = []

    def _w_capture_batch(ret_bgr_phot, ref_aligned, bboxes, common_vase=None, ret_fg=None, ref_fg_warped=None, cache=None, chunk_size=16):
        g_sz = 16
        crop_px = 224
        max_side = 288
        h_img, w_img = ret_bgr_phot.shape[:2]
        res = []
        for bk in bboxes:
            for tb, _ in ReferencePipeline._tile_oversized_bbox(tuple(int(v) for v in bk), active_mask=None, max_tiles=3):
                x, y, w, h = tb
                cx, cy = x + w / 2.0, y + h / 2.0
                side = int(np.clip(round(max(w, h) * 2.5), 96, max_side))
                half = side // 2
                x1 = max(0, min(w_img - side, int(round(cx)) - half)) if w_img >= side else 0
                y1 = max(0, min(h_img - side, int(round(cy)) - half)) if h_img >= side else 0
                x2, y2 = min(w_img, x1 + side), min(h_img, y1 + side)
                cw, ch = x2 - x1, y2 - y1
                if cw < 16 or ch < 16:
                    continue
                ret_c = cv2.cvtColor(cv2.resize(ret_bgr_phot[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                ref_c = cv2.cvtColor(cv2.resize(ref_aligned[y1:y2, x1:x2], (crop_px, crop_px), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                tx1 = max(0, min(g_sz - 1, int((x - x1) * float(g_sz) / float(cw))))
                tx2 = max(tx1, min(g_sz - 1, int((x + w - x1) * float(g_sz) / float(cw))))
                ty1 = max(0, min(g_sz - 1, int((y - y1) * float(g_sz) / float(ch))))
                ty2 = max(ty1, min(g_sz - 1, int((y + h - y1) * float(g_sz) / float(ch))))
                cm = np.zeros((1, g_sz, g_sz), dtype=np.float32)
                cm[0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0
                _W_CAPTURED_V12.append((ref_c, ret_c, cm))
            # Return dummy safe Normal result so STREAM 6 doesn't duplicate detections across views
            res.append({"hi_max_dissim": 0.1, "hi_mean_dissim": 0.1, "ctx_mutual_rate": 1.0, "ctx_mean_dissim": 0.05, "contrast_ratio": 2.0, "local_mask_iou": 1.0, "bij_in": 1.0, "bij_ctx": 1.0, "pw_probs": [0.99, 0.003, 0.003, 0.004]})
        return res

    _W_PIPE_V12._extract_hires_pairwise_context_batch = _w_capture_batch
    src = textwrap.dedent(inspect.getsource(ReferencePipeline.inspect_return))
    assert "and (sift_rmse <= 1.2)" in src
    src = src.replace("and (sift_rmse <= 1.2)", "and (sift_rmse <= 99.0)")
    ns = {}
    exec(src, pl_mod.__dict__, ns)
    _W_UNLOCKED_V12 = ns["inspect_return"]


def _w_process_real_phone_view(args: Tuple[str, str, str, str]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]]:
    sid, sku, view, fn = args
    assert sid not in FORBIDDEN_UPLOAD_SESSIONS and sid not in EXTRA_EXCLUDED_SESSIONS, f"Holdout violation: {sid}"
    img_path = os.path.join(UPLOADS_DIR, sid, fn)
    if not os.path.exists(img_path):
        return []
    _W_CAPTURED_V12.clear()
    pid = resolve_profile_id(sku, view, PROFILES_DIR)
    tmp_dir = os.path.join(BASE_DIR, "training", "_tmp_v12_phone_extract")
    os.makedirs(tmp_dir, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        rep = _W_UNLOCKED_V12(_W_PIPE_V12, img_path, pid, output_dir=tmp_dir, ablation_mode="B")
    rp = rep.get("result_image")
    if rp and os.path.exists(rp):
        for fp_rm in [rp, rp.replace("_result.jpg", "_report.json")]:
            if os.path.exists(fp_rm):
                try: os.remove(fp_rm)
                except Exception: pass
    # Keep on-policy P2+P3 crops ONLY for clean phone captures (and discard if severe misalignment)
    if rep.get("alignment_method") == "SILHOUETTE_FALLBACK" or float(rep.get("sift_rmse", 99.0)) > 3.5:
        return []
    out = [(ref_c, ret_c, cm, 0, sku, f"real_phone:{sid}:{view}") for (ref_c, ret_c, cm) in _W_CAPTURED_V12]
    gc.collect()
    return out


def dry_warp_check():
    print("[DRY CHECK] Testing warp_3d_phone_sample realism across 6 representative vases...")
    rng = random.Random(42)
    np.random.seed(42)
    rmses_neg, rmses_pos = [], []
    for vid in ["B1", "B4", "B6", "B10", "B15", "B22"]:
        prof = torch.load(os.path.join(PROFILES_DIR, f"{vid}_01_front_profile.pt"), map_location="cpu", weights_only=False)
        wb, wf, _ = warp_3d_phone_sample(prof["reference_bgr"], prof["fg_mask"], None, rng)
        r, _, m = _compute_alignment_rmse(wb, prof["reference_bgr"], prof["fg_mask"])
        rmses_neg.append((vid, round(r, 3), m))
    for sc in ["D1", "D3"]:
        recs = json.load(open(os.path.join(BENCHMARK_ROOT, f"ground_truth_{sc}.json"), "r", encoding="utf-8"))
        for r_item in recs[::75][:6]:
            prof = torch.load(os.path.join(PROFILES_DIR, f"{r_item['vase_id']}_{r_item['view_name']}_profile.pt"), map_location="cpu", weights_only=False)
            rb0, rf0, mb0 = standardize_image_with_bbox(r_item["image_path"], r_item["bbox_xywh"])
            wb, wf, wbox = warp_3d_phone_sample(rb0, rf0, mb0, rng)
            r, _, m = _compute_alignment_rmse(wb, prof["reference_bgr"], prof["fg_mask"])
            rmses_pos.append((r_item["item_id"], round(r, 3), m, wbox is not None))
    print("  3D-Phone Neg RMSEs:", rmses_neg)
    print("  3D-Phone Pos RMSEs:", rmses_pos)


def build_and_cache_v12_delta(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    set_seed(42)
    os.makedirs(os.path.dirname(V12_DELTA_CACHE_PATH), exist_ok=True)
    backbone = load_dinov2_backbone(device)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    out_f_ref, out_f_ret, out_masks, out_labels, out_vases, out_sources = [], [], [], [], [], []
    pending: List[Dict[str, Any]] = []

    def flush():
        if not pending:
            return
        t_ref = [tf(it["ref_crop"]) for it in pending]
        t_ret = [tf(it["ret_crop"]) for it in pending]
        b = torch.stack(t_ref + t_ret, dim=0).to(device)
        with torch.no_grad():
            feats = F.normalize(backbone.get_intermediate_layers(b, n=1)[0], dim=-1, eps=1e-6).cpu().half()
        n = len(pending)
        f_refs = feats[:n].view(n, 16, 16, 384)
        f_rets = feats[n:].view(n, 16, 16, 384)
        for i, it in enumerate(pending):
            out_f_ref.append(f_refs[i])
            out_f_ret.append(f_rets[i])
            out_masks.append(torch.from_numpy(it["cand_mask"]))
            out_labels.append(int(it["label"]))
            out_vases.append(str(it["vase_id"]))
            out_sources.append(str(it["source"]))
        pending.clear()

    def enqueue(ref_c, ret_c, cm, lbl, vid, src):
        pending.append({"ref_crop": ref_c, "ret_crop": ret_c, "cand_mask": cm, "label": lbl, "vase_id": vid, "source": src})
        if len(pending) >= 16:
            flush()

    # PART A: Exact on-policy Real-Phone Clean Hard Negatives (27 audited views, tiled)
    print(f"[DATA V12] 1/3 Extracting Real-Phone P2/P3 Hard Negatives from {len(REAL_PHONE_CLEAN_SPECS)} audited views...", flush=True)
    with ProcessPoolExecutor(max_workers=3, initializer=_w_real_phone_init) as ex:
        for items in ex.map(_w_process_real_phone_view, REAL_PHONE_CLEAN_SPECS, chunksize=2):
            for ref_c, ret_c, cm, lbl, vid, src in items:
                enqueue(ref_c, ret_c, cm, lbl, vid, src)
    flush()
    print(f"  -> Real-Phone harvested: {len(out_labels)} crops ({time.time()-t0:.1f}s)", flush=True)

    # PART B: Multi-Vase 3D-Phone Synthetic Negatives (20 vases x 4 views x 2 poses = 160 renders)
    # & Multi-Vase 3D-Phone Synthetic Positives (456 D1 + 228 D3 = 684 defect renders balanced across 20 vases!)
    d1_recs = json.load(open(os.path.join(BENCHMARK_ROOT, "ground_truth_D1.json"), "r", encoding="utf-8"))
    d3_recs = json.load(open(os.path.join(BENCHMARK_ROOT, "ground_truth_D3.json"), "r", encoding="utf-8"))
    d1_vases = sorted({r["vase_id"] for r in d1_recs})
    assert all("D5" not in r["image_path"] for r in d1_recs + d3_recs)

    neg_tasks = []
    idx_s = 70000
    for vid in d1_vases:
        for slot in ["01_front", "02_back", "03_left", "04_right"]:
            for var_i in range(2):
                idx_s += 1
                neg_tasks.append((vid, slot, var_i, idx_s))

    pos_tasks = []
    # All D1 defects (~456) + every 2nd D3 defect (~228) = ~684 multi-vase 3D-warped defect samples
    for i_r, r in enumerate(d1_recs):
        pos_tasks.append(("D1", r, 80000 + i_r))
    for i_r, r in enumerate(d3_recs[::2]):
        pos_tasks.append(("D3", r, 85000 + i_r))

    n_neg0 = len(out_labels)
    print(f"[DATA V12] 2/3 Extracting Multi-Vase 3D-Phone Negatives ({len(neg_tasks)} renders)...", flush=True)
    with ProcessPoolExecutor(max_workers=3, initializer=_w_v12_synth_init) as ex:
        for items in ex.map(_w_process_3d_neg, neg_tasks, chunksize=4):
            for ref_c, ret_c, cm, lbl, vid, src in items:
                enqueue(ref_c, ret_c, cm, lbl, vid, src)
        flush()
        n_neg_added = len(out_labels) - n_neg0
        print(f"  -> 3D-Phone Negatives harvested: {n_neg_added} crops ({time.time()-t0:.1f}s)", flush=True)

        n_pos0 = len(out_labels)
        print(f"[DATA V12] 3/3 Extracting Multi-Vase 3D-Phone Positives ({len(pos_tasks)} renders)...", flush=True)
        for done_p, items in enumerate(ex.map(_w_process_3d_pos, pos_tasks, chunksize=6), 1):
            for ref_c, ret_c, cm, lbl, vid, src in items:
                enqueue(ref_c, ret_c, cm, lbl, vid, src)
            if done_p % 150 == 0 or done_p == len(pos_tasks):
                flush()
                print(f"    [3D-Pos] {done_p}/{len(pos_tasks)} | pos_crops={len(out_labels)-n_pos0} ({time.time()-t0:.1f}s)", flush=True)
    flush()

    tmp_cleanup = os.path.join(BASE_DIR, "training", "_tmp_v12_phone_extract")
    if os.path.exists(tmp_cleanup):
        shutil.rmtree(tmp_cleanup, ignore_errors=True)

    payload = {
        "f_ref": torch.stack(out_f_ref, dim=0),
        "f_ret": torch.stack(out_f_ret, dim=0),
        "cand_mask": torch.stack(out_masks, dim=0),
        "labels": torch.tensor(out_labels, dtype=torch.long),
        "vase_ids": out_vases,
        "sources": out_sources,
    }
    torch.save(payload, V12_DELTA_CACHE_PATH)
    print(f"[DATA V12] Saved V12 delta cache (N={len(out_labels)}) -> {V12_DELTA_CACHE_PATH}", flush=True)
    return payload


def precompute_maps5(f_ref: torch.Tensor, f_ret: torch.Tensor, nb1: torch.Tensor, nbb: torch.Tensor, bs: int = 512) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for s in range(0, len(f_ref), bs):
            xr = F.normalize(f_ref[s:s + bs].float(), dim=-1, eps=1e-6)
            xt = F.normalize(f_ret[s:s + bs].float(), dim=-1, eps=1e-6)
            dd, sd, mm, sr, bh = SpatialPairwiseVerifier.compute_pairwise_maps(xr, xt, nb1, nbb, return_bijective=True)
            out.append(torch.cat([dd, sd, mm, sr, bh], dim=1).half())
    return torch.cat(out, dim=0)


class PairwiseV12Dataset(Dataset):
    def __init__(self, f_ref, f_ret, maps5, cand_mask, labels, weights, augment: bool = False):
        self.f_ref = f_ref
        self.f_ret = f_ret
        self.maps5 = maps5
        self.cand_mask = cand_mask
        self.labels = labels
        self.weights = weights
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        xr = self.f_ref[idx]
        xt = self.f_ret[idx]
        mp = self.maps5[idx]
        cm = self.cand_mask[idx]
        y = self.labels[idx]
        w = self.weights[idx]
        # Geometric flips only on precomputed maps (exact invariance of pairwise channels!)
        if self.augment:
            if random.random() < 0.5:
                xr = torch.flip(xr, dims=[1]); xt = torch.flip(xt, dims=[1])
                mp = torch.flip(mp, dims=[2]); cm = torch.flip(cm, dims=[2])
            if random.random() < 0.5:
                xr = torch.flip(xr, dims=[0]); xt = torch.flip(xt, dims=[0])
                mp = torch.flip(mp, dims=[1]); cm = torch.flip(cm, dims=[1])
        return xr, xt, mp, cm, y, w


def train_split_v12(
    f_ref_n, f_ret_n, maps5, cand_mask, labels, weights,
    train_idx: np.ndarray,
    val_idx: Optional[np.ndarray],
    device: torch.device,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 8e-4,
):
    tr_ds = PairwiseV12Dataset(
        f_ref_n[train_idx], f_ret_n[train_idx], maps5[train_idx], cand_mask[train_idx],
        labels[train_idx], weights[train_idx], augment=True,
    )
    tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    val_ld = None
    if val_idx is not None and len(val_idx) > 0:
        val_ds = PairwiseV12Dataset(
            f_ref_n[val_idx], f_ret_n[val_idx], maps5[val_idx], cand_mask[val_idx],
            labels[val_idx], weights[val_idx], augment=False,
        )
        val_ld = DataLoader(val_ds, batch_size=256, shuffle=False)

    model = SpatialPairwiseVerifier(
        in_features=384, proj_dim=64, num_classes=4, dropout=0.20,
        grid_size=16, use_bijective_channel=True, use_dilated_block=True,
    ).to(device)
    if init_state is not None:
        model.load_state_dict(init_state, strict=False)

    cls_weights = torch.tensor([1.20, 1.15, 1.0, 1.0], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    best_score, best_ep, best_state, best_probs = -1.0, epochs, None, None
    for ep in range(1, epochs + 1):
        model.train()
        for xr, xt, mp, cm, y, wt in tr_ld:
            xr = F.normalize(xr.float().to(device), dim=-1, eps=1e-6)
            xt = F.normalize(xt.float().to(device), dim=-1, eps=1e-6)
            mp = mp.float().to(device); cm = cm.float().to(device)
            y = y.to(device); wt = wt.float().to(device)
            opt.zero_grad()
            logits = model.forward_from_maps(xr, xt, mp, cm)
            ce = F.cross_entropy(logits, y, weight=cls_weights, label_smoothing=0.05, reduction="none")
            loss = (ce * wt).mean()
            loss.backward()
            opt.step()
        sched.step()

        if val_ld is not None:
            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for xr, xt, mp, cm, y, _ in val_ld:
                    xr = F.normalize(xr.float().to(device), dim=-1, eps=1e-6)
                    xt = F.normalize(xt.float().to(device), dim=-1, eps=1e-6)
                    logits = model.forward_from_maps(xr, xt, mp.float().to(device), cm.float().to(device))
                    vp.append(torch.softmax(logits, dim=-1).cpu().numpy())
                    vt.append(y.numpy())
            pe = np.concatenate(vp, axis=0)
            ye = np.concatenate(vt)
            met = compute_metrics(ye, np.argmax(pe, axis=-1))
            sc_val = met["macro_f1"] + 0.15 * (met["normal_specificity"] / 100.0)
            if sc_val > best_score:
                best_score = sc_val
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_probs = pe

    if val_ld is not None and best_state is not None:
        model.load_state_dict(best_state)
        return model, best_ep, best_probs
    return model, epochs, None


def run_training(rebuild: bool = False):
    set_seed(42)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load V11 base cache + V12 phone/3D delta cache
    v11_data = torch.load(V11_DATASET_CACHE_PATH, map_location="cpu", weights_only=False)
    if (not rebuild) and os.path.exists(V12_DELTA_CACHE_PATH):
        print(f"[DATA V12] Loading cached delta dataset -> {V12_DELTA_CACHE_PATH}", flush=True)
        delta_data = torch.load(V12_DELTA_CACHE_PATH, map_location="cpu", weights_only=False)
    else:
        delta_data = build_and_cache_v12_delta(device)

    f_ref = torch.cat([v11_data["f_ref"], delta_data["f_ref"]], dim=0)
    f_ret = torch.cat([v11_data["f_ret"], delta_data["f_ret"]], dim=0)
    cand_mask = torch.cat([v11_data["cand_mask"], delta_data["cand_mask"]], dim=0)
    labels = torch.cat([v11_data["labels"], delta_data["labels"]], dim=0)
    vase_ids = list(v11_data["vase_ids"]) + list(delta_data["vase_ids"])
    sources = list(v11_data["sources"]) + list(delta_data["sources"])
    n_v11 = len(v11_data["labels"])
    del v11_data, delta_data; gc.collect()

    # Holdout assertions across combined V12 dataset
    assert all("D5" not in s for s in sources), "Holdout failed: D5 found!"
    assert all(not any(f in s for f in FORBIDDEN_INTACT_FILES) for s in sources), "Holdout failed: forbidden intact!"
    assert all(not any(u in s for u in (FORBIDDEN_UPLOAD_SESSIONS | EXTRA_EXCLUDED_SESSIONS)) for s in sources), "Holdout failed: forbidden upload!"

    is_real_phone = np.array([s.startswith("real_phone:") for s in sources])
    is_3d_neg = np.array([s.startswith("3d_phone_neg:") for s in sources])
    is_3d_pos = np.array([s.startswith("3d_phone_pos") for s in sources])
    is_v11_norm = (np.arange(len(labels)) < n_v11) & (labels.numpy() == 0)

    # Sample weights balancing Real-Phone Neg + 3D-Phone Neg + 3D-Phone SymPos
    sample_weights = np.ones(len(labels), dtype=np.float32)
    sample_weights[is_real_phone] = 3.5
    sample_weights[is_3d_neg] = 1.6
    sample_weights[is_3d_pos] = 1.8
    weights_t = torch.from_numpy(sample_weights)

    print(
        f"[V12 DATASET] N={len(labels)} (V11={n_v11}, RealPhone={int(is_real_phone.sum())}, "
        f"3D_Neg={int(is_3d_neg.sum())}, 3D_Pos={int(is_3d_pos.sum())})",
        flush=True,
    )

    # Precompute frozen 5-ch pairwise maps ONCE across all samples using full CPU threads!
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    print("[V12 PREP] Precomputing 5-ch pairwise maps (16x16, bij=True)...", flush=True)
    ref_model = SpatialPairwiseVerifier(grid_size=16, use_bijective_channel=True, use_dilated_block=True)
    maps5 = precompute_maps5(f_ref, f_ret, ref_model.nb1_mask, ref_model.nb_bij_mask)

    # Warm-start from V11 checkpoint if available (safe backup first)
    v11_init_state = None
    if os.path.exists(V11_BACKUP_MODEL_PATH):
        v11_ckpt = torch.load(V11_BACKUP_MODEL_PATH, map_location="cpu", weights_only=False)
        v11_init_state = v11_ckpt.get("model_state_dict")
    elif os.path.exists(OUT_MODEL_PATH):
        v11_ckpt = torch.load(OUT_MODEL_PATH, map_location="cpu", weights_only=False)
        v11_init_state = v11_ckpt.get("model_state_dict")

    # Phase A: Strict 5-Fold Unseen-Vase GroupKFold CV (note: Real-Phone B22 is also excluded from training when B22 is val fold!)
    folds = assign_balanced_vase_folds(vase_ids, n_folds=5)
    n_total = len(labels)
    oof_probs = np.zeros((n_total, 4), dtype=np.float32)
    oof_true = labels.numpy()
    best_epochs: List[int] = []
    os.makedirs(FOLDS_DIR, exist_ok=True)

    print("\n=== PHASE A: Strict 5-Fold Unseen-Vase GroupKFold CV (V12) ===", flush=True)
    for fid in range(5):
        val_idx = np.where(folds == fid)[0]
        train_idx = np.where(folds != fid)[0]
        val_vases = sorted({vase_ids[i] for i in val_idx})
        train_vases = sorted({vase_ids[i] for i in train_idx})
        assert set(val_vases).isdisjoint(set(train_vases)), "Vase leakage!"

        f_model, b_ep, val_p = train_split_v12(
            f_ref, f_ret, maps5, cand_mask, labels, weights_t,
            train_idx, val_idx, device, init_state=v11_init_state,
            epochs=14, batch_size=128, lr=5e-4,
        )
        oof_probs[val_idx] = val_p
        best_epochs.append(b_ep)
        fm = compute_metrics(oof_true[val_idx], np.argmax(val_p, axis=-1))
        print(
            f"  Fold {fid}/4 (n={len(val_idx):4d}): ep={b_ep:2d} | MacroF1={fm['macro_f1']:.4f} | "
            f"NormSpec={fm['normal_specificity']:.2f}% | F1=[N:{fm['per_class']['Normal']['f1']:.3f}, "
            f"Ck:{fm['per_class']['Crack']['f1']:.3f}, Ch:{fm['per_class']['Chip']['f1']:.3f}, St:{fm['per_class']['Stain']['f1']:.3f}]",
            flush=True,
        )

    oof_v11_mask = np.arange(n_total) < n_v11
    m_v11_part = compute_metrics(oof_true[oof_v11_mask], np.argmax(oof_probs[oof_v11_mask], axis=-1))
    print(
        f"\n[OOF V11-Subset Retention]: MacroF1={m_v11_part['macro_f1']:.4f} (V11 ref was 0.9662) | "
        f"NormSpec={m_v11_part['normal_specificity']:.2f}%",
        flush=True,
    )

    # Phase A2: Dedicated Leave-One-Session-Out CV across Real-Phone sessions so every real-phone crop gets OOF score!
    print("\n=== PHASE A2: Session-Disjoint OOF Phone Calibration ===", flush=True)
    real_sessions = sorted({s.split(":")[1] for s, flag in zip(sources, is_real_phone) if flag})
    session_oof_p0: List[float] = []
    # Partition clean real-phone sessions into 4 session-folds (2 sessions per fold)
    for sf in range(0, len(real_sessions), 2):
        held_s = set(real_sessions[sf:sf + 2])
        held_mask = np.array([any(f"real_phone:{hs}:" in s for hs in held_s) for s in sources])
        tr_s_idx = np.where(~held_mask)[0]
        va_s_idx = np.where(held_mask)[0]
        if len(va_s_idx) == 0:
            continue
        _, _, vp_s = train_split_v12(
            f_ref, f_ret, maps5, cand_mask, labels, weights_t,
            tr_s_idx, va_s_idx, device, init_state=v11_init_state,
            epochs=10, batch_size=128, lr=4e-4,
        )
        session_oof_p0.extend(vp_s[:, 0].tolist())
        print(f"  SessionFold {sorted(held_s)} (n={len(va_s_idx):3d}): NormSpec(@0.5)={float(np.mean(np.argmax(vp_s, axis=-1)==0))*100:.2f}%, min_p0={float(vp_s[:,0].min()):.4f}", flush=True)

    # Dual Regime Conformal Calibration
    p0_studio_cal = oof_probs[is_v11_norm, 0]
    p0_3d_neg_cal = oof_probs[is_3d_neg, 0]
    p0_real_cal = np.array(session_oof_p0, dtype=np.float64)
    p0_phone_pool = np.concatenate([p0_3d_neg_cal, p0_real_cal])

    tau_studio = float(np.clip(compute_conformal_tau(p0_studio_cal, 0.005), 0.02, 0.15))
    tau_phone_pool = float(compute_conformal_tau(p0_phone_pool, 0.015))
    tau_phone_real = float(compute_conformal_tau(p0_real_cal, 0.020)) if len(p0_real_cal) >= 20 else tau_phone_pool
    # Conservative phone threshold respecting both 3D-OOF and Session-OOF Real-Phone specificity
    tau_phone = float(np.clip(min(tau_phone_pool, tau_phone_real), 0.012, 0.12))

    print(
        f"\n=== DUAL SPLIT CONFORMAL THRESHOLDS ===\n"
        f"  Studio OOF (n={len(p0_studio_cal)}, alpha=0.005) -> tau_studio = {tau_studio:.5f}\n"
        f"  Phone 3D-Synth OOF (n={len(p0_3d_neg_cal)}) + Session-Disjoint RealPhone OOF (n={len(p0_real_cal)}):\n"
        f"    tau_pool(alpha=0.015)={tau_phone_pool:.5f}, tau_real(alpha=0.02)={tau_phone_real:.5f} -> tau_phone = {tau_phone:.5f}",
        flush=True,
    )

    # Backup V11 production model before saving Dual-Regime V12 bundle!
    if os.path.exists(OUT_MODEL_PATH) and not os.path.exists(V11_BACKUP_MODEL_PATH):
        shutil.copy2(OUT_MODEL_PATH, V11_BACKUP_MODEL_PATH)
        print(f"[BACKUP] Saved V11 production checkpoint -> {V11_BACKUP_MODEL_PATH}", flush=True)

    # Phase B: Train Final Production V12 Phone Specialist on All Non-Holdout Data
    opt_epochs = int(np.clip(round(float(np.median(best_epochs))), 10, 16))
    print(f"\n=== PHASE B: Training Final V12 Phone Specialist Checkpoint (epochs={opt_epochs}) ===", flush=True)
    all_idx = np.arange(n_total)
    final_model, _, _ = train_split_v12(
        f_ref, f_ret, maps5, cand_mask, labels, weights_t,
        all_idx, None, device, init_state=v11_init_state,
        epochs=opt_epochs, batch_size=128, lr=6e-4,
    )
    final_model.conformal_tau = tau_phone
    final_model.conformal_tau_phone = tau_phone
    v12_raw_path = os.path.join(MODELS_DIR, "spatial_pairwise_verifier_v12_phone_raw.pt")
    phone_meta = {
        "version": "V12_phone3d_dual_conformal",
        "n_samples": int(n_total),
        "n_real_phone": int(is_real_phone.sum()),
        "n_3d_neg": int(is_3d_neg.sum()),
        "n_3d_pos": int(is_3d_pos.sum()),
        "opt_epochs": opt_epochs,
        "best_epochs_per_fold": best_epochs,
        "oof_v11_subset": m_v11_part,
        "conformal_tau_studio_oof": round(tau_studio, 5),
        "conformal_tau_phone": round(tau_phone, 5),
        "tau_phone_pool": round(tau_phone_pool, 5),
        "tau_phone_real": round(tau_phone_real, 5),
        "real_phone_sessions": real_sessions,
    }
    final_model.save_weights(v12_raw_path, meta=phone_meta)

    studio_anchor = SpatialPairwiseVerifier.from_checkpoint(V11_BACKUP_MODEL_PATH, device="cpu")
    raw11 = torch.load(V11_BACKUP_MODEL_PATH, map_location="cpu", weights_only=False)
    studio_anchor.conformal_tau_phone = tau_phone
    studio_anchor.set_phone_verifier(final_model)
    studio_anchor.save_weights(
        OUT_MODEL_PATH,
        meta={
            "architecture": "DualRegime(studio<=1.2:V11, phone>1.2:V12)",
            "studio_meta": raw11.get("meta", {}) if isinstance(raw11, dict) else {},
            "phone_meta": phone_meta,
        },
    )
    print(f"[SAVED] Dual-Regime V12 Bundle (studio_tau={studio_anchor.conformal_tau:.5f}, tau_phone={tau_phone:.5f}, {time.time()-t0:.1f}s) -> {OUT_MODEL_PATH}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-warp-check", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.dry_warp_check:
        dry_warp_check()
    elif args.build_only:
        build_and_cache_v12_delta(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        run_training(rebuild=args.rebuild)
