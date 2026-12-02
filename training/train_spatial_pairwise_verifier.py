"""
training/train_spatial_pairwise_verifier.py
===========================================
Extracts 8x8x384 DINOv2 (f_ref, f_ret, cand_mask) spatial pairs using the exact
preprocessing, SIFT/Affine/Homography + diffeomorphic flow alignment, Log-Retinex
normalization, and 112x112 crop geometry of ReferencePipeline, then evaluates
SpatialPairwiseVerifier with strict vase-disjoint 5-Fold Group CV and trains the
final checkpoint at models/spatial_pairwise_verifier.pt.

STRICT HOLDOUT PURITY:
  - Excludes D5_Intricate_Artistry completely (contains synthetic strokes added to ret only).
  - Excludes all verify_final_assertions.py test files & sessions:
      intact_11_B14_left.png, intact_21_B2_front_raw.jpg,
      uploads sessions {391b5fd1, e5a41425, 45144e17, 01d95c31, d5fb7b1b}.
"""

import os
import sys
import json
import glob
import time
import math
import random
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple, Optional, Any

os.environ.setdefault("TORCH_HOME", r"E:\Ceramic_Defect_Benchmark\cache\torch")
os.environ.setdefault("HF_HOME", r"E:\Ceramic_Defect_Benchmark\cache\huggingface")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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

from core.classifier import SpatialPairwiseVerifier, CLASS_NAMES
from core.preprocessor import clean_rembg_image
from core.pipeline import ReferencePipeline, resolve_profile_id

PROFILES_DIR = os.path.join(BASE_DIR, "data", "profiles")
INTACT_DIR = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
DATASET_CACHE_PATH = os.path.join(BASE_DIR, "training", "spatial_pairwise_dataset.pt")
OUT_MODEL_PATH = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier.pt")

FORBIDDEN_INTACT_FILES = {
    "intact_11_B14_left.png",
    "intact_21_B2_front_raw.jpg",
}
FORBIDDEN_UPLOAD_SESSIONS = {
    "391b5fd1",
    "e5a41425",
    "45144e17",
    "01d95c31",
    "d5fb7b1b",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dinov2_backbone(device: torch.device):
    hub_dir = torch.hub.get_dir()
    cached_repo = os.path.join(hub_dir, "facebookresearch_dinov2_main")
    if os.path.exists(cached_repo):
        bb = torch.hub.load(cached_repo, "dinov2_vits14", source="local")
    else:
        bb = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True)
    bb.eval().to(device)
    return bb


def standardize_image_with_bbox(
    img_path: str,
    bbox_xywh: Optional[List[int]] = None,
    target_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """
    Mirrors clean_rembg_image CASE A (RGBA) and CASE B (non-white/raw) identically while
    mapping an input bbox_xywh into 1024x1024 canvas coordinates.
    """
    raw_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if raw_img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    h_in, w_in = raw_img.shape[:2]
    # Fast path for already-1024x1024 clean white canvas PNGs (e.g. customer_*_processed.png)
    if (
        bbox_xywh is None
        and h_in == target_size
        and w_in == target_size
        and len(raw_img.shape) == 3
        and raw_img.shape[2] >= 3
        and np.all(raw_img[:15, :15, :3] > 250)
        and np.all(raw_img[-15:, -15:, :3] > 250)
    ):
        bgr = raw_img[:, :, :3].copy()
        mask = extract_mask_clean_white(bgr)
        return bgr, mask, None

    if len(raw_img.shape) == 3 and raw_img.shape[2] == 4 and np.any(raw_img[:, :, 3] < 240):
        alpha = raw_img[:, :, 3]
        bgr = raw_img[:, :, :3]
        alpha_f = alpha.astype(np.float32) / 255.0
        clean_bgr = (bgr.astype(np.float32) * alpha_f[:, :, None] + 255.0 * (1.0 - alpha_f[:, :, None])).astype(np.uint8)
        mask = (alpha > 128).astype(np.uint8) * 255

        bx, by, bw, bh = cv2.boundingRect(mask)
        if bw > 20 and bh > 20:
            margin = 2
            y_min = max(0, by - margin)
            x_min = max(0, bx - margin)
            y_max = min(clean_bgr.shape[0], by + bh + margin)
            x_max = min(clean_bgr.shape[1], bx + bw + margin)
            clean_bgr = clean_bgr[y_min:y_max, x_min:x_max]
            mask_cropped = mask[y_min:y_max, x_min:x_max]
        else:
            x_min, y_min = 0, 0
            mask_cropped = mask.copy()

        h, w = clean_bgr.shape[:2]
        padding = 48
        scale = min((target_size - 2 * padding) / float(h), (target_size - 2 * padding) / float(w))
        nh, nw = int(h * scale), int(w * scale)
        resized_bgr = cv2.resize(clean_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(mask_cropped, (nw, nh), interpolation=cv2.INTER_NEAREST)

        canvas_bgr = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
        canvas_mask = np.zeros((target_size, target_size), dtype=np.uint8)
        y_off = (target_size - nh) // 2
        x_off = (target_size - nw) // 2
        canvas_bgr[y_off:y_off + nh, x_off:x_off + nw] = resized_bgr
        canvas_mask[y_off:y_off + nh, x_off:x_off + nw] = resized_mask
        canvas_bgr[canvas_mask == 0] = [255, 255, 255]

        mapped_bbox = None
        if bbox_xywh is not None:
            gx, gy, gw, gh = [float(v) for v in bbox_xywh]
            mx = int(np.clip(round((gx - x_min) * scale + x_off), 0, target_size - 4))
            my = int(np.clip(round((gy - y_min) * scale + y_off), 0, target_size - 4))
            mw = max(4, min(target_size - mx, int(round(gw * scale))))
            mh = max(4, min(target_size - my, int(round(gh * scale))))
            mapped_bbox = (mx, my, mw, mh)
        return canvas_bgr, canvas_mask, mapped_bbox

    # General fallback via clean_rembg_image (handles raw phone JPGs)
    canvas_bgr, canvas_mask = clean_rembg_image(img_path, target_size=target_size, return_mask=True)
    if canvas_bgr is None:
        raise RuntimeError(f"clean_rembg_image returned None for {img_path}")
    return canvas_bgr, extract_mask_clean_white(canvas_bgr), None


def extract_mask_clean_white(img_bgr: np.ndarray) -> np.ndarray:
    mask = np.any(img_bgr < 250, axis=2).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest_label).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cnts_ext, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts_ext:
        largest_c = max(cnts_ext, key=cv2.contourArea)
        solid = np.zeros_like(mask)
        cv2.drawContours(solid, [largest_c], -1, 255, -1)
        return solid
    return mask


def align_pair_like_pipeline(
    ret_bgr: np.ndarray,
    ret_fg: np.ndarray,
    prof: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mirrors ReferencePipeline.inspect_return Stage 1 (SIM4 -> AFF6 -> HOM8 + silhouette fallback),
    Stage 2 (common_vase + valid_inspect_mask), Stage 3 (Log-Retinex photometric normalization),
    and Stage 3b (diffeomorphic flow de-parallax).
    """
    h_r, w_r = ret_bgr.shape[:2]
    ref_bgr = prof["reference_bgr"].copy()
    ref_fg = prof["fg_mask"].copy()
    ref_edge_tol = prof.get("edge_tolerance_map")

    if ref_bgr.shape[:2] != (h_r, w_r):
        ref_bgr = cv2.resize(ref_bgr, (w_r, h_r), interpolation=cv2.INTER_AREA)
    if ref_fg.shape[:2] != (h_r, w_r):
        ref_fg = cv2.resize(ref_fg, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
    if ref_edge_tol is not None and ref_edge_tol.shape[:2] != (h_r, w_r):
        ref_edge_tol = cv2.resize(ref_edge_tol, (w_r, h_r), interpolation=cv2.INTER_NEAREST)

    M_best = None
    H_best = None
    alignment_method = "SILHOUETTE_FALLBACK"
    sift_inliers = 0
    sift_rmse = 99.0

    sift = cv2.SIFT_create(nfeatures=2500)
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)

    if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
        if len(matches) >= 8:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            M4, inl4 = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
            n4 = int(inl4.sum()) if inl4 is not None else 0
            if M4 is not None and n4 >= 12:
                s4 = float(np.sqrt(M4[0, 0] ** 2 + M4[0, 1] ** 2))
                theta_deg = float(abs(np.arctan2(M4[1, 0], M4[0, 0]) * 180.0 / np.pi))
                s_min = 0.40 if n4 >= 30 else 0.70
                s_max = 1.65 if n4 >= 30 else 1.35
                if s_min <= s4 <= s_max and theta_deg <= 25.0:
                    M_best = M4
                    alignment_method = "SIFT_RANSAC"
                    sift_inliers = n4
                    mask4 = inl4.ravel().astype(bool)
                    pred4 = cv2.transform(src_pts[mask4], M4)
                    sift_rmse = float(np.sqrt(np.mean(np.sum((pred4 - dst_pts[mask4]) ** 2, axis=-1))))

                    if n4 >= 25:
                        M6, inl6 = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                        n6 = int(inl6.sum()) if inl6 is not None else 0
                        if M6 is not None and n6 >= max(25, int(0.95 * n4)):
                            A = M6[:, :2]
                            sv = np.linalg.svd(A, compute_uv=False)
                            detA = float(np.linalg.det(A))
                            aniso = float(sv[0] / max(1e-6, sv[1]))
                            if detA > 0.0 and aniso <= 1.18 and s_min <= sv[1] and sv[0] <= s_max:
                                mask6 = inl6.ravel().astype(bool)
                                pred6 = cv2.transform(src_pts[mask6], M6)
                                rmse6 = float(np.sqrt(np.mean(np.sum((pred6 - dst_pts[mask6]) ** 2, axis=-1))))
                                if rmse6 < sift_rmse * 0.85:
                                    M_best = M6
                                    alignment_method = "SIFT_AFFINE6"
                                    sift_inliers = n6
                                    sift_rmse = rmse6

                        H8, inl8 = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                        n8 = int(inl8.sum()) if inl8 is not None else 0
                        if H8 is not None and n8 >= max(35, sift_inliers):
                            rx_b, ry_b, rw_b, rh_b = cv2.boundingRect(ref_fg)
                            corners = np.float32([
                                [rx_b, ry_b], [rx_b + rw_b, ry_b],
                                [rx_b + rw_b, ry_b + rh_b], [rx_b, ry_b + rh_b],
                            ]).reshape(-1, 1, 2)
                            warped_c = cv2.perspectiveTransform(corners, H8).reshape(4, 2)
                            area_ref = float(max(1, rw_b * rh_b))
                            area_w = float(cv2.contourArea(warped_c.astype(np.float32)))
                            is_conv = cv2.isContourConvex(warped_c.astype(np.float32))
                            p_norm = float(np.hypot(H8[2, 0], H8[2, 1]))
                            if is_conv and p_norm < 3.5e-4 and (s_min ** 2) * 0.7 <= (area_w / area_ref) <= (s_max ** 2) * 1.3:
                                mask8 = inl8.ravel().astype(bool)
                                pred8 = cv2.perspectiveTransform(src_pts[mask8], H8)
                                rmse8 = float(np.sqrt(np.mean(np.sum((pred8 - dst_pts[mask8]) ** 2, axis=-1))))
                                if rmse8 < sift_rmse * 0.80:
                                    H_best = H8
                                    alignment_method = "SIFT_HOMOGRAPHY"

    if H_best is not None:
        ref_warped = cv2.warpPerspective(ref_bgr, H_best, (w_r, h_r), borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpPerspective(ref_fg, H_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
        ref_edge_tol_w = cv2.warpPerspective(ref_edge_tol, H_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else None
    elif M_best is not None:
        ref_warped = cv2.warpAffine(ref_bgr, M_best, (w_r, h_r), borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
        ref_edge_tol_w = cv2.warpAffine(ref_edge_tol, M_best, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else None
    else:
        alignment_method = "SILHOUETTE_FALLBACK"
        rx, ry, rw, rh = cv2.boundingRect(ref_fg)
        cx, cy, cw, ch = cv2.boundingRect(ret_fg)
        s_scale = max(0.80, min(1.20, ((float(cw) / float(max(10, rw))) + (float(ch) / float(max(10, rh)))) / 2.0))
        dx = float((cx + cw / 2.0) - (rx + rw / 2.0) * s_scale)
        dy = float((cy + ch / 2.0) - (ry + rh / 2.0) * s_scale)
        M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
        ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
        ref_edge_tol_w = cv2.warpAffine(ref_edge_tol, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else None

    common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
    valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    ys_com = np.where(common_vase > 0)[0]
    if len(ys_com) > 0:
        bottom_limit = int(ys_com.max()) - 10
        y_coords = np.arange(h_r)[:, None]
        valid_inspect_mask = valid_inspect_mask & (y_coords <= bottom_limit)

    ret_bgr_phot, _ = ReferencePipeline._normalize_photometric_log_retinex(ret_bgr, ref_warped, valid_inspect_mask)
    if alignment_method != "SILHOUETTE_FALLBACK":
        ref_warped, _, _, _, _ = ReferencePipeline._align_diffeomorphic_flow(
            ret_bgr_phot, ref_warped, ref_edge_tol_w, valid_inspect_mask
        )

    return ret_bgr_phot, ref_warped, common_vase, valid_inspect_mask


def make_crop_pair(
    ret_bgr_phot: np.ndarray,
    ref_aligned: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Mirrors ReferencePipeline._hires_dino_patch_dissimilarity crop box geometry identically.
    Returns (ref_rgb_112, ret_rgb_112, cand_mask_8x8) or None if degenerate.
    """
    h_img, w_img = ret_bgr_phot.shape[:2]
    x, y, w, h = [int(v) for v in bbox]
    cx = x + w / 2.0
    cy = y + h / 2.0
    side = int(np.clip(round(max(w, h) * 2.5), 96, 224))
    half = side // 2
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x1 = max(0, min(w_img - side, x1)) if w_img >= side else 0
    y1 = max(0, min(h_img - side, y1)) if h_img >= side else 0
    x2 = min(w_img, x1 + side)
    y2 = min(h_img, y1 + side)
    cw, ch = x2 - x1, y2 - y1
    if cw < 16 or ch < 16:
        return None

    ret_crop = cv2.cvtColor(cv2.resize(ret_bgr_phot[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    ref_crop = cv2.cvtColor(cv2.resize(ref_aligned[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    tx1 = max(0, min(7, int((x - x1) * 8.0 / float(cw))))
    tx2 = max(tx1, min(7, int((x + w - x1) * 8.0 / float(cw))))
    ty1 = max(0, min(7, int((y - y1) * 8.0 / float(ch))))
    ty2 = max(ty1, min(7, int((y + h - y1) * 8.0 / float(ch))))

    cand_mask = np.zeros((1, 8, 8), dtype=np.float32)
    cand_mask[0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0
    return ref_crop, ret_crop, cand_mask


def compute_fast_lab_k3_diff(
    ret_bgr_phot: np.ndarray,
    ref_aligned: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute K=3 minimum CIELab diff and Sobel residual inside valid_mask."""
    p_lab = cv2.cvtColor(ref_aligned, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2LAB).astype(np.float32)
    h_r, w_r = r_lab.shape[:2]
    if int(np.count_nonzero(valid_mask)) >= 100:
        for ch in range(3):
            pv = p_lab[valid_mask, ch]
            rv = r_lab[valid_mask, ch]
            m_p, m_r = float(np.median(pv)), float(np.median(rv))
            iq_p = float(np.percentile(pv, 90) - np.percentile(pv, 10))
            iq_r = float(np.percentile(rv, 90) - np.percentile(rv, 10))
            g_q = float(np.clip((iq_p + 10.0) / (iq_r + 10.0), 0.70, 1.45))
            r_lab[..., ch] = np.clip((r_lab[..., ch] - m_r) * g_q + m_p, 0.0, 255.0)

    p_pad = cv2.copyMakeBorder(p_lab, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    min_d2 = np.full((h_r, w_r), 1e9, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            sh = p_pad[dy:dy + h_r, dx:dx + w_r]
            diff = r_lab - sh
            d2 = np.sum(diff * diff, axis=-1)
            np.minimum(min_d2, d2, out=min_d2)
    dE_k3 = np.sqrt(min_d2)
    dE_k3[~valid_mask] = 0.0

    rg = cv2.cvtColor(ret_bgr_phot, cv2.COLOR_BGR2GRAY)
    pg = cv2.cvtColor(ref_aligned, cv2.COLOR_BGR2GRAY)
    mr = cv2.magnitude(cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3))
    mp = cv2.dilate(cv2.magnitude(cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3)),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    d_sob = np.maximum(0.0, mr - mp)
    d_sob[~valid_mask] = 0.0
    return dE_k3, d_sob


def _clamp_box(cx: int, cy: int, bw: int, bh: int, w_img: int = 1024, h_img: int = 1024) -> Tuple[int, int, int, int]:
    x = int(np.clip(cx - bw // 2, 0, max(0, w_img - bw)))
    y = int(np.clip(cy - bh // 2, 0, max(0, h_img - bh)))
    return (x, y, bw, bh)


def flush_crop_batch(
    pending_items: List[Dict[str, Any]],
    backbone: torch.nn.Module,
    tf: transforms.Compose,
    device: torch.device,
    out_f_ref: List[torch.Tensor],
    out_f_ret: List[torch.Tensor],
    out_masks: List[torch.Tensor],
    out_labels: List[int],
    out_vases: List[str],
    out_sources: List[str],
):
    if not pending_items:
        return
    tensors_ref = [tf(it["ref_crop"]) for it in pending_items]
    tensors_ret = [tf(it["ret_crop"]) for it in pending_items]
    batch = torch.stack(tensors_ref + tensors_ret, dim=0).to(device)
    with torch.no_grad():
        feats = backbone.get_intermediate_layers(batch, n=1)[0]  # (2N, 64, 384)
        feats = F.normalize(feats, dim=-1, eps=1e-6).cpu().half()
    n = len(pending_items)
    f_refs = feats[:n].view(n, 8, 8, 384)
    f_rets = feats[n:].view(n, 8, 8, 384)
    for i, it in enumerate(pending_items):
        out_f_ref.append(f_refs[i])
        out_f_ret.append(f_rets[i])
        out_masks.append(torch.from_numpy(it["cand_mask"]))
        out_labels.append(int(it["label"]))
        out_vases.append(str(it["vase_id"]))
        out_sources.append(str(it["source"]))
    pending_items.clear()


_W_PROF_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}


def _worker_init():
    cv2.setNumThreads(2)
    torch.set_num_threads(1)
    s = 42 + (os.getpid() % 997)
    random.seed(s)
    np.random.seed(s)


def _worker_get_prof(pid: str) -> Optional[Dict[str, Any]]:
    if pid not in _W_PROF_CACHE:
        pp = os.path.join(PROFILES_DIR, f"{pid}_profile.pt")
        if os.path.exists(pp):
            _W_PROF_CACHE[pid] = torch.load(pp, map_location="cpu", weights_only=False)
        else:
            _W_PROF_CACHE[pid] = None
    return _W_PROF_CACHE[pid]


def _worker_process_benchmark_item(args: Tuple[str, int, Dict[str, Any], int]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]]:
    sc, idx, rec, seed_i = args
    rng = random.Random(seed_i)
    vase_id = rec["vase_id"]
    view_name = rec["view_name"]
    pid = f"{vase_id}_{view_name}"
    prof = _worker_get_prof(pid)
    if prof is None:
        return []

    ret_bgr, ret_fg, mapped_bbox = standardize_image_with_bbox(rec["image_path"], rec["bbox_xywh"])
    if mapped_bbox is None:
        return []

    ret_bgr_phot, ref_aligned, common_vase, valid_mask = align_pair_like_pipeline(ret_bgr, ret_fg, prof)
    results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]] = []
    cls_map = {"crack": 1, "chip": 2, "stain": 3}

    pair = make_crop_pair(ret_bgr_phot, ref_aligned, mapped_bbox)
    if pair is not None:
        results.append((pair[0], pair[1], pair[2], cls_map[rec["defect_type"]], vase_id, f"{sc}_pos"))

    if sc in ("D2", "D3", "D4") and (idx % 3 != 2):
        mx, my, mw, mh = mapped_bbox
        excl = np.zeros((1024, 1024), dtype=np.uint8)
        x_e1 = max(0, mx - 48)
        y_e1 = max(0, my - 48)
        x_e2 = min(1024, mx + mw + 48)
        y_e2 = min(1024, my + mh + 48)
        excl[y_e1:y_e2, x_e1:x_e2] = 255
        search_mask = valid_mask & (excl == 0)

        if int(np.count_nonzero(search_mask)) >= 200:
            ret_512 = cv2.resize(ret_bgr_phot, (512, 512), interpolation=cv2.INTER_AREA)
            ref_512 = cv2.resize(ref_aligned, (512, 512), interpolation=cv2.INTER_AREA)
            search_512 = cv2.resize(search_mask.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            dE_k3, d_sob = compute_fast_lab_k3_diff(ret_512, ref_512, search_512)

            if idx % 2 == 0:
                py, px = divmod(int(np.argmax(dE_k3)), 512)
                if dE_k3[py, px] > 2.0:
                    bw = rng.randint(36, 60)
                    bh = rng.randint(36, 60)
                    nb = _clamp_box(px * 2 + 1, py * 2 + 1, bw, bh, 1024, 1024)
                    npair = make_crop_pair(ret_bgr_phot, ref_aligned, nb)
                    if npair is not None:
                        results.append((npair[0], npair[1], npair[2], 0, vase_id, f"{sc}_neg_peak"))
            else:
                common_512 = cv2.resize((common_vase > 0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                ys_512 = np.where(common_512)[0]
                if len(ys_512) > 50:
                    y_t5, y_b5 = float(ys_512.min()), float(ys_512.max())
                    h_v5 = max(10.0, y_b5 - y_t5)
                    has_row = np.any(common_512, axis=1)
                    xl = np.argmax(common_512, axis=1).astype(np.float32)
                    xr = (511 - np.argmax(common_512[:, ::-1], axis=1)).astype(np.float32)
                    wv = xr - xl
                    y_idx = np.arange(512)
                    xs_grid = np.arange(512, dtype=np.float32)[None, :]
                    row_ok = has_row & (wv > 10.0) & (y_idx >= int(y_t5 + 0.10 * h_v5)) & (y_idx <= int(y_t5 + 0.90 * h_v5))
                    band_512 = row_ok[:, None] & (
                        ((xs_grid >= xl[:, None] + 0.03 * wv[:, None]) & (xs_grid <= xl[:, None] + 0.13 * wv[:, None]))
                        | ((xs_grid >= xr[:, None] - 0.13 * wv[:, None]) & (xs_grid <= xr[:, None] - 0.03 * wv[:, None]))
                    )
                    lat_m = search_512 & band_512
                    if np.any(lat_m):
                        score_m = (0.6 * dE_k3 + 0.12 * d_sob) * lat_m.astype(np.float32)
                        py, px = divmod(int(np.argmax(score_m)), 512)
                        if score_m[py, px] > 1.0:
                            nb = _clamp_box(px * 2 + 1, py * 2 + 1, rng.randint(14, 28), rng.randint(24, 52), 1024, 1024)
                            npair = make_crop_pair(ret_bgr_phot, ref_aligned, nb)
                            if npair is not None:
                                results.append((npair[0], npair[1], npair[2], 0, vase_id, f"{sc}_neg_lat"))
    return results


def _worker_process_intact_item(args: Tuple[str, str, str, str, int]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]]:
    fp, sku, view_n, tag, seed_i = args
    rng = random.Random(seed_i)
    pid = resolve_profile_id(sku, view_n, PROFILES_DIR)
    if pid is None:
        return []
    prof = _worker_get_prof(pid)
    if prof is None:
        return []

    ret_bgr, ret_fg, _ = standardize_image_with_bbox(fp, None)
    ret_bgr_phot, ref_aligned, common_vase, valid_mask = align_pair_like_pipeline(ret_bgr, ret_fg, prof)

    border_band = (cv2.dilate(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0) & (
        cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) == 0
    )
    ys_c = np.where(common_vase > 0)[0]
    if len(ys_c) > 10:
        y_c_min, y_c_max = int(ys_c.min()), int(ys_c.max())
        h_c = max(10, y_c_max - y_c_min)
        mid_y = (np.arange(1024)[:, None] >= y_c_min + int(0.08 * h_c)) & (np.arange(1024)[:, None] <= y_c_max - int(0.08 * h_c))
        search_intact = valid_mask | (border_band & mid_y & (ret_fg > 0))
    else:
        search_intact = valid_mask

    ret_512 = cv2.resize(ret_bgr_phot, (512, 512), interpolation=cv2.INTER_AREA)
    ref_512 = cv2.resize(ref_aligned, (512, 512), interpolation=cv2.INTER_AREA)
    search_512 = cv2.resize(search_intact.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    dE_k3, d_sob = compute_fast_lab_k3_diff(ret_512, ref_512, search_512)
    work = (dE_k3 + 0.08 * d_sob).copy()

    results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]] = []
    for k_i in range(8):
        py, px = divmod(int(np.argmax(work)), 512)
        if work[py, px] <= 0.5:
            break
        if k_i % 2 == 0:
            bw, bh = rng.randint(24, 52), rng.randint(24, 52)
        else:
            bw, bh = rng.randint(12, 26), rng.randint(22, 48)
        nb = _clamp_box(px * 2 + 1, py * 2 + 1, bw, bh, 1024, 1024)
        npair = make_crop_pair(ret_bgr_phot, ref_aligned, nb)
        if npair is not None:
            results.append((npair[0], npair[1], npair[2], 0, sku, tag))
        cv2.circle(work, (px, py), 22, 0.0, -1)
    return results


def build_and_cache_dataset(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    torch.set_num_threads(4)
    print("[DATA] Loading DINOv2 backbone in main process (4 CPU workers for OpenCV alignment)...", flush=True)
    backbone = load_dinov2_backbone(device)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    out_f_ref: List[torch.Tensor] = []
    out_f_ret: List[torch.Tensor] = []
    out_masks: List[torch.Tensor] = []
    out_labels: List[int] = []
    out_vases: List[str] = []
    out_sources: List[str] = []
    pending: List[Dict[str, Any]] = []
    BATCH_SZ = 32

    def enqueue(ref_c, ret_c, cmask, lbl, vase_id, src):
        pending.append({
            "ref_crop": ref_c, "ret_crop": ret_c, "cand_mask": cmask,
            "label": lbl, "vase_id": vase_id, "source": src,
        })
        if len(pending) >= BATCH_SZ:
            flush_crop_batch(
                pending, backbone, tf, device,
                out_f_ref, out_f_ret, out_masks, out_labels, out_vases, out_sources
            )

    pos_cnt = 0
    neg_sc_cnt = 0
    real_intact_cnt = 0
    synth_sliver_cnt = 0

    scenarios = ["D1", "D2", "D3", "D4"]
    with ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as ex:
        # PART 1: Parallel D1-D4 Extraction (ZERO D5!)
        for sc_idx, sc in enumerate(scenarios):
            gt_path = os.path.join(BENCHMARK_ROOT, f"ground_truth_{sc}.json")
            records = json.load(open(gt_path, "r", encoding="utf-8"))
            assert all("D5" not in r["image_path"] for r in records), "D5 holdout violation!"
            print(f"[DATA] Extracting {sc} ({len(records)} images) across 4 workers...", flush=True)
            tasks = [(sc, idx, rec, 10000 + sc_idx * 1000 + idx) for idx, rec in enumerate(records)]
            for done_i, items in enumerate(ex.map(_worker_process_benchmark_item, tasks, chunksize=8), 1):
                for ref_c, ret_c, cm, lbl, vid, src in items:
                    enqueue(ref_c, ret_c, cm, lbl, vid, src)
                    if lbl > 0:
                        pos_cnt += 1
                    else:
                        neg_sc_cnt += 1
                if done_i % 228 == 0:
                    print(f"  [{sc}] {done_i}/{len(records)} | pos={pos_cnt}, sc_neg={neg_sc_cnt} ({time.time()-t0:.1f}s)", flush=True)

        # PART 2: Real Intact Captures (intact_30_benchmark minus holdouts + cce7ffe0)
        intact_items: List[Tuple[str, str, str, str, int]] = []
        meta_path = os.path.join(INTACT_DIR, "intact_30_metadata.json")
        meta_list = json.load(open(meta_path, "r", encoding="utf-8"))
        for i_m, entry in enumerate(meta_list):
            fn = entry["filename"]
            if fn in FORBIDDEN_INTACT_FILES:
                continue
            fp = os.path.join(INTACT_DIR, fn)
            if os.path.exists(fp):
                intact_items.append((fp, entry["sku"], entry["view"], f"intact30:{fn}", 50000 + i_m))

        cce_dir = os.path.join(UPLOADS_DIR, "cce7ffe0")
        assert "cce7ffe0" not in FORBIDDEN_UPLOAD_SESSIONS
        for i_c, v_name in enumerate(["front", "back", "left", "right"]):
            fp = os.path.join(cce_dir, f"customer_{v_name}_processed.png")
            if os.path.exists(fp):
                intact_items.append((fp, "B22", v_name, f"cce7ffe0:{v_name}", 55000 + i_c))

        print(f"[DATA] Extracting real intact hard negatives from {len(intact_items)} images...", flush=True)
        for items in ex.map(_worker_process_intact_item, intact_items, chunksize=2):
            for ref_c, ret_c, cm, lbl, vid, src in items:
                enqueue(ref_c, ret_c, cm, lbl, vid, src)
                real_intact_cnt += 1

    # PART 3: Fast Post-Alignment Residual Handheld Parallax + Grazing-Edge / RemBG Slivers
    # Across 19 D1-D4 vases ONLY (excludes B22)
    d1_vases = sorted({r["vase_id"] for r in json.load(open(os.path.join(BENCHMARK_ROOT, "ground_truth_D1.json"), "r", encoding="utf-8"))})
    print(f"[DATA] Generating post-alignment grazing-edge slivers across {len(d1_vases)} vases...", flush=True)
    for vase_id in d1_vases:
        for slot in ["01_front", "02_back"]:
            pp = os.path.join(PROFILES_DIR, f"{vase_id}_{slot}_profile.pt")
            if not os.path.exists(pp):
                continue
            prof = torch.load(pp, map_location="cpu", weights_only=False)
            ref_bgr_orig = prof["reference_bgr"]
            ref_fg_orig = prof["fg_mask"]
            h_p, w_p = ref_bgr_orig.shape[:2]
            ys_f, _ = np.where(ref_fg_orig > 0)
            if len(ys_f) < 500:
                continue
            y_top_p, y_bot_p = float(ys_f.min()), float(ys_f.max())
            h_vp = max(20.0, y_bot_p - y_top_p)

            for var_i in range(8):
                # Post-alignment residual tilt/shift parallax + photometric jitter
                ang = random.uniform(-1.5, 1.5)
                tx = random.uniform(-4.5, 4.5)
                ty = random.uniform(-3.5, 3.5)
                sx = random.uniform(0.985, 1.015)
                sy = random.uniform(0.985, 1.015)
                M_res = cv2.getRotationMatrix2D((w_p / 2.0, h_p / 2.0), ang, 1.0)
                M_res[0, 0] *= sx
                M_res[1, 1] *= sy
                M_res[0, 2] += tx
                M_res[1, 2] += ty

                tilted_bgr = cv2.warpAffine(ref_bgr_orig, M_res, (w_p, h_p), borderValue=(255, 255, 255)).astype(np.float32)
                tilted_fg = cv2.warpAffine(ref_fg_orig, M_res, (w_p, h_p), flags=cv2.INTER_NEAREST, borderValue=0)

                gain_all = random.uniform(0.94, 1.06)
                tilted_bgr[..., 0] *= gain_all * random.uniform(0.97, 1.03)
                tilted_bgr[..., 1] *= gain_all
                tilted_bgr[..., 2] *= gain_all * random.uniform(0.97, 1.03)
                tilted_bgr = np.clip(tilted_bgr, 0.0, 255.0).astype(np.uint8)
                tilted_bgr[tilted_fg == 0] = [255, 255, 255]

                side_lr = var_i % 2
                yn_pick = random.uniform(0.20, 0.80)
                ry_s = int(np.clip(y_top_p + yn_pick * h_vp, 80, h_p - 80))
                row_x = np.where(tilted_fg[ry_s] > 0)[0]
                if len(row_x) < 40:
                    continue
                sw_s = random.randint(6, 14)
                sh_s = random.randint(20, 55)
                inset = random.randint(5, 14)
                cx_s = (int(row_x[0]) + inset + sw_s // 2) if side_lr == 0 else (int(row_x[-1]) - inset - sw_s // 2)

                sliver_box = _clamp_box(cx_s, ry_s, sw_s, sh_s, w_p, h_p)
                sx0, sy0, sw0, sh0 = sliver_box
                if tilted_fg[sy0:sy0 + sh0, sx0:sx0 + sw0].max() == 0:
                    continue

                sliver_mask = np.zeros((sh0, sw0), dtype=np.float32)
                cv2.ellipse(
                    sliver_mask,
                    (sw0 // 2, sh0 // 2),
                    (max(2, sw0 // 2 - 1), max(4, sh0 // 2 - 2)),
                    random.uniform(-8.0, 8.0), 0, 360, 1.0, -1,
                )
                sliver_mask = cv2.GaussianBlur(sliver_mask, (0, 0), sigmaX=random.uniform(0.8, 1.3), sigmaY=random.uniform(0.8, 1.3))
                sliver_mask *= (tilted_fg[sy0:sy0 + sh0, sx0:sx0 + sw0] > 0).astype(np.float32)

                grey_val = random.uniform(115.0, 165.0)
                grey_col = np.array([
                    grey_val + random.uniform(-6, 6),
                    grey_val + random.uniform(-4, 4),
                    grey_val + random.uniform(-6, 6),
                ], dtype=np.float32)
                roi_patch = tilted_bgr[sy0:sy0 + sh0, sx0:sx0 + sw0].astype(np.float32)
                blend_alpha = sliver_mask[..., None] * random.uniform(0.55, 0.90)
                tilted_bgr[sy0:sy0 + sh0, sx0:sx0 + sw0] = np.clip(
                    roi_patch * (1.0 - blend_alpha) + grey_col[None, None, :] * blend_alpha, 0.0, 255.0
                ).astype(np.uint8)

                npair = make_crop_pair(tilted_bgr, ref_bgr_orig, sliver_box)
                if npair is not None:
                    enqueue(npair[0], npair[1], npair[2], 0, vase_id, "synth_grazing_sliver")
                    synth_sliver_cnt += 1

    flush_crop_batch(
        pending, backbone, tf, device,
        out_f_ref, out_f_ret, out_masks, out_labels, out_vases, out_sources
    )

    f_ref_all = torch.stack(out_f_ref, dim=0)
    f_ret_all = torch.stack(out_f_ret, dim=0)
    masks_all = torch.stack(out_masks, dim=0)
    labels_all = torch.tensor(out_labels, dtype=torch.long)

    print(
        f"[DATA] Extraction complete in {time.time() - t0:.1f}s! Total={len(labels_all)} | "
        f"pos={pos_cnt}, sc_neg={neg_sc_cnt}, real_intact={real_intact_cnt}, synth_sliver={synth_sliver_cnt}"
    )
    print(f"[DATA] Class distribution: { {CLASS_NAMES[i]: int((labels_all == i).sum()) for i in range(4)} }")

    payload = {
        "f_ref": f_ref_all,
        "f_ret": f_ret_all,
        "cand_mask": masks_all,
        "labels": labels_all,
        "vase_ids": out_vases,
        "sources": out_sources,
    }
    torch.save(payload, DATASET_CACHE_PATH)
    print(f"[DATA] Cached dataset to: {DATASET_CACHE_PATH}")
    return payload


class PairwiseFeatureDataset(Dataset):
    def __init__(
        self,
        f_ref: torch.Tensor,
        f_ret: torch.Tensor,
        cand_mask: torch.Tensor,
        labels: torch.Tensor,
        augment: bool = False,
    ):
        self.f_ref = f_ref
        self.f_ret = f_ret
        self.cand_mask = cand_mask
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        xr = self.f_ref[idx].float()
        xt = self.f_ret[idx].float()
        m = self.cand_mask[idx].float()
        y = self.labels[idx]
        if self.augment:
            if random.random() < 0.5:
                xr = torch.flip(xr, dims=[1])
                xt = torch.flip(xt, dims=[1])
                m = torch.flip(m, dims=[2])
            if random.random() < 0.5:
                xr = torch.flip(xr, dims=[0])
                xt = torch.flip(xt, dims=[0])
                m = torch.flip(m, dims=[1])
            if random.random() < 0.5:
                xr = F.normalize(xr + torch.randn_like(xr) * 0.015, dim=-1, eps=1e-6)
                xt = F.normalize(xt + torch.randn_like(xt) * 0.015, dim=-1, eps=1e-6)
        return xr, xt, m, y


def assign_balanced_vase_folds(vase_ids: List[str], n_folds: int = 5) -> np.ndarray:
    """Assign each unique vase_id to a fold via count-balanced greedy assignment (strict group disjointness)."""
    counts: Dict[str, int] = {}
    for v in vase_ids:
        counts[v] = counts.get(v, 0) + 1
    sorted_vases = sorted(counts.keys(), key=lambda v: counts[v], reverse=True)
    fold_totals = [0] * n_folds
    vase_to_fold: Dict[str, int] = {}
    for v in sorted_vases:
        f_best = int(np.argmin(fold_totals))
        vase_to_fold[v] = f_best
        fold_totals[f_best] += counts[v]
    return np.array([vase_to_fold[v] for v in vase_ids], dtype=np.int64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    cm = np.zeros((4, 4), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    per_class = {}
    f1s = []
    for c in range(4):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-8, prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[CLASS_NAMES[c]] = {
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn,
        }
    norm_total = int(cm[0, :].sum())
    norm_spec = float(cm[0, 0]) / max(1, norm_total)
    return {
        "cm": cm.tolist(),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "accuracy": round(float(np.trace(cm)) / max(1, int(cm.sum())) * 100.0, 2),
        "normal_specificity": round(norm_spec * 100.0, 2),
        "per_class": per_class,
    }


def train_one_split(
    f_ref: torch.Tensor,
    f_ret: torch.Tensor,
    cand_mask: torch.Tensor,
    labels: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: Optional[np.ndarray],
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.5e-3,
):
    train_ds = PairwiseFeatureDataset(
        f_ref[train_idx], f_ret[train_idx], cand_mask[train_idx], labels[train_idx], augment=True
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    val_loader = None
    if val_idx is not None and len(val_idx) > 0:
        val_ds = PairwiseFeatureDataset(
            f_ref[val_idx], f_ret[val_idx], cand_mask[val_idx], labels[val_idx], augment=False
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SpatialPairwiseVerifier(in_features=384, proj_dim=64, num_classes=4, dropout=0.20).to(device)
    cls_weights = torch.tensor([1.15, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    best_score = -1.0
    best_epoch = epochs
    best_state = None
    best_preds = None

    for ep in range(1, epochs + 1):
        model.train()
        for xr, xt, m, y in train_loader:
            xr, xt, m, y = xr.to(device), xt.to(device), m.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(xr, xt, m)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if val_loader is not None:
            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for xr, xt, m, y in val_loader:
                    xr, xt, m = xr.to(device), xt.to(device), m.to(device)
                    logits = model(xr, xt, m)
                    vp.append(logits.argmax(dim=-1).cpu().numpy())
                    vt.append(y.numpy())
            y_pred_ep = np.concatenate(vp)
            y_true_ep = np.concatenate(vt)
            met = compute_metrics(y_true_ep, y_pred_ep)
            sel_score = met["macro_f1"] + 0.15 * (met["normal_specificity"] / 100.0)
            if sel_score > best_score:
                best_score = sel_score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_preds = y_pred_ep

    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
        return model, best_epoch, best_preds
    return model, epochs, None


def run_training(rebuild: bool = False):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if (not rebuild) and os.path.exists(DATASET_CACHE_PATH):
        print(f"[DATA] Loading cached dataset from: {DATASET_CACHE_PATH}")
        data = torch.load(DATASET_CACHE_PATH, map_location="cpu", weights_only=False)
    else:
        data = build_and_cache_dataset(device)

    f_ref = data["f_ref"]
    f_ret = data["f_ret"]
    cand_mask = data["cand_mask"]
    labels = data["labels"]
    vase_ids = data["vase_ids"]
    sources = data["sources"]

    # Double check holdout purity
    assert all("D5" not in s for s in sources), "Holdout check failed: D5 found in sources!"
    assert all(not any(f in s for f in FORBIDDEN_INTACT_FILES) for s in sources), "Holdout check failed: forbidden intact file!"
    assert all(not any(u in s for u in FORBIDDEN_UPLOAD_SESSIONS) for s in sources), "Holdout check failed: forbidden upload session!"

    folds = assign_balanced_vase_folds(vase_ids, n_folds=5)
    n_total = len(labels)
    oof_preds = np.zeros(n_total, dtype=np.int64)
    oof_true = labels.numpy()
    best_epochs: List[int] = []

    print("\n=== PHASE A: Strict 5-Fold Unseen-Vase GroupKFold CV ===")
    for fold_id in range(5):
        val_idx = np.where(folds == fold_id)[0]
        train_idx = np.where(folds != fold_id)[0]
        val_vases = sorted({vase_ids[i] for i in val_idx})
        train_vases = sorted({vase_ids[i] for i in train_idx})
        assert set(val_vases).isdisjoint(set(train_vases)), "Vase leakage detected!"

        _, best_ep, pred_val = train_one_split(
            f_ref, f_ret, cand_mask, labels, train_idx, val_idx, device, epochs=35, batch_size=64, lr=1.5e-3
        )
        oof_preds[val_idx] = pred_val
        best_epochs.append(best_ep)
        fm = compute_metrics(oof_true[val_idx], pred_val)
        print(
            f"  Fold {fold_id+1}/5 (val_vases={val_vases}, n={len(val_idx)}): "
            f"best_ep={best_ep:2d} | MacroF1={fm['macro_f1']:.4f} | Acc={fm['accuracy']:.2f}% | "
            f"NormalSpec={fm['normal_specificity']:.2f}% | "
            f"F1s=[N:{fm['per_class']['Normal']['f1']:.3f}, Ck:{fm['per_class']['Crack']['f1']:.3f}, "
            f"Ch:{fm['per_class']['Chip']['f1']:.3f}, St:{fm['per_class']['Stain']['f1']:.3f}]"
        )

    oof_metrics = compute_metrics(oof_true, oof_preds)
    print("\n=== OUT-OF-FOLD (ALL UNSEEN VASES) SUMMARY ===")
    print(f"  OOF Macro-F1          : {oof_metrics['macro_f1']:.4f}")
    print(f"  OOF Accuracy          : {oof_metrics['accuracy']:.2f}%")
    print(f"  OOF Normal Specificity: {oof_metrics['normal_specificity']:.2f}%")
    print("  OOF Per-Class Metrics :")
    for cname, cm_d in oof_metrics["per_class"].items():
        print(
            f"    {cname:7s}: P={cm_d['precision']:6.2f}% | R={cm_d['recall']:6.2f}% | F1={cm_d['f1']:.4f} "
            f"(TP={cm_d['tp']}, FP={cm_d['fp']}, FN={cm_d['fn']})"
        )
    print("  OOF Confusion Matrix (rows=True [N,Ck,Ch,St], cols=Pred [N,Ck,Ch,St]):")
    for r_idx, row in enumerate(oof_metrics["cm"]):
        print(f"    {CLASS_NAMES[r_idx]:7s}: {row}")

    # Check source-specific Normal Specificity (especially real intact + synthetic slivers)
    src_arr = np.array(sources)
    for src_prefix in ["intact30:", "cce7ffe0:", "synth_grazing_sliver", "_neg_lat", "_neg_peak"]:
        m_src = (oof_true == 0) & np.array([src_prefix in s for s in src_arr])
        if np.any(m_src):
            sp_src = float(np.mean(oof_preds[m_src] == 0)) * 100.0
            print(f"  OOF Class-0 Specificity [{src_prefix:20s}]: {sp_src:6.2f}% ({int((oof_preds[m_src]==0).sum())}/{int(m_src.sum())})")

    opt_epochs = int(np.clip(round(float(np.median(best_epochs))), 24, 35))
    print(f"\n=== PHASE B: Training Final Checkpoint on All Non-Holdout Data (epochs={opt_epochs}) ===")
    all_idx = np.arange(n_total)
    final_model, _, _ = train_one_split(
        f_ref, f_ret, cand_mask, labels, all_idx, None, device, epochs=opt_epochs, batch_size=64, lr=1.5e-3
    )
    os.makedirs(os.path.dirname(OUT_MODEL_PATH), exist_ok=True)
    meta = {
        "n_samples": int(n_total),
        "n_vases": len(set(vase_ids)),
        "opt_epochs": opt_epochs,
        "best_epochs_per_fold": best_epochs,
        "oof_metrics": oof_metrics,
        "params": final_model.count_parameters(),
    }
    final_model.save_weights(OUT_MODEL_PATH, meta=meta)
    print(f"[SAVED] Final SpatialPairwiseVerifier ({meta['params']} params) -> {OUT_MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild spatial_pairwise_dataset.pt")
    args = parser.parse_args()
    run_training(rebuild=args.rebuild)
