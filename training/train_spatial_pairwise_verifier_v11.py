"""
training/train_spatial_pairwise_verifier_v11.py
==============================================
Upgrades SpatialPairwiseVerifier to V11:
  - 16x16x384 DINOv2 grids from 224x224 crops (side in [96, 288])
  - Hard Topological Bijection map B(p) = I[T^-1(T(p)) = p] (radius=3) + Dilated Conv2d residual block
  - On-Policy P2 Hard-Negative Mining (exact D1-D4 P2 contours + Real Intact + Grazing Slivers + 3D Cylindrical Illumination Ramps)
  - Strict 5-Fold Unseen-Vase GroupKFold CV + Leak-Free Split Conformal Calibration
  - Zero-Touch Holdout Purity: excludes D5, intact_11_B14_left.png, intact_21_B2_front_raw.jpg,
    and upload sessions {391b5fd1, e5a41425, 45144e17, 01d95c31, d5fb7b1b}.
"""

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TORCH_HOME", r"E:\Ceramic_Defect_Benchmark\cache\torch")
os.environ.setdefault("HF_HOME", r"E:\Ceramic_Defect_Benchmark\cache\huggingface")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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

from core.classifier import CLASS_NAMES, SpatialPairwiseVerifier
from core.pipeline import ReferencePipeline, resolve_profile_id
from training.train_spatial_pairwise_verifier import (
    FORBIDDEN_INTACT_FILES,
    FORBIDDEN_UPLOAD_SESSIONS,
    INTACT_DIR,
    PROFILES_DIR,
    UPLOADS_DIR,
    align_pair_like_pipeline,
    assign_balanced_vase_folds,
    compute_metrics,
    load_dinov2_backbone,
    set_seed,
    standardize_image_with_bbox,
)

DATASET_CACHE_PATH = r"E:\Ceramic_Defect_Benchmark\cache\spatial_pairwise_dataset_v11_16x16.pt"
OUT_MODEL_PATH = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier.pt")
BACKUP_MODEL_PATH = os.path.join(BASE_DIR, "models", "spatial_pairwise_verifier_v7_8x8_backup.pt")
FOLDS_DIR = os.path.join(BASE_DIR, "models", "v11_folds")

_W_PROF_CACHE: Dict[str, Optional[Dict[str, Any]]] = {}


def _w_init():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    s = 1042 + (os.getpid() % 997)
    random.seed(s)
    np.random.seed(s)


def _w_get_prof(pid: str) -> Optional[Dict[str, Any]]:
    if len(_W_PROF_CACHE) > 4:
        _W_PROF_CACHE.clear()
        gc.collect()
    if pid not in _W_PROF_CACHE:
        pp = os.path.join(PROFILES_DIR, f"{pid}_profile.pt")
        _W_PROF_CACHE[pid] = torch.load(pp, map_location="cpu", weights_only=False) if os.path.exists(pp) else None
    return _W_PROF_CACHE[pid]


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    return inter / max(float(w1 * h1 + w2 * h2 - inter), 1e-6)


def _bbox_gap(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    dx = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
    dy = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
    return float(np.hypot(dx, dy))


def _clamp_box(cx: int, cy: int, bw: int, bh: int, w_img: int = 1024, h_img: int = 1024) -> Tuple[int, int, int, int]:
    x = int(np.clip(cx - bw // 2, 0, max(0, w_img - bw)))
    y = int(np.clip(cy - bh // 2, 0, max(0, h_img - bh)))
    return (x, y, bw, bh)


def make_crop_pair_v11(
    ret_bgr_phot: np.ndarray,
    ref_aligned: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Matches ReferencePipeline._extract_hires_pairwise_context at G=16 (224x224, side in [96, 288])."""
    h_img, w_img = ret_bgr_phot.shape[:2]
    x, y, w, h = [int(v) for v in bbox]
    cx, cy = x + w / 2.0, y + h / 2.0
    side = int(np.clip(round(max(w, h) * 2.5), 96, 288))
    half = side // 2
    x1 = max(0, min(w_img - side, int(round(cx)) - half)) if w_img >= side else 0
    y1 = max(0, min(h_img - side, int(round(cy)) - half)) if h_img >= side else 0
    x2 = min(w_img, x1 + side)
    y2 = min(h_img, y1 + side)
    cw, ch = x2 - x1, y2 - y1
    if cw < 16 or ch < 16:
        return None

    ret_crop = cv2.cvtColor(cv2.resize(ret_bgr_phot[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    ref_crop = cv2.cvtColor(cv2.resize(ref_aligned[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    tx1 = max(0, min(15, int((x - x1) * 16.0 / float(cw))))
    tx2 = max(tx1, min(15, int((x + w - x1) * 16.0 / float(cw))))
    ty1 = max(0, min(15, int((y - y1) * 16.0 / float(ch))))
    ty2 = max(ty1, min(15, int((y + h - y1) * 16.0 / float(ch))))

    cand_mask = np.zeros((1, 16, 16), dtype=np.float32)
    cand_mask[0, ty1:ty2 + 1, tx1:tx2 + 1] = 1.0
    return ref_crop, ret_crop, cand_mask


def compute_lab_k3_1024(
    ret_bgr_phot: np.ndarray,
    ref_aligned: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute full 1024x1024 K=3 CIELab minimum distance and Sobel residual inside valid_mask."""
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
    mp = cv2.dilate(
        cv2.magnitude(cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3)),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    d_sob = np.maximum(0.0, mr - mp)
    d_sob[~valid_mask] = 0.0
    return dE_k3, d_sob


def _extract_p2_contours(dE_k3: np.ndarray, valid_mask: np.ndarray) -> List[Dict[str, Any]]:
    cfar_p95 = float(np.percentile(dE_k3[valid_mask], 75)) if int(np.count_nonzero(valid_mask)) >= 500 else 10.0
    tau_k3 = float(max(14.0, 1.8 * cfar_p95))
    mask_k3 = (dE_k3 >= tau_k3) & valid_mask
    closed = cv2.morphologyEx((mask_k3.astype(np.uint8) * 255), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in cnts:
        a = float(cv2.contourArea(cnt))
        x, y, w, h = cv2.boundingRect(cnt)
        if a >= 12.0 and min(w, h) >= 4 and max(w, h) >= 8 and a < 60000:
            p90 = float(np.percentile(dE_k3[y:y + h, x:x + w], 90))
            out.append({
                "bbox": (int(x), int(y), int(w), int(h)),
                "area": a,
                "p90": p90,
            })
    return out


def _w_process_benchmark_v11(args: Tuple[str, int, Dict[str, Any], int]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]]:
    sc, idx, rec, seed_i = args
    rng = random.Random(seed_i)
    vase_id = rec["vase_id"]
    view_name = rec["view_name"]
    pid = f"{vase_id}_{view_name}"
    prof = _w_get_prof(pid)
    if prof is None:
        return []

    try:
        ret_bgr, ret_fg, mapped_bbox = standardize_image_with_bbox(rec["image_path"], rec["bbox_xywh"])
        if mapped_bbox is None:
            return []

        ret_bgr_phot, ref_aligned, common_vase, valid_mask = align_pair_like_pipeline(ret_bgr, ret_fg, prof)
        results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]] = []
        cls_map = {"crack": 1, "chip": 2, "stain": 3}
        gt_cls = cls_map[rec["defect_type"]]

        # 1. Exact GT positive
        pair = make_crop_pair_v11(ret_bgr_phot, ref_aligned, mapped_bbox)
        if pair is not None:
            results.append((pair[0], pair[1], pair[2], gt_cls, vase_id, f"{sc}_pos_gt"))

        dE_k3, d_sob = compute_lab_k3_1024(ret_bgr_phot, ref_aligned, valid_mask)
        p2_list = _extract_p2_contours(dE_k3, valid_mask)

        # 2. On-policy P2 positive (matching GT but imperfectly framed -> reduces localization shift)
        pos_p2_cands = []
        neg_p2_cands = []
        for c in p2_list:
            cb = c["bbox"]
            iou = _bbox_iou(cb, mapped_bbox)
            gap = _bbox_gap(cb, mapped_bbox)
            if iou >= 0.05 or gap <= 20.0:
                if iou < 0.70:
                    pos_p2_cands.append((iou, c))
            elif iou == 0.0 and gap >= 32.0:
                max_d = max(cb[2], cb[3])
                score = c["p90"] * math.log1p(c["area"])
                neg_p2_cands.append(((1 if max_d >= 90 else 0, score), c))

        if pos_p2_cands:
            pos_p2_cands.sort(key=lambda t: t[0], reverse=True)
            best_pos_b = pos_p2_cands[0][1]["bbox"]
            ppair = make_crop_pair_v11(ret_bgr_phot, ref_aligned, best_pos_b)
            if ppair is not None:
                results.append((ppair[0], ppair[1], ppair[2], gt_cls, vase_id, f"{sc}_pos_p2"))

        # 3. On-policy P2 hard negatives (especially large illumination bands & tilt boundaries on D2/D3/D4)
        neg_cap = 2 if sc in ("D2", "D3", "D4") else 1
        neg_p2_cands.sort(key=lambda t: t[0], reverse=True)
        n_neg_added = 0
        for _, nc in neg_p2_cands:
            npair = make_crop_pair_v11(ret_bgr_phot, ref_aligned, nc["bbox"])
            if npair is not None:
                results.append((npair[0], npair[1], npair[2], 0, vase_id, f"{sc}_neg_p2_onpolicy"))
                n_neg_added += 1
                if n_neg_added >= neg_cap:
                    break

        if n_neg_added == 0 and sc in ("D2", "D3", "D4"):
            mx, my, mw, mh = mapped_bbox
            excl = np.zeros((1024, 1024), dtype=np.uint8)
            excl[max(0, my - 48):min(1024, my + mh + 48), max(0, mx - 48):min(1024, mx + mw + 48)] = 255
            search_m = valid_mask & (excl == 0)
            if int(np.count_nonzero(search_m)) >= 200:
                score_m = (0.6 * dE_k3 + 0.12 * d_sob) * search_m.astype(np.float32)
                py, px = divmod(int(np.argmax(score_m)), 1024)
                if score_m[py, px] > 2.0:
                    nb = _clamp_box(px, py, rng.randint(32, 64), rng.randint(36, 72), 1024, 1024)
                    npair = make_crop_pair_v11(ret_bgr_phot, ref_aligned, nb)
                    if npair is not None:
                        results.append((npair[0], npair[1], npair[2], 0, vase_id, f"{sc}_neg_fallback"))
        return results
    finally:
        gc.collect()


def _w_process_intact_v11(args: Tuple[str, str, str, str, int]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]]:
    fp, sku, view_n, tag, seed_i = args
    rng = random.Random(seed_i)
    pid = resolve_profile_id(sku, view_n, PROFILES_DIR)
    if pid is None:
        return []
    prof = _w_get_prof(pid)
    if prof is None:
        return []

    try:
        ret_bgr, ret_fg, _ = standardize_image_with_bbox(fp, None)
        ret_bgr_phot, ref_aligned, common_vase, valid_mask = align_pair_like_pipeline(ret_bgr, ret_fg, prof)
        dE_k3, d_sob = compute_lab_k3_1024(ret_bgr_phot, ref_aligned, valid_mask)
        p2_list = _extract_p2_contours(dE_k3, valid_mask)
        p2_list.sort(key=lambda c: c["p90"] * math.log1p(c["area"]), reverse=True)

        results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, str]] = []
        used_boxes: List[Tuple[int, int, int, int]] = []
        for c in p2_list[:8]:
            cb = c["bbox"]
            npair = make_crop_pair_v11(ret_bgr_phot, ref_aligned, cb)
            if npair is not None:
                results.append((npair[0], npair[1], npair[2], 0, sku, tag))
                used_boxes.append(cb)

        # Fallback to residual peak spots up to 8 total per intact image
        if len(results) < 8:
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
            work = ((dE_k3 + 0.08 * d_sob) * search_intact.astype(np.float32)).copy()
            for ux, uy, uw, uh in used_boxes:
                cv2.rectangle(work, (max(0, ux - 16), max(0, uy - 16)), (min(1023, ux + uw + 16), min(1023, uy + uh + 16)), 0.0, -1)
            while len(results) < 8:
                py, px = divmod(int(np.argmax(work)), 1024)
                if work[py, px] <= 0.5:
                    break
                bw = rng.randint(20, 56) if len(results) % 2 == 0 else rng.randint(14, 30)
                bh = rng.randint(20, 56) if len(results) % 2 == 0 else rng.randint(24, 52)
                nb = _clamp_box(px, py, bw, bh, 1024, 1024)
                npair = make_crop_pair_v11(ret_bgr_phot, ref_aligned, nb)
                if npair is not None:
                    results.append((npair[0], npair[1], npair[2], 0, sku, tag))
                cv2.circle(work, (px, py), 40, 0.0, -1)
        return results
    finally:
        gc.collect()


def build_and_cache_v11_dataset(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    torch.set_num_threads(4)
    os.makedirs(os.path.dirname(DATASET_CACHE_PATH), exist_ok=True)
    print("[DATA V11] Loading DINOv2 backbone for 224x224 (16x16) encoding...", flush=True)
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
    BATCH_SZ = 8  # 8 pairs = 16 crops of 224x224

    def flush_pending():
        if not pending:
            return
        t_ref = [tf(it["ref_crop"]) for it in pending]
        t_ret = [tf(it["ret_crop"]) for it in pending]
        batch = torch.stack(t_ref + t_ret, dim=0).to(device)
        with torch.no_grad():
            feats = backbone.get_intermediate_layers(batch, n=1)[0]  # (2N, 256, 384)
            feats = F.normalize(feats, dim=-1, eps=1e-6).cpu().half()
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

    def enqueue(ref_c, ret_c, cm, lbl, vase_id, src):
        pending.append({"ref_crop": ref_c, "ret_crop": ret_c, "cand_mask": cm, "label": lbl, "vase_id": vase_id, "source": src})
        if len(pending) >= BATCH_SZ:
            flush_pending()

    src_counts: Dict[str, int] = {}
    scenarios = ["D1", "D2", "D3", "D4"]
    with ProcessPoolExecutor(max_workers=3, initializer=_w_init) as ex:
        # PART 1: D1-D4 On-Policy P2 + GT extraction (ZERO D5!)
        for sc_idx, sc in enumerate(scenarios):
            gt_path = os.path.join(BENCHMARK_ROOT, f"ground_truth_{sc}.json")
            with open(gt_path, "r", encoding="utf-8") as gf:
                records = json.load(gf)
            assert all("D5" not in r["image_path"] for r in records), "D5 holdout violation!"
            print(f"[DATA V11] Processing {sc} ({len(records)} images) on 3 workers...", flush=True)
            tasks = [(sc, idx, rec, 20000 + sc_idx * 1000 + idx) for idx, rec in enumerate(records)]
            for done_i, items in enumerate(ex.map(_w_process_benchmark_v11, tasks, chunksize=4), 1):
                for ref_c, ret_c, cm, lbl, vid, src in items:
                    enqueue(ref_c, ret_c, cm, lbl, vid, src)
                    src_counts[src] = src_counts.get(src, 0) + 1
                if done_i % 152 == 0 or done_i == len(records):
                    print(f"  [{sc}] {done_i}/{len(records)} | total={len(out_labels)+len(pending)} ({time.time()-t0:.1f}s)", flush=True)

        # PART 2: Real intact captures (minus holdouts)
        intact_items: List[Tuple[str, str, str, str, int]] = []
        with open(os.path.join(INTACT_DIR, "intact_30_metadata.json"), "r", encoding="utf-8") as mf:
            meta_list = json.load(mf)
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

        print(f"[DATA V11] Extracting intact negatives from {len(intact_items)} images...", flush=True)
        for items in ex.map(_w_process_intact_v11, intact_items, chunksize=2):
            for ref_c, ret_c, cm, lbl, vid, src in items:
                enqueue(ref_c, ret_c, cm, lbl, vid, src)
                src_counts[src] = src_counts.get(src, 0) + 1

    # PART 3: Synthetic physical negatives across 19 D1-D4 vases (grazing slivers + 3D cylindrical illumination ramps)
    with open(os.path.join(BENCHMARK_ROOT, "ground_truth_D1.json"), "r", encoding="utf-8") as df:
        d1_vases = sorted({r["vase_id"] for r in json.load(df)})
    print(f"[DATA V11] Generating grazing slivers + cylindrical flank ramps across {len(d1_vases)} vases...", flush=True)
    for vase_id in d1_vases:
        for slot in ["01_front", "02_back"]:
            pp = os.path.join(PROFILES_DIR, f"{vase_id}_{slot}_profile.pt")
            if not os.path.exists(pp):
                continue
            prof = torch.load(pp, map_location="cpu", weights_only=False)
            ref_bgr_orig = prof["reference_bgr"]
            ref_fg_orig = prof["fg_mask"]
            h_p, w_p = ref_bgr_orig.shape[:2]
            ys_f, xs_f = np.where(ref_fg_orig > 0)
            if len(ys_f) < 500:
                continue
            y_top_p, y_bot_p = float(ys_f.min()), float(ys_f.max())
            h_vp = max(20.0, y_bot_p - y_top_p)
            x_mid_p = 0.5 * (float(xs_f.min()) + float(xs_f.max()))
            half_wp = max(20.0, 0.5 * (float(xs_f.max()) - float(xs_f.min())))

            # 3a. Grazing-edge slivers (6 per view)
            for var_i in range(6):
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

                ry_s = int(np.clip(y_top_p + random.uniform(0.20, 0.80) * h_vp, 80, h_p - 80))
                row_x = np.where(tilted_fg[ry_s] > 0)[0]
                if len(row_x) < 40:
                    continue
                sw_s = random.randint(6, 14)
                sh_s = random.randint(20, 55)
                inset = random.randint(5, 14)
                cx_s = (int(row_x[0]) + inset + sw_s // 2) if (var_i % 2 == 0) else (int(row_x[-1]) - inset - sw_s // 2)
                sliver_box = _clamp_box(cx_s, ry_s, sw_s, sh_s, w_p, h_p)
                sx0, sy0, sw0, sh0 = sliver_box
                if tilted_fg[sy0:sy0 + sh0, sx0:sx0 + sw0].max() == 0:
                    continue

                smask = np.zeros((sh0, sw0), dtype=np.float32)
                cv2.ellipse(smask, (sw0 // 2, sh0 // 2), (max(2, sw0 // 2 - 1), max(4, sh0 // 2 - 2)), random.uniform(-8, 8), 0, 360, 1.0, -1)
                smask = cv2.GaussianBlur(smask, (0, 0), sigmaX=random.uniform(0.8, 1.3), sigmaY=random.uniform(0.8, 1.3))
                smask *= (tilted_fg[sy0:sy0 + sh0, sx0:sx0 + sw0] > 0).astype(np.float32)
                gcol = random.uniform(115.0, 165.0)
                roi_p = tilted_bgr[sy0:sy0 + sh0, sx0:sx0 + sw0].astype(np.float32)
                balph = smask[..., None] * random.uniform(0.55, 0.90)
                tilted_bgr[sy0:sy0 + sh0, sx0:sx0 + sw0] = np.clip(roi_p * (1.0 - balph) + gcol * balph, 0.0, 255.0).astype(np.uint8)
                npair = make_crop_pair_v11(tilted_bgr, ref_bgr_orig, sliver_box)
                if npair is not None:
                    enqueue(npair[0], npair[1], npair[2], 0, vase_id, "synth_grazing_sliver")
                    src_counts["synth_grazing_sliver"] = src_counts.get("synth_grazing_sliver", 0) + 1

            # 3b. Curved 3D cylindrical flank illumination ramps (4 per view, simulating D3 illumination bands)
            xg_1d = ((np.arange(w_p, dtype=np.float32) - x_mid_p) / half_wp)
            yg_1d = ((np.arange(h_p, dtype=np.float32) - y_top_p) / h_vp)
            for ramp_i in range(4):
                side_sign = 1.0 if ramp_i % 2 == 0 else -1.0
                amp = random.uniform(-0.32, -0.16) if random.random() < 0.65 else random.uniform(0.16, 0.30)
                # Smooth cylindrical flank darkening/brightening profile with slight vertical wave
                x_term = np.clip((xg_1d * side_sign - 0.15) / 0.85, 0.0, 1.2) ** 1.8
                y_wave = 0.7 + 0.3 * np.sin(math.pi * np.clip(yg_1d, 0.0, 1.0) + random.uniform(-0.4, 0.4))
                gain_map = 1.0 + amp * (y_wave[:, None] * x_term[None, :])
                ill_bgr = np.clip(ref_bgr_orig.astype(np.float32) * gain_map[..., None], 0.0, 255.0).astype(np.uint8)
                ill_bgr[ref_fg_orig == 0] = [255, 255, 255]

                bw_r = random.randint(80, 190)
                bh_r = random.randint(180, 440)
                cy_r = int(np.clip(y_top_p + random.uniform(0.28, 0.68) * h_vp, bh_r // 2 + 10, h_p - bh_r // 2 - 10))
                row_x = np.where(ref_fg_orig[cy_r] > 0)[0]
                if len(row_x) < 60:
                    continue
                if side_sign < 0:
                    cx_r = int(row_x[0] + 0.18 * (row_x[-1] - row_x[0]))
                else:
                    cx_r = int(row_x[-1] - 0.18 * (row_x[-1] - row_x[0]))
                rbox = _clamp_box(cx_r, cy_r, bw_r, bh_r, w_p, h_p)
                rpair = make_crop_pair_v11(ill_bgr, ref_bgr_orig, rbox)
                if rpair is not None:
                    enqueue(rpair[0], rpair[1], rpair[2], 0, vase_id, "synth_cyl_ramp")
                    src_counts["synth_cyl_ramp"] = src_counts.get("synth_cyl_ramp", 0) + 1

    flush_pending()

    f_ref_all = torch.stack(out_f_ref, dim=0)
    f_ret_all = torch.stack(out_f_ret, dim=0)
    masks_all = torch.stack(out_masks, dim=0)
    labels_all = torch.tensor(out_labels, dtype=torch.long)

    print(f"[DATA V11] Extraction complete in {time.time() - t0:.1f}s! N={len(labels_all)}", flush=True)
    print(f"[DATA V11] Class counts: { {CLASS_NAMES[i]: int((labels_all == i).sum()) for i in range(4)} }", flush=True)

    payload = {
        "f_ref": f_ref_all,
        "f_ret": f_ret_all,
        "cand_mask": masks_all,
        "labels": labels_all,
        "vase_ids": out_vases,
        "sources": out_sources,
    }
    torch.save(payload, DATASET_CACHE_PATH)
    print(f"[DATA V11] Saved 16x16 dataset -> {DATASET_CACHE_PATH}", flush=True)
    return payload


class PairwiseV11Dataset(Dataset):
    def __init__(self, f_ref, f_ret, cand_mask, labels, augment: bool = False):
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


def train_one_split_v11(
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
    train_ds = PairwiseV11Dataset(f_ref[train_idx], f_ret[train_idx], cand_mask[train_idx], labels[train_idx], augment=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    val_loader = None
    if val_idx is not None and len(val_idx) > 0:
        val_ds = PairwiseV11Dataset(f_ref[val_idx], f_ret[val_idx], cand_mask[val_idx], labels[val_idx], augment=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SpatialPairwiseVerifier(
        in_features=384, proj_dim=64, num_classes=4, dropout=0.20,
        grid_size=16, use_bijective_channel=True, use_dilated_block=True,
    ).to(device)
    cls_weights = torch.tensor([1.20, 1.15, 1.0, 1.0], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    best_score = -1.0
    best_epoch = epochs
    best_state = None
    best_probs = None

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
            vp_probs, vt = [], []
            with torch.no_grad():
                for xr, xt, m, y in val_loader:
                    xr, xt, m = xr.to(device), xt.to(device), m.to(device)
                    probs = torch.softmax(model(xr, xt, m), dim=-1).cpu().numpy()
                    vp_probs.append(probs)
                    vt.append(y.numpy())
            probs_ep = np.concatenate(vp_probs, axis=0)
            y_true_ep = np.concatenate(vt)
            y_pred_ep = np.argmax(probs_ep, axis=-1)
            met = compute_metrics(y_true_ep, y_pred_ep)
            sel_score = met["macro_f1"] + 0.15 * (met["normal_specificity"] / 100.0)
            if sel_score > best_score:
                best_score = sel_score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_probs = probs_ep

    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
        return model, best_epoch, best_probs
    return model, epochs, None


def compute_conformal_tau(p0_normal: np.ndarray, alpha: float) -> float:
    """Split Conformal threshold tau_alpha such that P(p0 < tau_alpha | Normal) <= alpha."""
    n = len(p0_normal)
    if n < 10:
        return 0.10
    nonconf = 1.0 - np.asarray(p0_normal, dtype=np.float64)
    q_lvl = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    try:
        q_val = float(np.quantile(nonconf, q_lvl, method="higher"))
    except TypeError:
        q_val = float(np.quantile(nonconf, q_lvl, interpolation="higher"))
    return float(1.0 - q_val)


def run_training(rebuild: bool = False):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if (not rebuild) and os.path.exists(DATASET_CACHE_PATH):
        print(f"[DATA V11] Loading cached 16x16 dataset: {DATASET_CACHE_PATH}", flush=True)
        data = torch.load(DATASET_CACHE_PATH, map_location="cpu", weights_only=False)
    else:
        data = build_and_cache_v11_dataset(device)

    f_ref = data["f_ref"]
    f_ret = data["f_ret"]
    cand_mask = data["cand_mask"]
    labels = data["labels"]
    vase_ids = data["vase_ids"]
    sources = data["sources"]

    # Holdout assertions
    assert all("D5" not in s for s in sources), "Holdout failed: D5 found!"
    assert all(not any(f in s for f in FORBIDDEN_INTACT_FILES) for s in sources), "Holdout failed: forbidden intact file!"
    assert all(not any(u in s for u in FORBIDDEN_UPLOAD_SESSIONS) for s in sources), "Holdout failed: forbidden upload session!"

    folds = assign_balanced_vase_folds(vase_ids, n_folds=5)
    vase_to_fold: Dict[str, int] = {}
    for vid, fid in zip(vase_ids, folds.tolist()):
        vase_to_fold[str(vid)] = int(fid)

    n_total = len(labels)
    oof_probs = np.zeros((n_total, 4), dtype=np.float32)
    oof_true = labels.numpy()
    best_epochs: List[int] = []
    fold_models: List[SpatialPairwiseVerifier] = []

    os.makedirs(FOLDS_DIR, exist_ok=True)
    print("\n=== PHASE A: Strict 5-Fold Unseen-Vase GroupKFold CV (V11 16x16 + Bijection) ===", flush=True)
    for fold_id in range(5):
        val_idx = np.where(folds == fold_id)[0]
        train_idx = np.where(folds != fold_id)[0]
        val_vases = sorted({vase_ids[i] for i in val_idx})
        train_vases = sorted({vase_ids[i] for i in train_idx})
        assert set(val_vases).isdisjoint(set(train_vases)), "Vase leakage!"

        f_model, best_ep, val_probs = train_one_split_v11(
            f_ref, f_ret, cand_mask, labels, train_idx, val_idx, device, epochs=35, batch_size=64, lr=1.5e-3
        )
        oof_probs[val_idx] = val_probs
        best_epochs.append(best_ep)
        fold_models.append(f_model)
        pred_val = np.argmax(val_probs, axis=-1)
        fm = compute_metrics(oof_true[val_idx], pred_val)
        print(
            f"  Fold {fold_id}/4 (vases={val_vases}, n={len(val_idx)}): "
            f"ep={best_ep:2d} | MacroF1={fm['macro_f1']:.4f} | Acc={fm['accuracy']:.2f}% | "
            f"NormSpec={fm['normal_specificity']:.2f}% | "
            f"F1=[N:{fm['per_class']['Normal']['f1']:.3f}, Ck:{fm['per_class']['Crack']['f1']:.3f}, "
            f"Ch:{fm['per_class']['Chip']['f1']:.3f}, St:{fm['per_class']['Stain']['f1']:.3f}]",
            flush=True,
        )

    oof_preds = np.argmax(oof_probs, axis=-1)
    oof_metrics = compute_metrics(oof_true, oof_preds)
    print("\n=== V11 UNSEEN-VASE OOF SUMMARY ===", flush=True)
    print(f"  OOF Macro-F1          : {oof_metrics['macro_f1']:.4f}", flush=True)
    print(f"  OOF Accuracy          : {oof_metrics['accuracy']:.2f}%", flush=True)
    print(f"  OOF Normal Specificity: {oof_metrics['normal_specificity']:.2f}%", flush=True)
    for cname, cmd in oof_metrics["per_class"].items():
        print(f"    {cname:7s}: P={cmd['precision']:6.2f}% | R={cmd['recall']:6.2f}% | F1={cmd['f1']:.4f} (TP={cmd['tp']}, FP={cmd['fp']}, FN={cmd['fn']})", flush=True)
    for r_idx, row in enumerate(oof_metrics["cm"]):
        print(f"    CM {CLASS_NAMES[r_idx]:7s}: {row}", flush=True)

    # Source-specific Normal specificity & Class-1..3 source breakdown
    src_arr = np.array(sources)
    for sprefix in ["D1_neg_p2_onpolicy", "D2_neg_p2_onpolicy", "D3_neg_p2_onpolicy", "D4_neg_p2_onpolicy", "intact30:", "cce7ffe0:", "synth_grazing_sliver", "synth_cyl_ramp"]:
        ms = (oof_true == 0) & np.array([sprefix in s for s in src_arr])
        if np.any(ms):
            print(f"  OOF Normal Spec [{sprefix:<20s}]: {float(np.mean(oof_preds[ms]==0))*100.0:6.2f}% ({int((oof_preds[ms]==0).sum())}/{int(ms.sum())})", flush=True)

    # Split Conformal Calibration on OOF Normals
    p0_norm_all = oof_probs[oof_true == 0, 0]
    conformal_taus = {
        str(a): round(compute_conformal_tau(p0_norm_all, a), 5)
        for a in (0.005, 0.01, 0.02)
    }
    raw_tau_005 = compute_conformal_tau(p0_norm_all, 0.005)
    global_conformal_tau = float(np.clip(raw_tau_005, 0.02, 0.15))
    print(f"\n=== SPLIT CONFORMAL QUANTILES (n_norm={len(p0_norm_all)}) ===", flush=True)
    print(f"  raw taus={conformal_taus} -> clipped global tau(alpha=0.005)={global_conformal_tau:.5f}", flush=True)
    for sprefix in ["D2_neg_p2_onpolicy", "D3_neg_p2_onpolicy", "D4_neg_p2_onpolicy", "intact30:", "synth_cyl_ramp"]:
        ms = (oof_true == 0) & np.array([sprefix in s for s in src_arr])
        if np.any(ms):
            pass_fp = int((oof_probs[ms, 0] < global_conformal_tau).sum())
            print(f"  OOF Normal Passing pw0<{global_conformal_tau:.4f} [{sprefix:<20s}]: {pass_fp}/{int(ms.sum())}", flush=True)

    # Save each fold model with leak-free cross-fold Conformal tau (computed strictly from the OTHER 4 folds!)
    fold_taus = {}
    for fold_id, f_model in enumerate(fold_models):
        other_norm_p0 = oof_probs[(folds != fold_id) & (oof_true == 0), 0]
        f_tau = float(np.clip(compute_conformal_tau(other_norm_p0, 0.005), 0.02, 0.15))
        fold_taus[str(fold_id)] = round(f_tau, 5)
        f_model.conformal_tau = f_tau
        f_model.save_weights(
            os.path.join(FOLDS_DIR, f"fold_{fold_id}.pt"),
            meta={"fold_id": fold_id, "conformal_tau": f_tau, "val_vases": sorted({vase_ids[i] for i in np.where(folds == fold_id)[0]})},
        )

    manifest = {
        "vase_to_fold": vase_to_fold,
        "fold_taus": fold_taus,
        "conformal_taus_global": conformal_taus,
        "global_conformal_tau": round(global_conformal_tau, 5),
        "oof_metrics": oof_metrics,
        "best_epochs_per_fold": best_epochs,
        "n_samples": int(n_total),
    }
    with open(os.path.join(FOLDS_DIR, "fold_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    # Backup previous 8x8 production checkpoint safely
    if os.path.exists(OUT_MODEL_PATH) and not os.path.exists(BACKUP_MODEL_PATH):
        shutil.copy2(OUT_MODEL_PATH, BACKUP_MODEL_PATH)
        print(f"[BACKUP] Saved old 8x8 checkpoint -> {BACKUP_MODEL_PATH}", flush=True)

    # Phase B: Final Production Model on All Non-Holdout Data
    opt_epochs = int(np.clip(round(float(np.median(best_epochs))), 24, 35))
    print(f"\n=== PHASE B: Training Final V11 Production Checkpoint (epochs={opt_epochs}) ===", flush=True)
    all_idx = np.arange(n_total)
    final_model, _, _ = train_one_split_v11(
        f_ref, f_ret, cand_mask, labels, all_idx, None, device, epochs=opt_epochs, batch_size=64, lr=1.5e-3
    )
    final_model.conformal_tau = global_conformal_tau
    final_model.save_weights(
        OUT_MODEL_PATH,
        meta={
            "version": "V11_16x16_bij_conformal",
            "n_samples": int(n_total),
            "n_vases": len(set(vase_ids)),
            "opt_epochs": opt_epochs,
            "best_epochs_per_fold": best_epochs,
            "oof_metrics": oof_metrics,
            "conformal_taus": conformal_taus,
            "vase_to_fold": vase_to_fold,
            "params": final_model.count_parameters(),
        },
    )
    print(f"[SAVED] Final V11 SpatialPairwiseVerifier ({final_model.count_parameters()} params, tau={global_conformal_tau:.5f}) -> {OUT_MODEL_PATH}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    run_training(rebuild=args.rebuild)
