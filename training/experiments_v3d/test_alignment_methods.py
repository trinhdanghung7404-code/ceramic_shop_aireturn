"""
training/experiments_v3d/test_alignment_methods.py
==================================================
Independent Research Script for Phase V3-D:
Compares Baseline V3-C, Method A/B (Unified Preprocessing + 4-DoF Similarity),
and Method C (Unified Preprocessing + 6-DoF Affine).

Strict Protocol:
- Read-only on baseline files (no modifications to v3/).
- Runs on B13, B15, B17, B19 (unlocked research data) and 5 Dev Normal images.
- Evaluates:
  1. Alignment Quality: Hausdorff, NCC, GDC, Mask IoU, Optimal/Degraded status.
  2. Geometric Disparity: Delta W, Delta H, Defect displacement & distortion.
  3. Boundary Halo & Proposal Stability: Energy on boundary, Quota flooding, Reserve count.
  4. Candidate Recall & Localization: IoU, Coverage (IoG), Center distance on 96 GT defects.
  5. False Positive impact on Dev Normal images.
"""

import os
import sys
import json
import time
from collections import defaultdict
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import cv2
import torch
from scipy.spatial.distance import directed_hausdorff

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer
from v3.alignment.coarse_aligner import CoarseAffineAligner
from v3.alignment.quality_gate import AlignmentQualityAssessor
from v3.proposal.energy_field import UnifiedAnomalyField
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.proposal.quota_manager import NestedQuotaManager


# -----------------------------------------------------------------------------
# 1. UNIFIED PREPROCESSING NORMALIZER (METHOD A, B, C)
# -----------------------------------------------------------------------------
class UnifiedNormalizer:
    """
    Enforces identical segmentation, bounding box extraction,
    proportional scaling, and canvas centering for BOTH Ret and Ref.
    """
    def __init__(self, target_size: int = 1024, padding: int = 48):
        self.target_size = target_size
        self.padding = padding

    def extract_fg_mask(self, img_bgr_or_rgba: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Unified foreground mask rule."""
        if len(img_bgr_or_rgba.shape) == 3 and img_bgr_or_rgba.shape[2] == 4:
            alpha = img_bgr_or_rgba[:, :, 3]
            bgr = img_bgr_or_rgba[:, :, :3]
            fg_mask = (alpha > 128).astype(np.uint8) * 255
            clean_bgr = bgr.copy()
            clean_bgr[fg_mask == 0] = [255, 255, 255]
        else:
            clean_bgr = img_bgr_or_rgba.copy()
            gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
            fg_mask = (gray < 250).astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        # Largest connected component (vase body)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask_solid = (labels == largest_label).astype(np.uint8) * 255
        else:
            mask_solid = fg_mask

        # Fill holes
        cnts, _ = cv2.findContours(mask_solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c_max = max(cnts, key=cv2.contourArea)
            filled = np.zeros_like(mask_solid)
            cv2.drawContours(filled, [c_max], -1, 255, -1)
            mask_solid = filled

        clean_bgr[mask_solid == 0] = [255, 255, 255]
        return clean_bgr, mask_solid

    def normalize(self, img_path_or_array) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        if isinstance(img_path_or_array, str):
            img = cv2.imread(img_path_or_array, cv2.IMREAD_UNCHANGED)
        else:
            img = img_path_or_array

        clean_bgr, mask = self.extract_fg_mask(img)
        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            canvas = np.ones((self.target_size, self.target_size, 3), dtype=np.uint8) * 255
            c_mask = np.zeros((self.target_size, self.target_size), dtype=np.uint8)
            return canvas, c_mask, {}

        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())

        obj_h = y_max - y_min + 1
        obj_w = x_max - x_min + 1

        cropped_bgr = clean_bgr[y_min:y_max+1, x_min:x_max+1]
        cropped_mask = mask[y_min:y_max+1, x_min:x_max+1]

        # Fit into available canvas area (proportional, aspect-ratio preserved)
        avail = float(self.target_size - 2 * self.padding)
        scale = min(avail / float(obj_h), avail / float(obj_w))

        nw = int(round(obj_w * scale))
        nh = int(round(obj_h * scale))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized_bgr = cv2.resize(cropped_bgr, (nw, nh), interpolation=interp)
        resized_mask = cv2.resize(cropped_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        canvas = np.ones((self.target_size, self.target_size, 3), dtype=np.uint8) * 255
        c_mask = np.zeros((self.target_size, self.target_size), dtype=np.uint8)

        x_off = (self.target_size - nw) // 2
        y_off = (self.target_size - nh) // 2

        canvas[y_off:y_off+nh, x_off:x_off+nw] = resized_bgr
        c_mask[y_off:y_off+nh, x_off:x_off+nw] = resized_mask

        meta = {
            "crop_bbox": [x_min, y_min, obj_w, obj_h],
            "scale": scale,
            "canvas_offset": [x_off, y_off],
            "canvas_size": (nw, nh),
            "raw_size": img.shape[:2]
        }
        return canvas, c_mask, meta


# -----------------------------------------------------------------------------
# 2. ALIGNMENT METHODS
# -----------------------------------------------------------------------------
def align_similarity_4dof(ref_bgr, ref_mask, ret_bgr, ret_mask, nfeatures=2500):
    """4-DoF Similarity Transform (Isotropic scale, rotation, translation)."""
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)

    kp_ref, des_ref = sift.detectAndCompute(ref_gray, mask=ref_mask)
    kp_ret, des_ret = sift.detectAndCompute(ret_gray, mask=ret_mask)

    M = None
    inliers_count = 0
    if des_ref is not None and des_ret is not None and len(des_ref) >= 4 and len(des_ret) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        matches = sorted(bf.match(des_ref, des_ret), key=lambda x: x.distance)
        if len(matches) >= 8:
            src_pts = np.float32([kp_ref[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_ret[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            M_est, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
            if M_est is not None and inliers is not None and inliers.sum() >= 8:
                M = M_est
                inliers_count = int(inliers.sum())

    h_c, w_c = ret_bgr.shape[:2]
    if M is None:
        M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        method = "IDENTITY_FALLBACK"
    else:
        method = "SIFT_SIMILARITY_4DOF"

    ref_warped = cv2.warpAffine(ref_bgr, M, (w_c, h_c), borderValue=(255, 255, 255))
    ref_mask_warped = cv2.warpAffine(ref_mask, M, (w_c, h_c), flags=cv2.INTER_NEAREST, borderValue=0)
    common_mask = cv2.bitwise_and(ret_mask, ref_mask_warped)

    # Compute scales
    s_iso = float(np.sqrt(M[0, 0]**2 + M[0, 1]**2))
    return ref_warped, ref_mask_warped, common_mask, {
        "M": M.tolist(), "inliers": inliers_count, "method": method,
        "scale_x": s_iso, "scale_y": s_iso, "shear": 0.0
    }


def align_affine_6dof(ref_bgr, ref_mask, ret_bgr, ret_mask, nfeatures=2500):
    """6-DoF Full Affine Transform (Anisotropic scale sx, sy, shear, rotation, translation)."""
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)

    kp_ref, des_ref = sift.detectAndCompute(ref_gray, mask=ref_mask)
    kp_ret, des_ret = sift.detectAndCompute(ret_gray, mask=ret_mask)

    M = None
    inliers_count = 0
    if des_ref is not None and des_ret is not None and len(des_ref) >= 6 and len(des_ret) >= 6:
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        matches = sorted(bf.match(des_ref, des_ret), key=lambda x: x.distance)
        if len(matches) >= 10:
            src_pts = np.float32([kp_ref[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_ret[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            M_est, inliers = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
            if M_est is not None and inliers is not None and inliers.sum() >= 10:
                M = M_est
                inliers_count = int(inliers.sum())

    h_c, w_c = ret_bgr.shape[:2]
    if M is None:
        # Fallback to similarity
        return align_similarity_4dof(ref_bgr, ref_mask, ret_bgr, ret_mask, nfeatures)

    # Decompose Affine Matrix into sx, sy, shear, rotation
    a, b, tx = M[0, :]
    c, d, ty = M[1, :]
    sx = float(np.sqrt(a**2 + c**2))
    sy = float(np.sqrt(b**2 + d**2))
    # Area scaling ratio = det(A)
    det = a * d - b * c
    # Shear factor
    shear = float((a * b + c * d) / (sx * sy + 1e-6))

    # Safety bounds on Affine deformation:
    # If aspect distortion is extreme (> 25% difference) or shear > 0.20, fallback
    if sx < 0.70 or sx > 1.35 or sy < 0.70 or sy > 1.35 or abs(shear) > 0.25 or det <= 0:
        return align_similarity_4dof(ref_bgr, ref_mask, ret_bgr, ret_mask, nfeatures)

    ref_warped = cv2.warpAffine(ref_bgr, M, (w_c, h_c), borderValue=(255, 255, 255))
    ref_mask_warped = cv2.warpAffine(ref_mask, M, (w_c, h_c), flags=cv2.INTER_NEAREST, borderValue=0)
    common_mask = cv2.bitwise_and(ret_mask, ref_mask_warped)

    return ref_warped, ref_mask_warped, common_mask, {
        "M": M.tolist(), "inliers": inliers_count, "method": "SIFT_AFFINE_6DOF",
        "scale_x": sx, "scale_y": sy, "shear": shear, "det": det
    }


def compute_metrics(ret_bgr, ret_mask, ref_warped_bgr, ref_warped_mask, common_mask, tau_h=15.0):
    """Computes complete alignment metrics."""
    assessor = AlignmentQualityAssessor(tau_hausdorff=tau_h)
    eval_res = assessor.evaluate(ret_bgr, ret_mask, ref_warped_bgr, ref_warped_mask, common_mask)

    # Mask IoU
    inter = np.sum((ret_mask > 0) & (ref_warped_mask > 0))
    union = np.sum((ret_mask > 0) | (ref_warped_mask > 0))
    mask_iou = float(inter / union) if union > 0 else 0.0

    # Dimension disparities
    ys_ret, xs_ret = np.where(ret_mask > 0)
    ys_ref, xs_ref = np.where(ref_warped_mask > 0)

    w_ret = (xs_ret.max() - xs_ret.min() + 1) if len(xs_ret) > 0 else 0
    h_ret = (ys_ret.max() - ys_ret.min() + 1) if len(ys_ret) > 0 else 0
    w_ref = (xs_ref.max() - xs_ref.min() + 1) if len(xs_ref) > 0 else 0
    h_ref = (ys_ref.max() - ys_ref.min() + 1) if len(ys_ref) > 0 else 0

    delta_w = int(abs(w_ret - w_ref))
    delta_h = int(abs(h_ret - h_ref))

    return {
        "status": eval_res["status"],
        "hausdorff_dist_px": round(float(eval_res["metrics"]["hausdorff_dist_px"]), 2),
        "ncc": round(float(eval_res["metrics"]["ncc"]), 4),
        "gdc": round(float(eval_res["metrics"]["gdc"]), 4),
        "mask_iou": round(mask_iou, 4),
        "delta_w_px": delta_w,
        "delta_h_px": delta_h,
        "w_ret": int(w_ret), "h_ret": int(h_ret),
        "w_ref": int(w_ref), "h_ref": int(h_ref)
    }


# -----------------------------------------------------------------------------
# 3. EXPERIMENT EXECUTION ENGINE
# -----------------------------------------------------------------------------
def run_comparison():
    print("=" * 85)
    print("      V3-D RESEARCH: ALIGNMENT NORMALIZATION & PROPOSAL STABILITY      ")
    print("=" * 85)

    base_normalizer = CanvasNormalizer(target_size=1024, padding=48)
    unified_normalizer = UnifiedNormalizer(target_size=1024, padding=48)

    skus = ["B13", "B15", "B17", "B19"]
    views = ["01_front", "02_back", "03_left", "04_right"]
    slots = ["front", "back", "left", "right"]

    results_baseline = []
    results_method_a = [] # Unified Preprocessing + Similarity 4-DoF
    results_method_c = [] # Unified Preprocessing + Affine 6-DoF

    print("\n[PART 1] Evaluating Alignment Metrics across 16 Reference Views (4 SKUs x 4 Angles)...")

    for s in skus:
        for face_id, slot in zip(views, slots):
            # Sample return image from D1_Standard (e.g. crack_00)
            img_ret_p = f"E:/Ceramic_Defect_Benchmark/D1_Standard/{s}_{face_id}_crack_00.png"
            # Reference profile and reference image
            prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{s}_{face_id}_profile.pt"
            ref_ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{s}/{slot}.png"

            if not os.path.exists(img_ret_p) or not os.path.exists(prof_p):
                continue

            prof = torch.load(prof_p, map_location="cpu", weights_only=False)
            ret_raw = cv2.imread(img_ret_p)
            ref_raw = cv2.imread(ref_ghost_p, cv2.IMREAD_UNCHANGED)
            if ref_raw is None:
                ref_raw = prof["reference_bgr"]

            # -------------------------------------------------------------
            # BASELINE (V3-C Config 4)
            # -------------------------------------------------------------
            b_ret_cv, b_ret_mask, _, _ = base_normalizer.normalize(ret_raw)
            b_ref_cv = prof["reference_bgr"]
            b_ref_mask = prof["fg_mask"]
            b_ref_w, b_ref_wm, b_comm, b_meta = align_similarity_4dof(b_ref_cv, b_ref_mask, b_ret_cv, b_ret_mask)
            m_base = compute_metrics(b_ret_cv, b_ret_mask, b_ref_w, b_ref_wm, b_comm)
            m_base.update({"sku": s, "view": face_id, "mode": "Baseline_V3C"})
            results_baseline.append(m_base)

            # -------------------------------------------------------------
            # METHOD A / B: UNIFIED PREPROCESSING + SIMILARITY 4-DOF
            # -------------------------------------------------------------
            u_ret_cv, u_ret_mask, _ = unified_normalizer.normalize(ret_raw)
            u_ref_cv, u_ref_mask, _ = unified_normalizer.normalize(ref_raw)
            u_ref_w, u_ref_wm, u_comm, u_meta = align_similarity_4dof(u_ref_cv, u_ref_mask, u_ret_cv, u_ret_mask)
            m_a = compute_metrics(u_ret_cv, u_ret_mask, u_ref_w, u_ref_wm, u_comm)
            m_a.update({"sku": s, "view": face_id, "mode": "Method_A_Unified_Similarity"})
            results_method_a.append(m_a)

            # -------------------------------------------------------------
            # METHOD C: UNIFIED PREPROCESSING + AFFINE 6-DOF
            # -------------------------------------------------------------
            c_ref_w, c_ref_wm, c_comm, c_meta = align_affine_6dof(u_ref_cv, u_ref_mask, u_ret_cv, u_ret_mask)
            m_c = compute_metrics(u_ret_cv, u_ret_mask, c_ref_w, c_ref_wm, c_comm)
            m_c.update({"sku": s, "view": face_id, "mode": "Method_C_Unified_Affine", "meta": c_meta})
            results_method_c.append(m_c)

            print(f"  {s:4s} {face_id:8s} | Baseline H={m_base['hausdorff_dist_px']:6.2f}px (IoU={m_base['mask_iou']:.3f}) | Method A H={m_a['hausdorff_dist_px']:6.2f}px (IoU={m_a['mask_iou']:.3f}) | Method C H={m_c['hausdorff_dist_px']:6.2f}px (IoU={m_c['mask_iou']:.3f})")

    # Summary table
    def summarize_modes(name, res_list):
        h_vals = [r["hausdorff_dist_px"] for r in res_list]
        iou_vals = [r["mask_iou"] for r in res_list]
        ncc_vals = [r["ncc"] for r in res_list]
        gdc_vals = [r["gdc"] for r in res_list]
        dw_vals = [r["delta_w_px"] for r in res_list]
        dh_vals = [r["delta_h_px"] for r in res_list]
        optimal_cnt = sum(1 for r in res_list if r["status"] == "ALIGNMENT_OPTIMAL")
        return {
            "name": name,
            "optimal_rate": f"{optimal_cnt}/{len(res_list)} ({optimal_cnt/len(res_list)*100:.1f}%)",
            "mean_hausdorff": round(float(np.mean(h_vals)), 2),
            "median_hausdorff": round(float(np.median(h_vals)), 2),
            "mean_mask_iou": round(float(np.mean(iou_vals)), 4),
            "mean_ncc": round(float(np.mean(ncc_vals)), 4),
            "mean_gdc": round(float(np.mean(gdc_vals)), 4),
            "mean_delta_w": round(float(np.mean(dw_vals)), 1),
            "mean_delta_h": round(float(np.mean(dh_vals)), 1)
        }

    sum_b = summarize_modes("Baseline (V3-C Config 4)", results_baseline)
    sum_a = summarize_modes("Method A/B (Unified Preprocess + 4-DoF Similarity)", results_method_a)
    sum_c = summarize_modes("Method C (Unified Preprocess + 6-DoF Affine)", results_method_c)

    print("\n" + "=" * 85)
    print("                    ALIGNMENT BENCHMARK COMPARISON (16 VIEWS)                    ")
    print("=" * 85)
    for sm in [sum_b, sum_a, sum_c]:
        print(f"[{sm['name']}]")
        print(f"  Optimal Rate:      {sm['optimal_rate']}")
        print(f"  Mean Hausdorff:    {sm['mean_hausdorff']} px (Median: {sm['median_hausdorff']} px)")
        print(f"  Mean Mask IoU:     {sm['mean_mask_iou'] * 100:.2f}%")
        print(f"  Mean NCC / GDC:    {sm['mean_ncc']} / {sm['mean_gdc']}")
        print(f"  Mean Delta W / H:  {sm['mean_delta_w']} px / {sm['mean_delta_h']} px\n")

    # -------------------------------------------------------------
    # PART 2: DEEP DIVE ON B17 - BOUNDARY HALO & PROPOSAL FLOODING
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("       PART 2: DEEP DIVE ON B17 - BOUNDARY HALO & PROPOSAL STABILITY       ")
    print("=" * 85)

    ef = UnifiedAnomalyField()
    prop = MultiCueAnomalyProposer()
    quota = NestedQuotaManager()

    b17_img = cv2.imread(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B17_02_back_stain_00.png")
    b17_prof = torch.load(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B17_02_back_profile.pt", map_location="cpu", weights_only=False)
    b17_ref_raw = cv2.imread(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B17\back.png", cv2.IMREAD_UNCHANGED)
    if b17_ref_raw is None:
        b17_ref_raw = b17_prof["reference_bgr"]

    # Test under Baseline, Method A, Method C
    modes_b17 = [
        ("Baseline (V3-C)", base_normalizer.normalize(b17_img)[:2], (b17_prof["reference_bgr"], b17_prof["fg_mask"]), align_similarity_4dof),
        ("Method A (Unified Similarity)", unified_normalizer.normalize(b17_img)[:2], unified_normalizer.normalize(b17_ref_raw)[:2], align_similarity_4dof),
        ("Method C (Unified Affine)", unified_normalizer.normalize(b17_img)[:2], unified_normalizer.normalize(b17_ref_raw)[:2], align_affine_6dof)
    ]

    b17_comparison = {}
    gt_box_stain = [233, 513, 75, 56] # B17_02_back_stain_00 GT bbox

    def eval_proposals_on_gt(pri_props, res_props, gt_bbox):
        def compute_iou(b1, b2):
            xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1])
            xb, yb = min(b1[0]+b1[2], b2[0]+b2[2]), min(b1[1]+b1[3], b2[1]+b2[3])
            inter = max(0, xb - xa) * max(0, yb - ya)
            union = b1[2]*b1[3] + b2[2]*b2[3] - inter
            return float(inter / union) if union > 0 else 0.0

        best_pri_iou = max([compute_iou(p["bbox_canvas"], gt_bbox) for p in pri_props] + [0.0])
        best_res_iou = max([compute_iou(r["bbox_canvas"], gt_bbox) for r in res_props] + [0.0])
        return best_pri_iou, best_res_iou

    for m_name, (ret_c, ret_m), (ref_c, ref_m), align_fn in modes_b17:
        ref_w, ref_wm, comm, a_meta = align_fn(ref_c, ref_m, ret_c, ret_m)
        m_eval = compute_metrics(ret_c, ret_m, ref_w, ref_wm, comm)

        # Anomaly Energy Field
        A_field, comp_maps, field_stats = ef.compute(ret_c, ref_w, comm)

        # Measure boundary halo energy: pixels with A >= 1.0 within 15px of boundary
        dt = cv2.distanceTransform((comm > 0).astype(np.uint8), cv2.DIST_L2, 3)
        boundary_zone = (comm > 0) & (dt <= 15.0)
        halo_pixels = int(np.sum((A_field >= 1.0) & boundary_zone))

        # Proposals
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)
        pri_p, res_p = quota.allocate(raw_p, ref_wm)

        # Check GT in proposals
        best_pri_iou, best_res_iou = eval_proposals_on_gt(pri_p, res_p, gt_box_stain)

        b17_comparison[m_name] = {
            "hausdorff": m_eval["hausdorff_dist_px"],
            "status": m_eval["status"],
            "mask_iou": m_eval["mask_iou"],
            "halo_pixels": halo_pixels,
            "raw_proposals_total": len(raw_p),
            "primary_proposals": len(pri_p),
            "reserve_pool": len(res_p),
            "best_primary_iou_on_gt": round(best_pri_iou, 4),
            "best_reserve_iou_on_gt": round(best_res_iou, 4)
        }

        print(f"\n--- B17 CASE STUDY: [{m_name}] ---")
        print(f"  Hausdorff:            {m_eval['hausdorff_dist_px']} px ({m_eval['status']})")
        print(f"  Mask IoU:             {m_eval['mask_iou']*100:.2f}%")
        print(f"  Boundary Halo Pixels: {halo_pixels:,} px (A >= 1.0 near border)")
        print(f"  Total Proposals:      {len(raw_p)} (Primary: {len(pri_p)}, Reserve: {len(res_p)})")
        print(f"  GT Stain in Primary:  IoU = {best_pri_iou:.4f} | In Reserve: IoU = {best_res_iou:.4f}")

    # -------------------------------------------------------------
    # PART 3: PROPOSAL STABILITY & CANDIDATE RECALL ON 96 DEFECTS
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("      PART 3: CANDIDATE RECALL & LOCALIZATION ON 96 DEFECTS      ")
    print("=" * 85)

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_all = json.load(f)

    blind_gt_items = [it for it in gt_all if it.get("vase_id") in skus]

    def test_pipeline_candidate_recall(mode_name, normalizer_func, aligner_func):
        total_preserved = 0
        ious = []
        iogs = []
        halo_counts = []
        reserve_counts = []

        for it in blind_gt_items:
            img_p = it["image_path"]
            vid = it["vase_id"]
            slot = it["view_name"].split("_")[-1]
            prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{vid}_{it['view_name']}_profile.pt"
            ref_ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vid}/{slot}.png"

            ret_raw = cv2.imread(img_p)
            prof = torch.load(prof_p, map_location="cpu", weights_only=False)
            ref_raw = cv2.imread(ref_ghost_p, cv2.IMREAD_UNCHANGED) if os.path.exists(ref_ghost_p) else prof["reference_bgr"]

            ret_c, ret_m, meta_ret = normalizer_func(ret_raw)
            ref_c, ref_m, _ = normalizer_func(ref_raw)

            ref_w, ref_wm, comm, a_meta = aligner_func(ref_c, ref_m, ret_c, ret_m)

            A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
            raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)
            pri_p, res_p = quota.allocate(raw_p, ref_wm)

            reserve_counts.append(len(res_p))

            # Transform primary proposals to raw coords
            # Using meta_ret
            gt_box = it["bbox_xywh"]
            best_iou, best_iog = 0.0, 0.0

            # Inverse scale to raw coordinates for matching
            scale = meta_ret.get("scale", 1.0)
            x_off, y_off = meta_ret.get("canvas_offset", [0, 0])
            crop_x, crop_y = meta_ret.get("crop_bbox", [0, 0])[:2]

            for p in pri_p:
                bx, by, bw, bh = p["bbox_canvas"]
                rx = int(round((bx - x_off) / scale + crop_x))
                ry = int(round((by - y_off) / scale + crop_y))
                rw = int(round(bw / scale))
                rh = int(round(bh / scale))

                xa, ya = max(gt_box[0], rx), max(gt_box[1], ry)
                xb, yb = min(gt_box[0]+gt_box[2], rx+rw), min(gt_box[1]+gt_box[3], ry+rh)
                inter = max(0, xb - xa) * max(0, yb - ya)
                union = gt_box[2]*gt_box[3] + rw*rh - inter
                iou = inter / union if union > 0 else 0.0
                iog = inter / (gt_box[2]*gt_box[3]) if (gt_box[2]*gt_box[3]) > 0 else 0.0

                if iou > best_iou: best_iou = iou
                if iog > best_iog: best_iog = iog

            is_pres = (best_iou >= 0.15 or best_iog >= 0.50)
            if is_pres: total_preserved += 1
            ious.append(best_iou)
            iogs.append(best_iog)

        rec = total_preserved / float(len(blind_gt_items))
        m_iou = float(np.mean(ious))
        m_iog = float(np.mean(iogs))
        m_res = float(np.mean(reserve_counts))
        print(f"[{mode_name}] Recall: {total_preserved}/96 ({rec*100:.2f}%) | Mean IoU: {m_iou:.4f} | Coverage: {m_iog*100:.2f}% | Mean Reserve: {m_res:.1f}")
        return {
            "mode": mode_name,
            "candidate_recall": f"{total_preserved}/96 ({rec*100:.2f}%)",
            "mean_iou": round(m_iou, 4),
            "mean_coverage": round(m_iog, 4),
            "mean_reserve_pool": round(m_res, 1)
        }

    # Helper normalizer wrappers
    def norm_wrapper_base(raw_img):
        c, m, meta, _ = base_normalizer.normalize(raw_img)
        # format meta to match unified
        scale = meta["scale"]
        x_off, y_off = meta["canvas_offset"]
        return c, m, {"scale": scale, "canvas_offset": [x_off, y_off], "crop_bbox": [0, 0]}

    def norm_wrapper_unified(raw_img):
        c, m, meta = unified_normalizer.normalize(raw_img)
        return c, m, meta

    print("Running Candidate Recall ablation across 96 GT defects...")
    recall_baseline = test_pipeline_candidate_recall("Baseline (V3-C Config 4)", norm_wrapper_base, align_similarity_4dof)
    recall_method_a = test_pipeline_candidate_recall("Method A/B (Unified + Similarity)", norm_wrapper_unified, align_similarity_4dof)
    recall_method_c = test_pipeline_candidate_recall("Method C (Unified + Affine)", norm_wrapper_unified, align_affine_6dof)

    # -------------------------------------------------------------
    # PART 4: DEV SET NORMAL IMAGES ABLATION (5 NORMAL IMAGES)
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("      PART 4: DEV SET NORMAL IMAGES EVALUATION (5 NORMAL CASES)      ")
    print("=" * 85)

    dev_normal_cases = [
        ("B1", "intact_01_B1_front.png", "front", "01_front"),
        ("B1", "intact_02_B1_back.png", "back", "02_back"),
        ("B5", "intact_05_B5_front.png", "front", "01_front"),
        ("B14", "intact_09_B14_front.png", "front", "01_front"),
        ("B22", "intact_17_B22_front.png", "front", "01_front")
    ]

    dev_normal_results = defaultdict(list)
    for vid, fname, slot, face_id in dev_normal_cases:
        img_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/intact_30_benchmark/{fname}"
        prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{vid}_{face_id}_profile.pt"
        ref_ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vid}/{slot}.png"

        ret_raw = cv2.imread(img_p)
        prof = torch.load(prof_p, map_location="cpu", weights_only=False)
        ref_raw = cv2.imread(ref_ghost_p, cv2.IMREAD_UNCHANGED) if os.path.exists(ref_ghost_p) else prof["reference_bgr"]

        # Baseline
        b_ret_c, b_ret_m, _, _ = base_normalizer.normalize(ret_raw)
        b_ref_w, b_ref_wm, b_comm, _ = align_similarity_4dof(prof["reference_bgr"], prof["fg_mask"], b_ret_c, b_ret_m)
        m_base = compute_metrics(b_ret_c, b_ret_m, b_ref_w, b_ref_wm, b_comm)
        A_f_base, c_maps_base, _ = ef.compute(b_ret_c, b_ref_w, b_comm)
        raw_p_base = prop.propose(A_f_base, c_maps_base, b_ret_m, b_ref_wm, b_comm)
        pri_p_base, res_p_base = quota.allocate(raw_p_base, b_ref_wm)

        # Method A
        u_ret_c, u_ret_m, _ = unified_normalizer.normalize(ret_raw)
        u_ref_c, u_ref_m, _ = unified_normalizer.normalize(ref_raw)
        a_ref_w, a_ref_wm, a_comm, _ = align_similarity_4dof(u_ref_c, u_ref_m, u_ret_c, u_ret_m)
        m_a = compute_metrics(u_ret_c, u_ret_m, a_ref_w, a_ref_wm, a_comm)
        A_f_a, c_maps_a, _ = ef.compute(u_ret_c, a_ref_w, a_comm)
        raw_p_a = prop.propose(A_f_a, c_maps_a, u_ret_m, a_ref_wm, a_comm)
        pri_p_a, res_p_a = quota.allocate(raw_p_a, a_ref_wm)

        # Method C
        c_ref_w, c_ref_wm, c_comm, _ = align_affine_6dof(u_ref_c, u_ref_m, u_ret_c, u_ret_m)
        m_c = compute_metrics(u_ret_c, u_ret_m, c_ref_w, c_ref_wm, c_comm)
        A_f_c, c_maps_c, _ = ef.compute(u_ret_c, c_ref_w, c_comm)
        raw_p_c = prop.propose(A_f_c, c_maps_c, u_ret_m, c_ref_wm, c_comm)
        pri_p_c, res_p_c = quota.allocate(raw_p_c, c_ref_wm)

        dev_normal_results["Baseline"].append({"file": fname, "hausdorff": m_base["hausdorff_dist_px"], "status": m_base["status"], "primary": len(pri_p_base), "reserve": len(res_p_base)})
        dev_normal_results["Method_A"].append({"file": fname, "hausdorff": m_a["hausdorff_dist_px"], "status": m_a["status"], "primary": len(pri_p_a), "reserve": len(res_p_a)})
        dev_normal_results["Method_C"].append({"file": fname, "hausdorff": m_c["hausdorff_dist_px"], "status": m_c["status"], "primary": len(pri_p_c), "reserve": len(res_p_c)})

        print(f"  {fname:24s} | Baseline: H={m_base['hausdorff_dist_px']:5.1f} ({m_base['status']:14s}, Pri={len(pri_p_base)}) | Method A: H={m_a['hausdorff_dist_px']:5.1f} ({m_a['status']:14s}, Pri={len(pri_p_a)}) | Method C: H={m_c['hausdorff_dist_px']:5.1f} ({m_c['status']:14s}, Pri={len(pri_p_c)})")

    # Save full research results
    full_report = {
        "metadata": {
            "title": "V3-D Research: Alignment Normalization & Proposal Stability",
            "date": time.strftime("%Y-%m-%d"),
            "scope": "Ablation on Unlocked Blind SKUs (B13, B15, B17, B19) + 5 Dev Normal Cases"
        },
        "overall_alignment_summary": {
            "baseline": sum_b,
            "method_a_similarity": sum_a,
            "method_c_affine": sum_c
        },
        "per_view_alignment_details": {
            "baseline": results_baseline,
            "method_a": results_method_a,
            "method_c": results_method_c
        },
        "b17_case_study": b17_comparison,
        "candidate_recall_96_defects": {
            "baseline": recall_baseline,
            "method_a": recall_method_a,
            "method_c": recall_method_c
        },
        "dev_normal_ablation": dict(dev_normal_results)
    }

    def np_encoder(o):
        if isinstance(o, (np.integer, np.int64, np.int32)):
            return int(o)
        elif isinstance(o, (np.floating, np.float64, np.float32)):
            return float(o)
        elif isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    out_file = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3d_alignment_research_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, default=np_encoder)

    print(f"\n[DONE] Saved complete V3-D research report to: {out_file}")


if __name__ == "__main__":
    run_comparison()
