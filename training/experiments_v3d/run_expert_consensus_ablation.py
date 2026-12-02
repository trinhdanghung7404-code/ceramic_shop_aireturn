"""
training/experiments_v3d/run_expert_consensus_ablation.py
=========================================================
Strictly READ-ONLY Offline Ablation Study for Expert & Consensus (V3-D):
  Branch A: Chip Geometry Ablation (A0: 1D, A1: 2D Normal Raycast, A2: Euclidean Distance Transform)
  Branch B: Chip Roughness Ablation (B0: Current, B1: Reduced Weight, B2: Depth Gated, B3: Supporting Only)
  Branch C: Crack/Stain Morphological Discrimination Ablation (AR bug fix, Multivariate Classifier)
  Branch D: Consensus Hierarchy Ablation (D0: Current, D1: Morph Gate, D2: Independence Test, D3: Decoupled, D4: Combined)
  Combined Integration & Regression Control:
    - Evaluated across all 96 Dev GTs and 5 Normal Benchmark images (130 candidates)
    - Key checks: 4 Stain GTs, 3 Chip GTs, B22 Normal, Product-level PASS/REJECT/REVIEW
"""

import os
import sys
import json
import hashlib
from typing import Dict, Any, List, Tuple
import numpy as np
import cv2

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from training.experiments_v3d.audit_dev_candidate_ranking import (
    UnifiedNormalizer,
    align_similarity_4dof,
    eval_consensus,
    platt
)
from v3.alignment.quality_gate import AlignmentQualityAssessor
from v3.proposal.energy_field import UnifiedAnomalyField
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.proposal.quota_manager import NestedQuotaManager
from v3.experts.crack import CrackExpert
from v3.experts.chip import ChipExpert
from v3.experts.stain import StainExpert
from v3.experts.other import OtherExpert


def compute_shape_features_robust(mask_binary: np.ndarray) -> Dict[str, float]:
    """
    Robust geometric and morphological features.
    Guarantees aspect_ratio >= 1.0 (resolves 0.00 bug in degenerate contours).
    """
    cnts, _ = cv2.findContours(mask_binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {
            "contour_area": 0.0,
            "bbox_area": 1.0,
            "aspect_ratio": 1.0,
            "solidity": 0.0,
            "compactness": 0.0,
            "skeleton_len": 0.0,
            "mean_skeleton_width": 1.0,
            "skeleton_ratio": 0.0,
            "degenerate": True
        }
    
    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area == 0:
        area = float(np.sum(mask_binary > 0))
    
    # Rotation-invariant minAreaRect with degenerate safeguard
    rect = cv2.minAreaRect(cnt)
    w_box, h_box = rect[1]
    length = max(w_box, h_box)
    width = min(w_box, h_box)
    if length < 1.0:
        # Check standard bounding rect as fallback
        x, y, w_std, h_std = cv2.boundingRect(cnt)
        length = max(float(w_std), float(h_std), 1.0)
        width = max(min(float(w_std), float(h_std)), 1.0)
    aspect_ratio = float(length / max(1.0, width))
    bbox_area = float(max(1.0, length * width))
    
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / max(1.0, hull_area))
    if solidity > 1.0:
        solidity = 1.0
    
    perimeter = float(cv2.arcLength(cnt, True))
    if perimeter > 0:
        compactness = float((4.0 * np.pi * area) / (perimeter * perimeter))
    else:
        compactness = 0.0
        
    mask_u8 = (mask_binary > 0).astype(np.uint8) * 255
    skel = cv2.ximgproc.thinning(mask_u8)
    skeleton_len = float(np.sum(skel > 0))
    mean_skeleton_width = float(area / max(1.0, skeleton_len))
    skeleton_ratio = float(skeleton_len / max(1.0, mean_skeleton_width))
    
    return {
        "contour_area": area,
        "bbox_area": bbox_area,
        "aspect_ratio": aspect_ratio,
        "solidity": solidity,
        "compactness": compactness,
        "skeleton_len": skeleton_len,
        "mean_skeleton_width": mean_skeleton_width,
        "skeleton_ratio": skeleton_ratio,
        "degenerate": False
    }


def compute_geometry_ablations(
    ref_mask: np.ndarray,
    ret_mask: np.ndarray,
    cand_bbox: List[int],
    chip_expert_evidence: Dict[str, Any]
) -> Dict[str, float]:
    """
    Computes A0 (1D deficit), A1 (2D normal raycast), A2 (Euclidean distance transform).
    """
    # A0: 1D horizontal deficit from ChipExpert
    def_1d = float(chip_expert_evidence.get("signed_inward_deficit_px", 0.0))

    bx, by, bw, bh = cand_bbox
    pad = 16
    h_img, w_img = ref_mask.shape
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(w_img, bx + bw + pad), min(h_img, by + bh + pad)
    
    ref_roi = ref_mask[y0:y1, x0:x1]
    ret_roi = ret_mask[y0:y1, x0:x1]
    
    missing = (ref_roi > 0) & (ret_roi == 0)
    if not np.any(missing):
        return {
            "deficit_A0_1d": def_1d,
            "deficit_A1_2d_normal": 0.0,
            "deficit_A2_euclidean": 0.0
        }
        
    # A2: Euclidean distance transform from missing reference boundary into ret_roi
    dist_to_ret = cv2.distanceTransform((ret_roi == 0).astype(np.uint8), cv2.DIST_L2, 5)
    cnts_ref, _ = cv2.findContours(ref_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts_ref:
        return {
            "deficit_A0_1d": def_1d,
            "deficit_A1_2d_normal": 0.0,
            "deficit_A2_euclidean": 0.0
        }
        
    ref_border = np.zeros_like(ref_roi)
    cv2.drawContours(ref_border, cnts_ref, -1, 255, 1)
    border_missing = (ref_border > 0) & missing
    if np.any(border_missing):
        def_A2 = float(np.max(dist_to_ret[border_missing]))
    else:
        def_A2 = float(np.max(dist_to_ret[missing]))

    # A1: 2D Normal Raycasting from reference contour points into ret_roi
    c_ref = max(cnts_ref, key=cv2.contourArea)[:, 0, :]
    def_A1 = 0.0
    if len(c_ref) >= 5:
        ray_deficits = []
        # Sample every 2nd point to keep it fast and accurate
        for i in range(0, len(c_ref), 2):
            p_prev = c_ref[(i - 2) % len(c_ref)]
            p_next = c_ref[(i + 2) % len(c_ref)]
            tangent = (p_next - p_prev).astype(np.float32)
            norm_t = np.linalg.norm(tangent)
            if norm_t < 1e-4:
                continue
            tangent /= norm_t
            normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
            p_cur = c_ref[i].astype(np.float32)
            
            # Ensure normal points inward into ref_roi
            test_pt = p_cur + 2.0 * normal
            tx, ty = int(round(test_pt[0])), int(round(test_pt[1]))
            if 0 <= tx < ref_roi.shape[1] and 0 <= ty < ref_roi.shape[0]:
                if ref_roi[ty, tx] == 0:
                    normal = -normal
                    
            # Check if p_cur is in missing region
            cx, cy = int(round(p_cur[0])), int(round(p_cur[1]))
            if 0 <= cx < ref_roi.shape[1] and 0 <= cy < ref_roi.shape[0] and missing[cy, cx]:
                # Raycast along normal
                for step in range(1, 40):
                    s_pt = p_cur + float(step) * normal
                    sx, sy = int(round(s_pt[0])), int(round(s_pt[1]))
                    if 0 <= sx < ret_roi.shape[1] and 0 <= sy < ret_roi.shape[0]:
                        if ret_roi[sy, sx] > 0:
                            ray_deficits.append(float(step))
                            break
                    else:
                        break
        if ray_deficits:
            def_A1 = float(np.max(ray_deficits))

    return {
        "deficit_A0_1d": def_1d,
        "deficit_A1_2d_normal": def_A1,
        "deficit_A2_euclidean": def_A2
    }


def compute_roughness_ablations(
    raw_lap_var: float,
    s_rough_current: float,
    s_specular: float,
    s_tangent: float,
    s_deficit: float,
    is_border: bool,
    max_dL_dep: float
) -> Dict[str, float]:
    """
    Branch B: Chip Roughness Ablations:
      B0: Current formula
      B1: Reduced roughness weight on body (raw = 0.20*s_rough + 0.20*s_spec)
      B2: Roughness gated by physical depression (requires dL_dep > 15 or spec > 0.05)
      B3: Roughness as supporting evidence only (roughness capped at 0.34, cannot confirm alone)
    """
    # B0: Current
    if is_border:
        raw_b0 = 0.40 * s_deficit + 0.30 * s_tangent + 0.20 * s_rough_current + 0.10 * s_specular
    else:
        raw_b0 = 0.50 * s_rough_current + 0.50 * s_specular

    # B1: Reduced roughness weight on body
    if is_border:
        raw_b1 = 0.45 * s_deficit + 0.35 * s_tangent + 0.10 * s_rough_current + 0.10 * s_specular
    else:
        raw_b1 = 0.25 * s_rough_current + 0.25 * s_specular

    # B2: Roughness gated by physical depth/specular
    depth_gate = 1.0 if (max_dL_dep > 15.0 or s_specular > 0.05) else 0.0
    s_rough_b2 = s_rough_current * depth_gate
    if is_border:
        raw_b2 = 0.40 * s_deficit + 0.30 * s_tangent + 0.20 * s_rough_b2 + 0.10 * s_specular
    else:
        raw_b2 = 0.50 * s_rough_b2 + 0.50 * s_specular

    # B3: Roughness supporting only (capped at 0.34)
    s_rough_b3 = min(0.34, s_rough_current)
    if is_border:
        raw_b3 = 0.40 * s_deficit + 0.30 * s_tangent + 0.20 * s_rough_b3 + 0.10 * s_specular
    else:
        raw_b3 = 0.50 * s_rough_b3 + 0.50 * s_specular

    return {
        "raw_B0": float(raw_b0), "platt_B0": float(platt(raw_b0)),
        "raw_B1": float(raw_b1), "platt_B1": float(platt(raw_b1)),
        "raw_B2": float(raw_b2), "platt_B2": float(platt(raw_b2)),
        "raw_B3": float(raw_b3), "platt_B3": float(platt(raw_b3)),
    }


def eval_consensus_variants(
    scores: Dict[str, float],
    align_status: str,
    shape_feats: Dict[str, float],
    optical_feats: Dict[str, float],
    variant: str = "D0"
) -> Tuple[str, str, str]:
    """
    Evaluates Consensus Variants:
      D0: Baseline consensus (v3/fusion/consensus.py)
      D1: Morphological gate before Level 5 Dominant Single Defect
      D2: Test independence of evidence before Level 1 Complex Multi Defect
      D3: Decouple certainty states (strict inequality > 0.50 instead of >= 0.50)
      D4: Combined D1 + D2 + D3
    """
    scores_mod = dict(scores)
    
    # D1 & D4 Morphological Gating
    if variant in ["D1", "D4"]:
        # Check if Crack is actually a Stain blob (Aspect Ratio < 2.5, Solidity > 0.50, dE > 25.0)
        is_stain_blob = (shape_feats["aspect_ratio"] < 2.5 and 
                         shape_feats["solidity"] > 0.50 and 
                         optical_feats["max_dE_chroma"] > 25.0)
        if is_stain_blob and scores_mod["stain"] >= 0.60:
            # Cross-talk suppression: Dark pigment stain is not a physical crack fracture
            scores_mod["crack"] = min(0.20, scores_mod["crack"])

    # D2 & D4 Evidence Independence Test
    if variant in ["D2", "D4"]:
        # If Stain is dominant in color (dE > 30), check if Crack & Chip are optical sensor bleed
        if optical_feats["max_dE_chroma"] > 30.0 and scores_mod["stain"] >= 0.70:
            # Physical crack must have a real thin groove (skeleton_ratio > 4.0 and w_mean < 8.0)
            if shape_feats["aspect_ratio"] < 3.0 or shape_feats["solidity"] > 0.50:
                scores_mod["crack"] = min(0.25, scores_mod["crack"])
                scores_mod["chip"] = min(0.25, scores_mod["chip"])

    # Threshold strictness (D3 & D4)
    # Avoid saturation false positives when score == 0.5000 exactly
    strict_thresh = 0.5001 if variant in ["D3", "D4"] else 0.50

    phys_classes = ['crack', 'chip', 'stain']
    sorted_all = sorted(scores_mod.items(), key=lambda x: x[1], reverse=True)
    top1_name, top1_score = sorted_all[0]
    top2_name, top2_score = sorted_all[1]
    gap = top1_score - top2_score

    high_branches = [k for k, v in scores_mod.items() if v >= strict_thresh]
    high_phys = [k for k in phys_classes if scores_mod[k] >= 0.60]

    status = 'NEEDS_HUMAN_REVIEW'
    cat = 'UNKNOWN'
    rule = 'LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE'

    if len(high_branches) >= 3:
        status, cat, rule = 'NEEDS_HUMAN_REVIEW', 'COMPLEX_MULTI_DEFECT', 'LEVEL_1_COMPLEX_MULTI_DEFECT'
    elif len(high_phys) >= 2:
        status = 'CONFIRMED_DEFECT'
        if 'crack' in high_phys and 'chip' in high_phys:
            cat, rule = 'CHIP_WITH_FRACTURE', 'LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP'
        elif 'crack' in high_phys and 'stain' in high_phys:
            cat, rule = 'DISCOLORED_CRACK', 'LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN'
        else:
            cat, rule = 'CONTAMINATED_CHIP', 'LEVEL_2_DUAL_PHYSICAL_CHIP_STAIN'
    elif any(scores_mod[c] >= strict_thresh for c in phys_classes) and scores_mod['other'] >= strict_thresh:
        best_p = max(phys_classes, key=lambda c: scores_mod[c])
        status, cat, rule = 'CONFIRMED_DEFECT', best_p.upper(), 'LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY'
    elif gap < 0.15 and top1_score >= 0.40:
        status, cat, rule = 'NEEDS_HUMAN_REVIEW', 'AMBIGUOUS_EVIDENCE', 'LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION'
    elif top1_score >= strict_thresh and gap >= 0.15 and top1_name in phys_classes:
        status, cat, rule = 'CONFIRMED_DEFECT', top1_name.upper(), 'LEVEL_5_DOMINANT_SINGLE_DEFECT'
    elif scores_mod['other'] >= 0.60 and max(scores_mod[c] for c in phys_classes) < 0.35:
        status, cat, rule = 'NEEDS_HUMAN_REVIEW', 'UNKNOWN_HIGH_ANOMALY', 'LEVEL_6_ISOLATED_HIGH_OTHER'
    else:
        if top1_score < 0.35 and align_status == 'ALIGNMENT_OPTIMAL':
            status, cat, rule = 'NORMAL', 'NORMAL', 'LEVEL_7B_NORMAL_SURFACE'
        else:
            status, cat, rule = 'NEEDS_HUMAN_REVIEW', 'UNCERTAIN_LOW_CONFIDENCE', 'LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE'

    if align_status == 'ALIGNMENT_DEGRADED' and status == 'CONFIRMED_DEFECT':
        status = 'NEEDS_HUMAN_REVIEW'
        rule += '_DEGRADED_HOLD'

    return status, cat, rule


def run_ablation_study():
    print("=" * 85)
    print("      V3-D OFFLINE ABLATION STUDY: EXPERTS & CONSENSUS HIERARCHY      ")
    print("=" * 85)

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)

    dev_skus = {'B1', 'B5', 'B10', 'B14'}
    dev_gts = [g for g in gt_list if g['vase_id'] in dev_skus]
    print(f"Total Dev GTs to audit: {len(dev_gts)}")

    normalizer = UnifiedNormalizer(target_size=1024, padding=48)
    ef = UnifiedAnomalyField()
    prop = MultiCueAnomalyProposer()
    quota = NestedQuotaManager()
    qa = AlignmentQualityAssessor(tau_hausdorff=15.0)

    crack_expert = CrackExpert()
    chip_expert = ChipExpert()
    stain_expert = StainExpert()
    other_expert = OtherExpert()

    # Data collections
    all_evaluated_candidates = []

    print("\n[STEP 1/3] Extracting Proposals & Physical Cues on 96 Dev GT Images...")
    for idx, g in enumerate(dev_gts, 1):
        vase = g["vase_id"]
        direction = g["view_name"].split("_")[1]
        img_p = g["image_path"]
        ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vase}/{direction}.png"

        ret_raw = cv2.imread(img_p)
        ref_raw = cv2.imread(ghost_p, cv2.IMREAD_UNCHANGED)
        ret_c, ret_m, meta_ret = normalizer.normalize(ret_raw)
        ref_c, ref_m, _ = normalizer.normalize(ref_raw)

        ref_w, ref_wm, comm, _ = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        align_eval = qa.evaluate(ret_c, ret_m, ref_w, ref_wm, comm)
        align_status = align_eval["status"]

        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)
        pri_p, _ = quota.allocate(raw_p, ref_wm)

        ret_lab = cv2.cvtColor(ret_c, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])
        delta_E_chroma = np.sqrt((ret_lab[:, :, 1] - ref_lab[:, :, 1])**2 + (ret_lab[:, :, 2] - ref_lab[:, :, 2])**2)

        scale = meta_ret.get("scale", 1.0)
        x_off, y_off = meta_ret.get("canvas_offset", [0, 0])
        crop_x, crop_y = meta_ret.get("crop_bbox", [0, 0])[:2]
        gt_box = g["bbox_xywh"]

        best_cand = None
        best_iou, best_cov = 0.0, 0.0

        for p in pri_p:
            bx, by, bw, bh = p["bbox_canvas"]
            rx = int(round((bx - x_off) / scale + crop_x))
            ry = int(round((by - y_off) / scale + crop_y))
            rw = int(round(bw / scale))
            rh = int(round(bh / scale))

            xa, ya = max(gt_box[0], rx), max(gt_box[1], ry)
            xb, yb = min(gt_box[0] + gt_box[2], rx + rw), min(gt_box[1] + gt_box[3], ry + rh)
            inter = max(0, xb - xa) * max(0, yb - ya)
            union = gt_box[2] * gt_box[3] + rw * rh - inter
            iou = inter / union if union > 0 else 0.0
            cov = inter / (gt_box[2] * gt_box[3]) if (gt_box[2] * gt_box[3]) > 0 else 0.0
            if (iou >= 0.15 or cov >= 0.50) and iou > best_iou:
                best_iou = iou
                best_cov = cov
                best_cand = p

        if best_cand is not None:
            bx, by, bw, bh = best_cand["bbox_canvas"]
            ck = crack_expert.evaluate(best_cand, ret_c, delta_L_dep, comm, align_status)
            cp = chip_expert.evaluate(best_cand, ret_c, ref_w, ret_m, ref_wm, comm, align_status)
            st = stain_expert.evaluate(best_cand, ret_lab, ref_lab, comm, align_status)

            roi_dL = delta_L_dep[by:by+bh, bx:bx+bw]
            roi_dE = delta_E_chroma[by:by+bh, bx:bx+bw]
            mask_bin = (roi_dL > 15.0) | (roi_dE > 15.0)
            if np.sum(mask_bin) == 0:
                mask_bin = np.ones((bh, bw), dtype=bool)

            shape_feats = compute_shape_features_robust(mask_bin)
            geom_abl = compute_geometry_ablations(ref_wm, ret_m, [bx, by, bw, bh], cp["evidence"])

            # Raw laplacian variance
            gray = cv2.cvtColor(ret_c[by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
            raw_lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size > 0 else 0.0

            rough_abl = compute_roughness_ablations(
                raw_lap_var=raw_lap_var,
                s_rough_current=cp["evidence"].get("s_rough", 0.0),
                s_specular=cp["evidence"].get("s_specular", 0.0),
                s_tangent=cp["evidence"].get("s_tangent", 0.0),
                s_deficit=cp["evidence"].get("s_deficit", 0.0),
                is_border=cp["evidence"].get("is_border_candidate", False),
                max_dL_dep=float(np.max(roi_dL))
            )

            # Scores with baseline and geometric replacements (A1, A2)
            # When deficit is measured via 2D (A1 or A2), compute updated s_deficit
            s_def_A1 = float(1.0 / (1.0 + np.exp(-(geom_abl["deficit_A1_2d_normal"] - 1.5) / 0.5)))
            s_def_A2 = float(1.0 / (1.0 + np.exp(-(geom_abl["deficit_A2_euclidean"] - 1.5) / 0.5)))

            is_bdr = cp["evidence"].get("is_border_candidate", False)
            s_tan = cp["evidence"].get("s_tangent", 0.0)
            s_rgh = cp["evidence"].get("s_rough", 0.0)
            s_spc = cp["evidence"].get("s_specular", 0.0)

            raw_chip_A1 = 0.40 * s_def_A1 + 0.30 * s_tan + 0.20 * s_rgh + 0.10 * s_spc if is_bdr else cp["score"]
            raw_chip_A2 = 0.40 * s_def_A2 + 0.30 * s_tan + 0.20 * s_rgh + 0.10 * s_spc if is_bdr else cp["score"]

            record = {
                "source": "DEV_GT",
                "gt_id": g["item_id"],
                "gt_type": g["defect_type"],
                "vase_id": vase,
                "view": f"{vase}_{g['view_name']}",
                "cand_id": best_cand["id"],
                "iou": round(best_iou, 4),
                "cov": round(best_cov, 4),
                "align_status": align_status,
                "shape_features": shape_feats,
                "optical_features": {
                    "mean_dL_dep": float(np.mean(roi_dL)),
                    "max_dL_dep": float(np.max(roi_dL)),
                    "mean_dE_chroma": float(np.mean(roi_dE)),
                    "max_dE_chroma": float(np.max(roi_dE)),
                    "raw_lap_var": round(raw_lap_var, 2),
                    "s_rough": cp["evidence"].get("s_rough", 0.0),
                    "s_specular": cp["evidence"].get("s_specular", 0.0),
                    "is_border": is_bdr,
                    "candidate_type": cp["evidence"].get("candidate_type", "SURFACE_BODY_CHIP")
                },
                "geometry_ablation": geom_abl,
                "roughness_ablation": rough_abl,
                "expert_scores": {
                    "baseline": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(platt(cp["score"]), 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "A1_2d_normal": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(platt(raw_chip_A1), 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "A2_euclidean": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(platt(raw_chip_A2), 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "B1_reduced_roughness": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(rough_abl["platt_B1"], 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "B2_depth_gated": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(rough_abl["platt_B2"], 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "B3_supporting_only": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(rough_abl["platt_B3"], 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    }
                }
            }
            all_evaluated_candidates.append(record)
        if idx % 24 == 0 or idx == len(dev_gts):
            print(f"  Processed {idx:2d}/{len(dev_gts)} GT images ({len(all_evaluated_candidates)} matched)")

    # -------------------------------------------------------------
    # Step 2: Processing 5 Normal Benchmark Images
    # -------------------------------------------------------------
    print("\n[STEP 2/3] Extracting Proposals & Physical Cues on 5 Normal Images...")
    normal_img_map = {
        "intact_01_B1_front": ("B1", "front"),
        "intact_02_B1_back": ("B1", "back"),
        "intact_05_B5_front": ("B5", "front"),
        "intact_09_B14_front": ("B14", "front"),
        "intact_17_B22_front": ("B22", "front")
    }

    for norm_id, (vase, direction) in normal_img_map.items():
        img_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/intact_30_benchmark/{norm_id}.png"
        ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vase}/{direction}.png"

        ret_raw = cv2.imread(img_p)
        ref_raw = cv2.imread(ghost_p, cv2.IMREAD_UNCHANGED)
        ret_c, ret_m, _ = normalizer.normalize(ret_raw)
        ref_c, ref_m, _ = normalizer.normalize(ref_raw)

        ref_w, ref_wm, comm, _ = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        align_eval = qa.evaluate(ret_c, ret_m, ref_w, ref_wm, comm)
        align_status = align_eval["status"]

        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)
        pri_p, _ = quota.allocate(raw_p, ref_wm)

        ret_lab = cv2.cvtColor(ret_c, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])
        delta_E_chroma = np.sqrt((ret_lab[:, :, 1] - ref_lab[:, :, 1])**2 + (ret_lab[:, :, 2] - ref_lab[:, :, 2])**2)

        for p in pri_p:
            bx, by, bw, bh = p["bbox_canvas"]
            ck = crack_expert.evaluate(p, ret_c, delta_L_dep, comm, align_status)
            cp = chip_expert.evaluate(p, ret_c, ref_w, ret_m, ref_wm, comm, align_status)
            st = stain_expert.evaluate(p, ret_lab, ref_lab, comm, align_status)

            roi_dL = delta_L_dep[by:by+bh, bx:bx+bw]
            roi_dE = delta_E_chroma[by:by+bh, bx:bx+bw]
            mask_bin = (roi_dL > 15.0) | (roi_dE > 15.0)
            if np.sum(mask_bin) == 0:
                mask_bin = np.ones((bh, bw), dtype=bool)

            shape_feats = compute_shape_features_robust(mask_bin)
            geom_abl = compute_geometry_ablations(ref_wm, ret_m, [bx, by, bw, bh], cp["evidence"])

            gray = cv2.cvtColor(ret_c[by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
            raw_lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size > 0 else 0.0

            rough_abl = compute_roughness_ablations(
                raw_lap_var=raw_lap_var,
                s_rough_current=cp["evidence"].get("s_rough", 0.0),
                s_specular=cp["evidence"].get("s_specular", 0.0),
                s_tangent=cp["evidence"].get("s_tangent", 0.0),
                s_deficit=cp["evidence"].get("s_deficit", 0.0),
                is_border=cp["evidence"].get("is_border_candidate", False),
                max_dL_dep=float(np.max(roi_dL))
            )

            s_def_A1 = float(1.0 / (1.0 + np.exp(-(geom_abl["deficit_A1_2d_normal"] - 1.5) / 0.5)))
            s_def_A2 = float(1.0 / (1.0 + np.exp(-(geom_abl["deficit_A2_euclidean"] - 1.5) / 0.5)))

            is_bdr = cp["evidence"].get("is_border_candidate", False)
            s_tan = cp["evidence"].get("s_tangent", 0.0)
            s_rgh = cp["evidence"].get("s_rough", 0.0)
            s_spc = cp["evidence"].get("s_specular", 0.0)

            raw_chip_A1 = 0.40 * s_def_A1 + 0.30 * s_tan + 0.20 * s_rgh + 0.10 * s_spc if is_bdr else cp["score"]
            raw_chip_A2 = 0.40 * s_def_A2 + 0.30 * s_tan + 0.20 * s_rgh + 0.10 * s_spc if is_bdr else cp["score"]

            record = {
                "source": "NORMAL_BENCHMARK",
                "gt_id": None,
                "gt_type": "normal_benchmark",
                "vase_id": vase,
                "view": norm_id,
                "cand_id": p["id"],
                "iou": 0.0,
                "cov": 0.0,
                "align_status": align_status,
                "shape_features": shape_feats,
                "optical_features": {
                    "mean_dL_dep": float(np.mean(roi_dL)),
                    "max_dL_dep": float(np.max(roi_dL)),
                    "mean_dE_chroma": float(np.mean(roi_dE)),
                    "max_dE_chroma": float(np.max(roi_dE)),
                    "raw_lap_var": round(raw_lap_var, 2),
                    "s_rough": cp["evidence"].get("s_rough", 0.0),
                    "s_specular": cp["evidence"].get("s_specular", 0.0),
                    "is_border": is_bdr,
                    "candidate_type": cp["evidence"].get("candidate_type", "SURFACE_BODY_CHIP")
                },
                "geometry_ablation": geom_abl,
                "roughness_ablation": rough_abl,
                "expert_scores": {
                    "baseline": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(platt(cp["score"]), 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "A1_2d_normal": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(platt(raw_chip_A1), 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "A2_euclidean": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(platt(raw_chip_A2), 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "B1_reduced_roughness": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(rough_abl["platt_B1"], 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "B2_depth_gated": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(rough_abl["platt_B2"], 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    },
                    "B3_supporting_only": {
                        "crack": round(platt(ck["score"]), 4),
                        "chip": round(rough_abl["platt_B3"], 4),
                        "stain": round(platt(st["score"]), 4),
                        "other": 0.0526
                    }
                }
            }
            all_evaluated_candidates.append(record)
        print(f"  Processed {norm_id:22s} | Primary Proposals: {len(pri_p)}")

    print(f"\n[STEP 3/3] Running Ablation Permutations on {len(all_evaluated_candidates)} Total Candidates...")

    # -------------------------------------------------------------
    # NHÁNH A: CHIP GEOMETRY ABLATION EVALUATION
    # -------------------------------------------------------------
    chip_cands = [c for c in all_evaluated_candidates if c["gt_type"] == "chip"]
    normal_border_cands = [c for c in all_evaluated_candidates if c["gt_type"] == "normal_benchmark" and c["optical_features"]["is_border"]]

    ablation_A_results = {
        "A0_1D_current": {
            "chip_gt_mean_deficit": round(float(np.mean([c["geometry_ablation"]["deficit_A0_1d"] for c in chip_cands])), 2),
            "chip_gt_gt0_count": sum(1 for c in chip_cands if c["geometry_ablation"]["deficit_A0_1d"] > 0),
            "normal_border_mean_deficit": round(float(np.mean([c["geometry_ablation"]["deficit_A0_1d"] for c in normal_border_cands])), 2),
            "normal_border_gt0_count": sum(1 for c in normal_border_cands if c["geometry_ablation"]["deficit_A0_1d"] > 0),
            "three_target_chips": {
                c["gt_id"]: c["geometry_ablation"]["deficit_A0_1d"]
                for c in chip_cands if c["gt_id"] in ["B1_03_left_chip_01", "B1_02_back_chip_01", "B10_01_front_chip_01"]
            }
        },
        "A1_2D_normal_raycast": {
            "chip_gt_mean_deficit": round(float(np.mean([c["geometry_ablation"]["deficit_A1_2d_normal"] for c in chip_cands])), 2),
            "chip_gt_gt0_count": sum(1 for c in chip_cands if c["geometry_ablation"]["deficit_A1_2d_normal"] > 0),
            "normal_border_mean_deficit": round(float(np.mean([c["geometry_ablation"]["deficit_A1_2d_normal"] for c in normal_border_cands])), 2),
            "normal_border_gt0_count": sum(1 for c in normal_border_cands if c["geometry_ablation"]["deficit_A1_2d_normal"] > 0),
            "three_target_chips": {
                c["gt_id"]: c["geometry_ablation"]["deficit_A1_2d_normal"]
                for c in chip_cands if c["gt_id"] in ["B1_03_left_chip_01", "B1_02_back_chip_01", "B10_01_front_chip_01"]
            }
        },
        "A2_Euclidean_distance_transform": {
            "chip_gt_mean_deficit": round(float(np.mean([c["geometry_ablation"]["deficit_A2_euclidean"] for c in chip_cands])), 2),
            "chip_gt_gt0_count": sum(1 for c in chip_cands if c["geometry_ablation"]["deficit_A2_euclidean"] > 0),
            "normal_border_mean_deficit": round(float(np.mean([c["geometry_ablation"]["deficit_A2_euclidean"] for c in normal_border_cands])), 2),
            "normal_border_gt0_count": sum(1 for c in normal_border_cands if c["geometry_ablation"]["deficit_A2_euclidean"] > 0),
            "three_target_chips": {
                c["gt_id"]: c["geometry_ablation"]["deficit_A2_euclidean"]
                for c in chip_cands if c["gt_id"] in ["B1_03_left_chip_01", "B1_02_back_chip_01", "B10_01_front_chip_01"]
            }
        }
    }

    # -------------------------------------------------------------
    # NHÁNH B: CHIP ROUGHNESS ABLATION EVALUATION
    # -------------------------------------------------------------
    normal_all_cands = [c for c in all_evaluated_candidates if c["gt_type"] == "normal_benchmark"]
    b22_cands = [c for c in normal_all_cands if c["view"] == "intact_17_B22_front"]

    ablation_B_results = {}
    for var in ["B0", "B1", "B2", "B3"]:
        chip_scores_chip = [c["roughness_ablation"][f"platt_{var}"] for c in chip_cands]
        chip_scores_norm = [c["roughness_ablation"][f"platt_{var}"] for c in normal_all_cands]
        b22_fps = sum(1 for c in b22_cands if c["roughness_ablation"][f"platt_{var}"] >= 0.50)
        norm_fps = sum(1 for c in normal_all_cands if c["roughness_ablation"][f"platt_{var}"] >= 0.50)
        chip_rec = sum(1 for s in chip_scores_chip if s >= 0.40)

        ablation_B_results[var] = {
            "chip_recall_at_040": f"{chip_rec}/{len(chip_cands)} ({chip_rec/len(chip_cands)*100:.1f}%)",
            "normal_false_positives_gte_050": f"{norm_fps}/{len(normal_all_cands)}",
            "b22_false_positives": f"{b22_fps}/{len(b22_cands)}",
            "b22_pass": (b22_fps == 0),
            "chip_mean_platt": round(float(np.mean(chip_scores_chip)), 4),
            "normal_mean_platt": round(float(np.mean(chip_scores_norm)), 4)
        }

    # -------------------------------------------------------------
    # NHÁNH C: CRACK / STAIN DISCRIMINATION ABLATION
    # -------------------------------------------------------------
    crack_cands = [c for c in all_evaluated_candidates if c["gt_type"] == "crack"]
    stain_cands = [c for c in all_evaluated_candidates if c["gt_type"] == "stain"]

    # Aspect ratio check
    min_ar_crack = min(c["shape_features"]["aspect_ratio"] for c in crack_cands)
    min_ar_stain = min(c["shape_features"]["aspect_ratio"] for c in stain_cands)

    ablation_C_results = {
        "aspect_ratio_safeguard": {
            "crack_min_aspect_ratio": round(min_ar_crack, 4),
            "stain_min_aspect_ratio": round(min_ar_stain, 4),
            "status": "0.00 BUG RESOLVED (Guaranteed AR >= 1.0)" if min_ar_crack >= 1.0 and min_ar_stain >= 1.0 else "UNRESOLVED"
        },
        "multivariate_discrimination": {
            "H5_filter_stats": {
                "stain_satisfied": f"{sum(1 for c in stain_cands if c['optical_features']['max_dE_chroma'] > 25.0 and c['shape_features']['solidity'] > 0.50)}/{len(stain_cands)}",
                "crack_false_positives": f"{sum(1 for c in crack_cands if c['optical_features']['max_dE_chroma'] > 25.0 and c['shape_features']['solidity'] > 0.50)}/{len(crack_cands)}",
                "chip_false_positives": f"{sum(1 for c in chip_cands if c['optical_features']['max_dE_chroma'] > 25.0 and c['shape_features']['solidity'] > 0.50)}/{len(chip_cands)}"
            }
        }
    }

    # -------------------------------------------------------------
    # NHÁNH D: CONSENSUS HIERARCHY ABLATION & COMBINED EVALUATION
    # -------------------------------------------------------------
    # We test combinations:
    # 1. Baseline: (A0, B0, D0)
    # 2. A-only: (A2, B0, D0)
    # 3. B-only: (B2, A0, D0)
    # 4. D-only: (A0, B0, D4)
    # 5. Best Combined: (A2, B2, D4)

    combinations = {
        "Baseline": {"scores_key": "baseline", "consensus_variant": "D0"},
        "A2_Geometry_Only": {"scores_key": "A2_euclidean", "consensus_variant": "D0"},
        "B2_Roughness_Gated_Only": {"scores_key": "B2_depth_gated", "consensus_variant": "D0"},
        "D4_Consensus_Only": {"scores_key": "baseline", "consensus_variant": "D4"},
        "Best_Combined_A2_B2_D4": {"scores_key": "combined_A2_B2", "consensus_variant": "D4"}
    }

    system_evaluation_summary = {}

    for combo_name, combo_cfg in combinations.items():
        sk_key = combo_cfg["scores_key"]
        c_var = combo_cfg["consensus_variant"]

        verdicts = []
        conf_matrix = {
            "crack": {"crack": 0, "chip": 0, "stain": 0, "other": 0, "review": 0, "normal": 0},
            "chip": {"crack": 0, "chip": 0, "stain": 0, "other": 0, "review": 0, "normal": 0},
            "stain": {"crack": 0, "chip": 0, "stain": 0, "other": 0, "review": 0, "normal": 0},
            "normal_benchmark": {"confirmed": 0, "review": 0, "normal": 0}
        }

        # Track 4 Stains and 3 Chips
        target_stains_status = {}
        target_chips_status = {}

        for c in all_evaluated_candidates:
            # Determine scores for this combination
            if sk_key == "combined_A2_B2":
                scores = {
                    "crack": c["expert_scores"]["baseline"]["crack"],
                    "chip": c["expert_scores"]["A2_euclidean"]["chip"] if c["optical_features"]["is_border"] else c["expert_scores"]["B2_depth_gated"]["chip"],
                    "stain": c["expert_scores"]["baseline"]["stain"],
                    "other": 0.0526
                }
            else:
                scores = c["expert_scores"][sk_key]

            st, cat, rule = eval_consensus_variants(
                scores=scores,
                align_status=c["align_status"],
                shape_feats=c["shape_features"],
                optical_feats=c["optical_features"],
                variant=c_var
            )

            gt_t = c["gt_type"]
            if gt_t in ["crack", "chip", "stain"]:
                if st == "CONFIRMED_DEFECT":
                    pred = cat.lower() if cat.lower() in ["crack", "chip", "stain"] else "other"
                    conf_matrix[gt_t][pred] += 1
                elif st == "NEEDS_HUMAN_REVIEW":
                    conf_matrix[gt_t]["review"] += 1
                else:
                    conf_matrix[gt_t]["normal"] += 1

                if c["gt_id"] in ["B1_01_front_stain_00", "B5_01_front_stain_00", "B14_01_front_stain_00", "B10_01_front_stain_00"]:
                    target_stains_status[c["gt_id"]] = {"verdict": st, "category": cat, "rule": rule}
                if c["gt_id"] in ["B1_03_left_chip_01", "B1_02_back_chip_01", "B10_01_front_chip_01"]:
                    target_chips_status[c["gt_id"]] = {"verdict": st, "category": cat, "rule": rule}
            else:
                # Normal benchmark
                if st == "CONFIRMED_DEFECT":
                    conf_matrix["normal_benchmark"]["confirmed"] += 1
                elif st == "NEEDS_HUMAN_REVIEW":
                    conf_matrix["normal_benchmark"]["review"] += 1
                else:
                    conf_matrix["normal_benchmark"]["normal"] += 1

        # Product-level verdict for 5 normal benchmark images
        per_norm_img = {}
        for norm_id in normal_img_map.keys():
            norm_cands = [c for c in all_evaluated_candidates if c["view"] == norm_id]
            norm_verdicts = []
            for nc in norm_cands:
                if sk_key == "combined_A2_B2":
                    sc = {
                        "crack": nc["expert_scores"]["baseline"]["crack"],
                        "chip": nc["expert_scores"]["A2_euclidean"]["chip"] if nc["optical_features"]["is_border"] else nc["expert_scores"]["B2_depth_gated"]["chip"],
                        "stain": nc["expert_scores"]["baseline"]["stain"],
                        "other": 0.0526
                    }
                else:
                    sc = nc["expert_scores"][sk_key]
                nst, _, _ = eval_consensus_variants(sc, nc["align_status"], nc["shape_features"], nc["optical_features"], c_var)
                norm_verdicts.append(nst)
            
            if any(v == "CONFIRMED_DEFECT" for v in norm_verdicts):
                img_verdict = "FAIL (REJECT)"
            elif any(v == "NEEDS_HUMAN_REVIEW" for v in norm_verdicts):
                img_verdict = "REVIEW"
            else:
                img_verdict = "PASS"
            per_norm_img[norm_id] = img_verdict

        system_evaluation_summary[combo_name] = {
            "confusion_matrix": conf_matrix,
            "target_stains": target_stains_status,
            "target_chips": target_chips_status,
            "normal_images_verdict": per_norm_img,
            "b22_status": per_norm_img.get("intact_17_B22_front", "UNKNOWN")
        }

    # -------------------------------------------------------------
    # SAVE ABLATION MASTER JSON
    # -------------------------------------------------------------
    out_master = {
        "metadata": {
            "title": "V3-D Expert and Consensus Offline Ablation Study",
            "mode": "READ-ONLY",
            "total_candidates": len(all_evaluated_candidates),
            "matched_dev_gts": len([c for c in all_evaluated_candidates if c["source"] == "DEV_GT"]),
            "normal_candidates": len(normal_all_cands)
        },
        "branch_A_geometry": ablation_A_results,
        "branch_B_roughness": ablation_B_results,
        "branch_C_discrimination": ablation_C_results,
        "branch_D_and_combined": system_evaluation_summary
    }

    out_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3d_expert_consensus_offline_ablation.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out_master, fp, indent=2)
    print(f"\n Master Ablation JSON saved successfully to: {out_path}")


if __name__ == "__main__":
    run_ablation_study()
