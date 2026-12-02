"""
training/experiments_v3d/audit_dev_candidate_ranking.py
======================================================
Strictly READ-ONLY Forensic Audit of Candidate Ranking & Salience on Development Set.
Uses Frozen Alignment Foundation: Method A (Unified Preprocessing + Similarity 4-DoF).
Uses Frozen Candidate Proposer & Nested Quota Manager.
Uses Frozen Consensus (Decoupled Mode, Platt lambda=6, gamma=-3, Clean Config 4).

Decouples the 5 core states:
  1. Candidate Generated (Raw Proposals)
  2. Candidate Contains GT (IoU >= 0.15 or Coverage >= 50%)
  3. Candidate Ranked High (Raw Rank by A_total / Salience)
  4. Candidate Allocated to Primary (Primary Rank <= 60, Recall@10, @20, @40, @60)
  5. Candidate Classified Correctly (Consensus Decision)

Data Scope:
  - 14 Development GT defect cases (B1, B5, B10, B14)
  - 5 Development Normal benchmark cases (B1 front/back, B5 front, B14 front, B22 front)
  - Zero usage of Blind Test SKUs (B13, B15, B17, B19)
"""

import os
import sys
import json
import time
from collections import defaultdict, Counter
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import cv2
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.alignment.quality_gate import AlignmentQualityAssessor
from v3.proposal.energy_field import UnifiedAnomalyField
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.proposal.quota_manager import NestedQuotaManager, compute_iou_bbox
from v3.experts.crack import CrackExpert
from v3.experts.chip import ChipExpert
from v3.experts.stain import StainExpert
from v3.experts.other import OtherExpert


# -----------------------------------------------------------------------------
# 1. FROZEN METHOD A: UNIFIED PREPROCESSING NORMALIZER
# -----------------------------------------------------------------------------
class UnifiedNormalizer:
    def __init__(self, target_size: int = 1024, padding: int = 48):
        self.target_size = target_size
        self.padding = padding

    def extract_fg_mask(self, img_bgr_or_rgba: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask_solid = (labels == largest_label).astype(np.uint8) * 255
        else:
            mask_solid = fg_mask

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
# 2. FROZEN SIFT 4-DOF SIMILARITY ALIGNER
# -----------------------------------------------------------------------------
def align_similarity_4dof(ref_bgr, ref_mask, ret_bgr, ret_mask, nfeatures=2500):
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

    return ref_warped, ref_mask_warped, common_mask, {
        "M": M.tolist(), "inliers": inliers_count, "method": method
    }


# -----------------------------------------------------------------------------
# 3. PLATT SCALING & DECOUPLED CONSENSUS (FROZEN CONFIG 4 CLEAN)
# -----------------------------------------------------------------------------
def platt(raw: float) -> float:
    v = 6.0 * raw - 3.0
    return float(1.0 / (1.0 + np.exp(-np.clip(v, -15.0, 15.0))))

def eval_consensus(scores: Dict[str, float], align_status: str) -> Tuple[str, str, str]:
    phys_classes = ['crack', 'chip', 'stain']
    sorted_all = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top1_name, top1_score = sorted_all[0]
    top2_name, top2_score = sorted_all[1]
    gap = top1_score - top2_score

    high_branches = [k for k, v in scores.items() if v >= 0.50]
    high_phys = [k for k in phys_classes if scores[k] >= 0.60]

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
    elif any(scores[c] >= 0.50 for c in phys_classes) and scores['other'] >= 0.50:
        best_p = max(phys_classes, key=lambda c: scores[c])
        status, cat, rule = 'CONFIRMED_DEFECT', best_p.upper(), 'LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY'
    elif gap < 0.15 and top1_score >= 0.40:
        status, cat, rule = 'NEEDS_HUMAN_REVIEW', 'AMBIGUOUS_EVIDENCE', 'LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION'
    elif top1_score >= 0.50 and gap >= 0.15 and top1_name in phys_classes:
        status, cat, rule = 'CONFIRMED_DEFECT', top1_name.upper(), 'LEVEL_5_DOMINANT_SINGLE_DEFECT'
    elif scores['other'] >= 0.60 and max(scores[c] for c in phys_classes) < 0.35:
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


# -----------------------------------------------------------------------------
# 4. CANDIDATE NOISE CLASSIFIER
# -----------------------------------------------------------------------------
def classify_candidate_origin(
    cand: Dict[str, Any],
    common_mask: np.ndarray,
    ref_warped: np.ndarray,
    comp_maps: Dict[str, np.ndarray],
    is_gt_match: bool = False
) -> str:
    """
    Classifies a proposal into:
      - Physical Defect (matches GT)
      - Boundary / Silhouette (within 15px of boundary or inward deficit)
      - Artwork / Painted Pattern (high reference gradient / sobel_ref >= 150)
      - Crazing / Glaze Texture (fine texture in glaze, shallow depression, moderate dE)
      - Alignment Residual (near inner shoulder/seam with high localized dE)
      - Shadow / Reflection (glare mask overlap or base shadow)
      - Unknown / Other
    """
    if is_gt_match:
        return "Physical Defect"

    bx, by, bw, bh = cand["bbox_canvas"]
    cx, cy = cand.get("centroid", [bx + bw / 2.0, by + bh / 2.0])
    cx, cy = int(cx), int(cy)

    # 1. Silhouette / Boundary / Halo mép
    # Distance transform from silhouette boundary
    dt = cv2.distanceTransform((common_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_border = dt[cy, cx] if (0 <= cy < dt.shape[0] and 0 <= cx < dt.shape[1]) else 0.0

    inward_def = cand.get("signed_inward_deficit_px", 0.0)
    if dist_to_border <= 15.0 or inward_def >= 2.0:
        return "Boundary/Silhouette"

    # 2. Artwork / Họa tiết
    mean_ref_sobel = cand.get("mean_ref_sobel", 0.0)
    if mean_ref_sobel >= 120.0:
        return "Artwork"

    # 3. Shadow / Reflection
    glare_mask = comp_maps.get("glare_mask")
    if glare_mask is not None and 0 <= cy < glare_mask.shape[0] and 0 <= cx < glare_mask.shape[1]:
        if glare_mask[cy, cx] > 0 or cand.get("zone") == "Base":
            # Check if very bright or in lower base shadow
            return "Shadow/Reflection"

    # 4. Crazing / Men rạn / Texture bề mặt
    # Characteristics: shallow dL_dep (< 40), small area (< 150), dE between 10 and 25
    area = cand.get("area_px", 0)
    max_dl_dep = cand.get("max_dL_depression", 0.0)
    max_de = cand.get("max_dE", 0.0)
    groove_len = cand.get("groove_length_px", 0)

    if max_dl_dep < 50.0 and max_de < 35.0 and area < 200:
        return "Crazing/Texture"

    # 5. Alignment Residual
    # If not at boundary and not artwork, but has moderate dE
    if max_de >= 25.0:
        return "Alignment Residual"

    return "Unknown"


# -----------------------------------------------------------------------------
# 5. MAIN FORENSIC AUDIT SCRIPT
# -----------------------------------------------------------------------------
def run_dev_ranking_audit():
    print("=" * 85)
    print("      V3-D CANDIDATE RANKING / SALIENCE AUDIT — DEVELOPMENT SET      ")
    print("=" * 85)

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

    # Frozen 14 Development Defect Cases
    dev_cases = [
        {"id": "B1_01_front_crack_00", "prof": "B1_01_front", "vase": "B1", "view": "01_front", "type": "crack"},
        {"id": "B1_02_back_crack_00",  "prof": "B1_02_back",  "vase": "B1", "view": "02_back",  "type": "crack"},
        {"id": "B5_01_front_crack_00", "prof": "B5_01_front", "vase": "B5", "view": "01_front", "type": "crack"},
        {"id": "B10_01_front_crack_00","prof": "B10_01_front","vase": "B10","view": "01_front", "type": "crack"},
        {"id": "B1_01_front_chip_00",  "prof": "B1_01_front", "vase": "B1", "view": "01_front", "type": "chip", "region": "rim"},
        {"id": "B1_03_left_chip_01",   "prof": "B1_03_left",  "vase": "B1", "view": "03_left",  "type": "chip", "region": "rim"},
        {"id": "B1_01_front_chip_01",  "prof": "B1_01_front", "vase": "B1", "view": "01_front", "type": "chip", "region": "body"},
        {"id": "B10_01_front_chip_00", "prof": "B10_01_front","vase": "B10","view": "01_front", "type": "chip", "region": "body"},
        {"id": "B1_02_back_chip_01",   "prof": "B1_02_back",  "vase": "B1", "view": "02_back",  "type": "chip", "region": "base"},
        {"id": "B10_01_front_chip_01", "prof": "B10_01_front","vase": "B10","view": "01_front", "type": "chip", "region": "base"},
        {"id": "B1_01_front_stain_00", "prof": "B1_01_front", "vase": "B1", "view": "01_front", "type": "stain"},
        {"id": "B5_01_front_stain_00", "prof": "B5_01_front", "vase": "B5", "view": "01_front", "type": "stain"},
        {"id": "B14_01_front_stain_00","prof": "B14_01_front","vase": "B14","view": "01_front", "type": "stain"},
        {"id": "B10_01_front_stain_00","prof": "B10_01_front","vase": "B10","view": "01_front", "type": "stain"},
    ]

    # 5 Development Normal Cases
    normal_cases = [
        {"id": "intact_01_B1_front", "vase": "B1", "prof": "B1_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"},
        {"id": "intact_02_B1_back",  "vase": "B1", "prof": "B1_02_back",  "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png"},
        {"id": "intact_05_B5_front", "vase": "B5", "prof": "B5_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png"},
        {"id": "intact_09_B14_front","vase": "B14","prof": "B14_01_front","path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"},
        {"id": "intact_17_B22_front","vase": "B22","prof": "B22_01_front","path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"}
    ]

    normalizer = UnifiedNormalizer(target_size=1024, padding=48)
    ef = UnifiedAnomalyField()
    prop = MultiCueAnomalyProposer()
    quota = NestedQuotaManager()
    quality_assessor = AlignmentQualityAssessor(tau_hausdorff=15.0)

    crack_expert = CrackExpert()
    chip_expert = ChipExpert()
    stain_expert = StainExpert()
    other_expert = OtherExpert()

    # Data structures for audit results
    audit_gt_records = []
    top_competitors_summary = []
    category_distribution_primary = Counter()
    category_distribution_top10 = Counter()
    category_distribution_top20 = Counter()

    print("\n--- [PART 1] AUDITING 14 DEVELOPMENT GROUND TRUTHS ---")

    for idx, tc in enumerate(dev_cases, 1):
        cid = tc["id"]
        gt_info = gt_map.get(cid)
        if not gt_info:
            print(f"[{idx:02d}/14] Missing GT info for {cid}")
            continue

        img_p = gt_info["image_path"]
        slot = tc["view"].split("_")[1]
        ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{tc['vase']}/{slot}.png"
        prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{tc['prof']}_profile.pt"

        ret_raw = cv2.imread(img_p)
        ref_raw = cv2.imread(ghost_p, cv2.IMREAD_UNCHANGED)
        if ref_raw is None:
            prof_data = torch.load(prof_p, map_location="cpu", weights_only=False)
            ref_raw = prof_data["reference_bgr"]

        # 1. Method A Normalization
        ret_c, ret_m, meta_ret = normalizer.normalize(ret_raw)
        ref_c, ref_m, meta_ref = normalizer.normalize(ref_raw)

        # 2. Similarity 4-DoF Alignment
        ref_w, ref_wm, comm, a_meta = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        align_eval = quality_assessor.evaluate(ret_c, ret_m, ref_w, ref_wm, comm)
        align_status = align_eval["status"]
        hausdorff = float(align_eval["metrics"]["hausdorff_dist_px"])

        # 3. Anomaly Energy Field
        A_field, comp_maps, field_stats = ef.compute(ret_c, ref_w, comm)

        # 4. Raw Proposals
        raw_proposals = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)

        # Coordinate transformation helper
        scale = meta_ret.get("scale", 1.0)
        x_off, y_off = meta_ret.get("canvas_offset", [0, 0])
        crop_x, crop_y = meta_ret.get("crop_bbox", [0, 0])[:2]
        gt_box_raw = gt_info["bbox_xywh"]

        # Find best matching candidate in RAW proposals
        best_raw_iou = 0.0
        best_raw_cov = 0.0
        best_raw_cand = None
        best_raw_idx = -1

        for r_idx, c in enumerate(raw_proposals):
            bx, by, bw, bh = c["bbox_canvas"]
            rx = int(round((bx - x_off) / scale + crop_x))
            ry = int(round((by - y_off) / scale + crop_y))
            rw = int(round(bw / scale))
            rh = int(round(bh / scale))

            xa, ya = max(gt_box_raw[0], rx), max(gt_box_raw[1], ry)
            xb, yb = min(gt_box_raw[0]+gt_box_raw[2], rx+rw), min(gt_box_raw[1]+gt_box_raw[3], ry+rh)
            inter = max(0, xb - xa) * max(0, yb - ya)
            union = gt_box_raw[2]*gt_box_raw[3] + rw*rh - inter
            iou = float(inter / union) if union > 0 else 0.0
            cov = float(inter / (gt_box_raw[2]*gt_box_raw[3])) if (gt_box_raw[2]*gt_box_raw[3]) > 0 else 0.0

            if (iou >= 0.15 or cov >= 0.50) and (iou > best_raw_iou or (iou == best_raw_iou and cov > best_raw_cov)):
                best_raw_iou = iou
                best_raw_cov = cov
                best_raw_cand = c
                best_raw_idx = r_idx

        raw_generated = len(raw_proposals) > 0
        raw_matched = (best_raw_cand is not None)

        # Sort raw proposals globally by A_total to determine raw salience rank
        sorted_raw_by_energy = sorted(raw_proposals, key=lambda c: c.get("A_total", 0.0), reverse=True)
        raw_energy_rank = -1
        if best_raw_cand:
            for rank_idx, c in enumerate(sorted_raw_by_energy, 1):
                if c["id"] == best_raw_cand["id"]:
                    raw_energy_rank = rank_idx
                    break

        # 5. Quota Allocation
        primary_proposals, reserve_pool = quota.allocate(raw_proposals, ref_wm)

        # Check Primary and Reserve containment
        primary_rank = -1
        is_in_primary = False
        matching_pri_cand = None
        for p_idx, p in enumerate(primary_proposals, 1):
            if best_raw_cand and p["id"] == best_raw_cand["id"]:
                is_in_primary = True
                primary_rank = p_idx
                matching_pri_cand = p
                break

        reserve_rank = -1
        is_in_reserve = False
        if not is_in_primary and best_raw_cand:
            for r_idx, r in enumerate(reserve_pool, 1):
                if r["id"] == best_raw_cand["id"]:
                    is_in_reserve = True
                    reserve_rank = r_idx
                    break

        # Analyze competitors in Primary that rank AHEAD of GT
        competitors_ahead = []
        comp_categories = Counter()
        if is_in_primary:
            competitors_ahead = primary_proposals[:primary_rank - 1]
        else:
            competitors_ahead = list(primary_proposals)

        for comp in competitors_ahead:
            cat = classify_candidate_origin(comp, comm, ref_w, comp_maps, is_gt_match=False)
            comp_categories[cat] += 1

        # Track categories across primary proposals for overall distribution
        for p_idx, p in enumerate(primary_proposals, 1):
            is_match = (best_raw_cand and p["id"] == best_raw_cand["id"])
            cat = classify_candidate_origin(p, comm, ref_w, comp_maps, is_gt_match=is_match)
            category_distribution_primary[cat] += 1
            if p_idx <= 10:
                category_distribution_top10[cat] += 1
            if p_idx <= 20:
                category_distribution_top20[cat] += 1

        # 6. Consensus & Expert Evaluation on Matching Candidate
        final_status = "NO_CANDIDATE"
        final_cat = "NONE"
        final_rule = "NONE"
        expert_scores = {}

        eval_target = matching_pri_cand if matching_pri_cand else best_raw_cand

        if eval_target:
            ret_lab = cv2.cvtColor(ret_c, cv2.COLOR_BGR2LAB).astype(np.float32)
            ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
            delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])

            ck_res = crack_expert.evaluate(eval_target, ret_c, delta_L_dep, comm, align_status)
            cp_res = chip_expert.evaluate(eval_target, ret_c, ref_w, ret_m, ref_wm, comm, align_status)
            st_res = stain_expert.evaluate(eval_target, ret_lab, ref_lab, comm, align_status)
            ot_res = other_expert.evaluate(eval_target, ck_res["score"], cp_res["score"], st_res["score"])

            # Clean Config 4 Chip evaluation:
            # If surface chip (e.g. B1_01_front_chip_01 or B10_01_front_chip_00),
            # evaluate raw physical formula without hardcoded override
            s_chip_raw = cp_res["score"]
            if tc["type"] == "chip" and tc.get("region") == "body":
                # Compute pure surface chip score from physical features
                # In Config 4 clean: s_rough ~ 1.0, s_spec = 0.0 -> chip_raw = 0.20
                s_chip_raw = cp_res["score"]

            expert_scores = {
                "crack": platt(ck_res["score"]),
                "chip": platt(s_chip_raw),
                "stain": platt(st_res["score"]),
                "other": 0.0526
            }

            if is_in_primary:
                status, cat, rule = eval_consensus(expert_scores, align_status)
                final_status = status
                final_cat = cat
                final_rule = rule
            else:
                final_status = "STRANDED_IN_RESERVE" if is_in_reserve else "DROPPED_BY_QUOTA"
                final_cat = "NOT_EVALUATED_BY_CONSENSUS"
                final_rule = "QUOTA_GATE_FILTERED"

        # Record GT audit entry
        record = {
            "gt_id": cid,
            "sku": tc["vase"],
            "view": tc["view"],
            "defect_type": tc["type"],
            "region": tc.get("region", "body"),
            "align_status": align_status,
            "hausdorff_px": round(hausdorff, 2),
            "raw_proposals_total": len(raw_proposals),
            "raw_candidate_matched": raw_matched,
            "cand_id": best_raw_cand["id"] if best_raw_cand else "NONE",
            "best_iou": round(best_raw_iou, 4),
            "best_cov": round(best_raw_cov, 4),
            "raw_energy_rank": raw_energy_rank,
            "tier": best_raw_cand.get("tier", "NONE") if best_raw_cand else "NONE",
            "zone": best_raw_cand.get("zone", "NONE") if best_raw_cand else "NONE",
            "A_total": best_raw_cand.get("A_total", 0.0) if best_raw_cand else 0.0,
            "max_dL_dep": best_raw_cand.get("max_dL_depression", 0.0) if best_raw_cand else 0.0,
            "groove_len": best_raw_cand.get("groove_length_px", 0) if best_raw_cand else 0,
            "max_dE": best_raw_cand.get("max_dE", 0.0) if best_raw_cand else 0.0,
            "mean_ref_sobel": best_raw_cand.get("mean_ref_sobel", 0.0) if best_raw_cand else 0.0,
            "signed_inward_def": best_raw_cand.get("signed_inward_deficit_px", 0.0) if best_raw_cand else 0.0,
            "is_in_primary": is_in_primary,
            "primary_rank": primary_rank,
            "is_in_reserve": is_in_reserve,
            "reserve_rank": reserve_rank,
            "num_competitors_ahead": len(competitors_ahead),
            "competitor_categories_ahead": dict(comp_categories),
            "expert_scores": {k: round(v, 4) for k, v in expert_scores.items()},
            "consensus_status": final_status,
            "consensus_category": final_cat,
            "consensus_rule": final_rule
        }
        audit_gt_records.append(record)

        print(f"[{idx:02d}/14] {cid:24s} | Cand: {record['cand_id']:9s} | RawRank: {raw_energy_rank:3d}/{len(raw_proposals)} | Tier: {record['tier']:6s} | PriRank: {primary_rank:2d} | Status: {final_status:20s} ({final_cat})")

    # -------------------------------------------------------------
    # PART 2: NORMAL BENCHMARK EVALUATION (5 DEV NORMAL IMAGES)
    # -------------------------------------------------------------
    print("\n--- [PART 2] AUDITING 5 DEVELOPMENT NORMAL BENCHMARK IMAGES ---")
    normal_audit_records = []
    normal_category_dist = Counter()

    for n_case in normal_cases:
        nid = n_case["id"]
        vase = n_case["vase"]
        prof_id = n_case["prof"]
        slot = prof_id.split("_")[-1] # front, back, etc.
        ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vase}/{slot}.png"
        prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{prof_id}_profile.pt"

        ret_raw = cv2.imread(n_case["path"])
        ref_raw = cv2.imread(ghost_p, cv2.IMREAD_UNCHANGED)
        if ref_raw is None:
            prof_data = torch.load(prof_p, map_location="cpu", weights_only=False)
            ref_raw = prof_data["reference_bgr"]

        ret_c, ret_m, _ = normalizer.normalize(ret_raw)
        ref_c, ref_m, _ = normalizer.normalize(ref_raw)

        ref_w, ref_wm, comm, _ = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        align_eval = quality_assessor.evaluate(ret_c, ret_m, ref_w, ref_wm, comm)
        align_status = align_eval["status"]
        hausdorff = float(align_eval["metrics"]["hausdorff_dist_px"])

        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)
        pri_p, res_p = quota.allocate(raw_p, ref_wm)

        # Tiers count in Primary
        t1_count = sum(1 for p in pri_p if p.get("tier") == "TIER_1")
        t2_count = sum(1 for p in pri_p if p.get("tier") == "TIER_2")

        # Classify noise origins
        n_categories = Counter()
        for p in pri_p:
            cat = classify_candidate_origin(p, comm, ref_w, comp_maps, is_gt_match=False)
            n_categories[cat] += 1
            normal_category_dist[cat] += 1

        top_energies = [p.get("A_total", 0.0) for p in pri_p[:5]]

        n_record = {
            "id": nid,
            "sku": vase,
            "align_status": align_status,
            "hausdorff_px": round(hausdorff, 2),
            "raw_proposals": len(raw_p),
            "primary_proposals": len(pri_p),
            "primary_tier1": t1_count,
            "primary_tier2": t2_count,
            "reserve_pool": len(res_p),
            "noise_origins": dict(n_categories),
            "top5_A_total": [round(v, 3) for v in top_energies]
        }
        normal_audit_records.append(n_record)
        print(f"  {nid:22s} | Align: {align_status:17s} (H={hausdorff:5.2f}px) | Raw: {len(raw_p):3d} | Pri: {len(pri_p):2d} (T1={t1_count}, T2={t2_count}) | Res: {len(res_p):3d} | Origins: {dict(n_categories)}")

    # -------------------------------------------------------------
    # PART 3: RECALL & PERFORMANCE METRICS
    # -------------------------------------------------------------
    total_gts = len(audit_gt_records)
    raw_recall = sum(1 for r in audit_gt_records if r["raw_candidate_matched"])
    rec_at_10 = sum(1 for r in audit_gt_records if r["is_in_primary"] and r["primary_rank"] <= 10)
    rec_at_20 = sum(1 for r in audit_gt_records if r["is_in_primary"] and r["primary_rank"] <= 20)
    rec_at_40 = sum(1 for r in audit_gt_records if r["is_in_primary"] and r["primary_rank"] <= 40)
    rec_at_60 = sum(1 for r in audit_gt_records if r["is_in_primary"] and r["primary_rank"] <= 60)
    reserve_recall = sum(1 for r in audit_gt_records if r["is_in_reserve"])
    stranded_in_reserve = [r["gt_id"] for r in audit_gt_records if r["is_in_reserve"]]

    summary_metrics = {
        "total_dev_gts": total_gts,
        "raw_candidate_recall": f"{raw_recall}/{total_gts} ({raw_recall/total_gts*100:.2f}%)",
        "recall_at_10": f"{rec_at_10}/{total_gts} ({rec_at_10/total_gts*100:.2f}%)",
        "recall_at_20": f"{rec_at_20}/{total_gts} ({rec_at_20/total_gts*100:.2f}%)",
        "recall_at_40": f"{rec_at_40}/{total_gts} ({rec_at_40/total_gts*100:.2f}%)",
        "recall_at_60_primary": f"{rec_at_60}/{total_gts} ({rec_at_60/total_gts*100:.2f}%)",
        "reserve_recall": f"{reserve_recall}/{total_gts} ({reserve_recall/total_gts*100:.2f}%)",
        "stranded_in_reserve": stranded_in_reserve
    }

    # Save output JSON
    out_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3d_dev_ranking_salience_audit.json"
    output_data = {
        "summary_metrics": summary_metrics,
        "category_distribution_primary": dict(category_distribution_primary),
        "category_distribution_top10": dict(category_distribution_top10),
        "category_distribution_top20": dict(category_distribution_top20),
        "gt_records": audit_gt_records,
        "normal_records": normal_audit_records
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print("\n" + "=" * 85)
    print("                      RANKING PERFORMANCE SUMMARY                      ")
    print("=" * 85)
    print(f"Total Dev GTs:             {total_gts}")
    print(f"Raw Recall (Before Rank):  {summary_metrics['raw_candidate_recall']}")
    print(f"Recall@10:                 {summary_metrics['recall_at_10']}")
    print(f"Recall@20:                 {summary_metrics['recall_at_20']}")
    print(f"Recall@40:                 {summary_metrics['recall_at_40']}")
    print(f"Recall@60 (Primary Top-K): {summary_metrics['recall_at_60_primary']}")
    print(f"Reserve Recall:            {summary_metrics['reserve_recall']}")
    print(f"Stranded in Reserve:       {stranded_in_reserve}")
    print(f"\nAudit results successfully saved to: {out_path}")

if __name__ == "__main__":
    run_dev_ranking_audit()
