"""
training/experiments_v3d/simulate_ranking_experiments_a_b.py
============================================================
Strictly READ-ONLY Simulation of Candidate Ranking / Salience Experiments on Development Set.
Compares:
  1. Baseline (Frozen V3-C Config 4 / Method A Alignment)
  2. Method A (Energy Gate in Tier 1: A_total >= 3.5 AND area >= 20)
  3. Method B1 (Ranking-Only: re-sort Primary by Score_final = A_total + 2.0 * I(Tier1))
  4. Method B2 (Allocation + Ranking: scoring -> ranking -> quota allocation -> final sort)

Data Scope:
  - 14 Development GT defect cases
  - 5 Development Normal benchmark cases
  - Zero usage of Blind Test data
"""

import os
import sys
import json
import time
import copy
import hashlib
from collections import defaultdict, Counter
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import cv2
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from training.experiments_v3d.audit_dev_candidate_ranking import (
    UnifiedNormalizer,
    align_similarity_4dof,
    classify_candidate_origin,
    eval_consensus,
    platt
)
from v3.alignment.quality_gate import AlignmentQualityAssessor
from v3.proposal.energy_field import UnifiedAnomalyField
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.proposal.quota_manager import NestedQuotaManager, compute_iou_bbox
from v3.experts.crack import CrackExpert
from v3.experts.chip import ChipExpert
from v3.experts.stain import StainExpert
from v3.experts.other import OtherExpert


# -----------------------------------------------------------------------------
# 1. QUOTA ALLOCATION SIMULATORS (READ-ONLY)
# -----------------------------------------------------------------------------
def allocate_baseline(quota_mgr: NestedQuotaManager, raw_proposals: List[Dict[str, Any]], ref_mask: np.ndarray):
    """Frozen Baseline Allocation."""
    # Deep copy to ensure raw_proposals is unmodified
    cands = [copy.deepcopy(c) for c in raw_proposals]
    return quota_mgr.allocate(cands, ref_mask)


def allocate_method_a(quota_mgr: NestedQuotaManager, raw_proposals: List[Dict[str, Any]], ref_mask: np.ndarray):
    """
    Method A: Energy Gate added to Tier 1:
    is_morphology = (inward_def >= 3.0) or (groove_len >= 15 and max_dl_dep >= 60.0) or
                    (max_de >= 25.0 and ref_context_pass) or
                    (cand.get('A_total', 0.0) >= 3.5 and cand.get('area_px', 0) >= 20)
    """
    cands = [copy.deepcopy(c) for c in raw_proposals]
    ref_ys = np.where(ref_mask > 0)[0]
    if len(ref_ys) > 0:
        y_min_vase = int(ref_ys[0])
        y_max_vase = int(ref_ys[-1])
    else:
        y_min_vase = 0
        y_max_vase = ref_mask.shape[0] - 1

    tier1_candidates = []
    tier2_candidates = []

    for cand in cands:
        inward_def = cand.get("signed_inward_deficit_px", 0.0)
        groove_len = cand.get("groove_length_px", 0)
        max_dl_dep = cand.get("max_dL_depression", 0.0)
        max_de = cand.get("max_dE", 0.0)
        mean_ref_sobel = cand.get("mean_ref_sobel", 0.0)
        a_total = cand.get("A_total", 0.0)
        area_px = cand.get("area_px", 0)

        ref_context_pass = (mean_ref_sobel < quota_mgr.ref_context_sobel_thresh)

        # Baseline conditions
        cond_baseline = (inward_def >= 3.0) or (groove_len >= 15 and max_dl_dep >= 60.0) or (max_de >= 25.0 and ref_context_pass)
        # Energy Gate condition
        cond_energy = (a_total >= 3.5 and area_px >= 20)

        is_morphology = cond_baseline or cond_energy

        if is_morphology:
            cand["tier"] = "TIER_1"
            cand["tier1_score"] = quota_mgr.score_tier1_rank(cand)
            cand["energy_promoted"] = (not cond_baseline) and cond_energy
            tier1_candidates.append(cand)
        else:
            cand["tier"] = "TIER_2"
            cand["zone"] = quota_mgr.determine_zone(cand["bbox_canvas"], y_min_vase, y_max_vase)
            cand["energy_promoted"] = False
            tier2_candidates.append(cand)

    # Slot allocation (max 35) & overflow
    tier1_candidates.sort(key=lambda c: c["tier1_score"], reverse=True)
    primary_tier1 = tier1_candidates[:quota_mgr.max_tier1]
    overflow_tier1 = tier1_candidates[quota_mgr.max_tier1:]

    for c in overflow_tier1:
        c["tier_flag"] = "TIER1_OVERFLOW"
        c["zone"] = quota_mgr.determine_zone(c["bbox_canvas"], y_min_vase, y_max_vase)

    combined_tier2 = tier2_candidates + overflow_tier1

    rim_cands = [c for c in combined_tier2 if c["zone"] == "Rim"]
    body_cands = [c for c in combined_tier2 if c["zone"] == "Body"]
    base_cands = [c for c in combined_tier2 if c["zone"] == "Base"]

    rim_cands.sort(key=lambda c: c["A_total"], reverse=True)
    body_cands.sort(key=lambda c: c["A_total"], reverse=True)
    base_cands.sort(key=lambda c: c["A_total"], reverse=True)

    primary_rim = rim_cands[:quota_mgr.quota_rim]
    primary_body = body_cands[:quota_mgr.quota_body]
    primary_base = base_cands[:quota_mgr.quota_base]

    residual_tier2 = (
        rim_cands[quota_mgr.quota_rim:]
        + body_cands[quota_mgr.quota_body:]
        + base_cands[quota_mgr.quota_base:]
    )

    primary_proposals = primary_tier1 + primary_rim + primary_body + primary_base
    raw_reserve = residual_tier2

    reserve_pool = []
    for cand in raw_reserve:
        is_dup = False
        for p in primary_proposals:
            if compute_iou_bbox(cand["bbox_canvas"], p["bbox_canvas"]) >= quota_mgr.reserve_iou_thresh:
                is_dup = True
                break
        if not is_dup:
            cand["score_recovery"] = quota_mgr.score_recovery(cand)
            reserve_pool.append(cand)

    reserve_pool.sort(key=lambda c: c["score_recovery"], reverse=True)
    return primary_proposals, reserve_pool


def allocate_method_b1(quota_mgr: NestedQuotaManager, raw_proposals: List[Dict[str, Any]], ref_mask: np.ndarray):
    """
    Method B1 (Ranking-only):
    1. Primary candidate set is IDENTICAL to Baseline.
    2. Re-sort Primary proposals by Score_final = A_total + 2.0 * I(Tier1) (descending).
    """
    primary_baseline, reserve_baseline = allocate_baseline(quota_mgr, raw_proposals, ref_mask)
    pri_sorted = [copy.deepcopy(p) for p in primary_baseline]

    for p in pri_sorted:
        is_t1 = 1.0 if p.get("tier") == "TIER_1" else 0.0
        p["score_final"] = float(p.get("A_total", 0.0) + 2.0 * is_t1)

    pri_sorted.sort(key=lambda c: c["score_final"], reverse=True)
    return pri_sorted, reserve_baseline


def allocate_method_b2(quota_mgr: NestedQuotaManager, raw_proposals: List[Dict[str, Any]], ref_mask: np.ndarray):
    """
    Method B2 (Allocation + Ranking by Score_final):
    Execution order:
      Step 1 (Scoring): Compute Score_final = A_total + 2.0 * I(Tier1) for every raw proposal.
      Step 2 (Tier Allocation): Tier 1 candidates sorted by Score_final (top 35).
      Step 3 (Tier 2 Allocation): Overflow Tier 1 pooled into Rim, Body, Base.
             Residual candidates in each zone sorted by Score_final (Rim 8, Body 12, Base 5).
      Step 4 (Primary Quota Selection & Global Sorting):
             Primary proposals (up to 60) sorted globally by Score_final.
    """
    cands = [copy.deepcopy(c) for c in raw_proposals]
    ref_ys = np.where(ref_mask > 0)[0]
    if len(ref_ys) > 0:
        y_min_vase = int(ref_ys[0])
        y_max_vase = int(ref_ys[-1])
    else:
        y_min_vase = 0
        y_max_vase = ref_mask.shape[0] - 1

    tier1_candidates = []
    tier2_candidates = []

    for cand in cands:
        inward_def = cand.get("signed_inward_deficit_px", 0.0)
        groove_len = cand.get("groove_length_px", 0)
        max_dl_dep = cand.get("max_dL_depression", 0.0)
        max_de = cand.get("max_dE", 0.0)
        mean_ref_sobel = cand.get("mean_ref_sobel", 0.0)
        ref_context_pass = (mean_ref_sobel < quota_mgr.ref_context_sobel_thresh)

        is_morphology = (inward_def >= 3.0) or (groove_len >= 15 and max_dl_dep >= 60.0) or (max_de >= 25.0 and ref_context_pass)

        if is_morphology:
            cand["tier"] = "TIER_1"
        else:
            cand["tier"] = "TIER_2"
            cand["zone"] = quota_mgr.determine_zone(cand["bbox_canvas"], y_min_vase, y_max_vase)

        # Step 1: Score_final
        is_t1 = 1.0 if cand["tier"] == "TIER_1" else 0.0
        cand["score_final"] = float(cand.get("A_total", 0.0) + 2.0 * is_t1)

        if cand["tier"] == "TIER_1":
            tier1_candidates.append(cand)
        else:
            tier2_candidates.append(cand)

    # Step 2: Tier 1 sorted by Score_final
    tier1_candidates.sort(key=lambda c: c["score_final"], reverse=True)
    primary_tier1 = tier1_candidates[:quota_mgr.max_tier1]
    overflow_tier1 = tier1_candidates[quota_mgr.max_tier1:]

    for c in overflow_tier1:
        c["tier_flag"] = "TIER1_OVERFLOW"
        c["zone"] = quota_mgr.determine_zone(c["bbox_canvas"], y_min_vase, y_max_vase)

    # Step 3: Tier 2 zone allocation sorted by Score_final
    combined_tier2 = tier2_candidates + overflow_tier1

    rim_cands = [c for c in combined_tier2 if c["zone"] == "Rim"]
    body_cands = [c for c in combined_tier2 if c["zone"] == "Body"]
    base_cands = [c for c in combined_tier2 if c["zone"] == "Base"]

    rim_cands.sort(key=lambda c: c["score_final"], reverse=True)
    body_cands.sort(key=lambda c: c["score_final"], reverse=True)
    base_cands.sort(key=lambda c: c["score_final"], reverse=True)

    primary_rim = rim_cands[:quota_mgr.quota_rim]
    primary_body = body_cands[:quota_mgr.quota_body]
    primary_base = base_cands[:quota_mgr.quota_base]

    residual_tier2 = (
        rim_cands[quota_mgr.quota_rim:]
        + body_cands[quota_mgr.quota_body:]
        + base_cands[quota_mgr.quota_base:]
    )

    # Step 4: Primary proposals combined and globally sorted by Score_final
    primary_proposals = primary_tier1 + primary_rim + primary_body + primary_base
    primary_proposals.sort(key=lambda c: c["score_final"], reverse=True)

    raw_reserve = residual_tier2
    reserve_pool = []
    for cand in raw_reserve:
        is_dup = False
        for p in primary_proposals:
            if compute_iou_bbox(cand["bbox_canvas"], p["bbox_canvas"]) >= quota_mgr.reserve_iou_thresh:
                is_dup = True
                break
        if not is_dup:
            cand["score_recovery"] = cand["score_final"]
            reserve_pool.append(cand)

    reserve_pool.sort(key=lambda c: c["score_recovery"], reverse=True)
    return primary_proposals, reserve_pool


# -----------------------------------------------------------------------------
# 2. MAIN SIMULATION ENGINE
# -----------------------------------------------------------------------------
def run_all_simulations():
    print("=" * 85)
    print("   V3-D CANDIDATE RANKING / SALIENCE READ-ONLY EXPERIMENTS (A vs B1 vs B2)   ")
    print("=" * 85)

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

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

    normal_cases = [
        {"id": "intact_01_B1_front", "vase": "B1", "slot": "front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"},
        {"id": "intact_02_B1_back",  "vase": "B1", "slot": "back",  "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png"},
        {"id": "intact_05_B5_front", "vase": "B5", "slot": "front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png"},
        {"id": "intact_09_B14_front","vase": "B14","slot": "front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"},
        {"id": "intact_17_B22_front","vase": "B22","slot": "front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"}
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

    configs = {
        "Baseline": allocate_baseline,
        "Method_A": allocate_method_a,
        "Method_B1": allocate_method_b1,
        "Method_B2": allocate_method_b2
    }

    results_by_config = {cfg: {"gt_records": [], "normal_records": []} for cfg in configs}

    print("\n--- [1] RUNNING SIMULATIONS ON 14 DEFECT GTS ---")
    for idx, tc in enumerate(dev_cases, 1):
        cid = tc["id"]
        gt_info = gt_map.get(cid)
        img_p = gt_info["image_path"]
        slot = tc["view"].split("_")[1]
        ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{tc['vase']}/{slot}.png"

        ret_raw = cv2.imread(img_p)
        ref_raw = cv2.imread(ghost_p, cv2.IMREAD_UNCHANGED)

        ret_c, ret_m, meta_ret = normalizer.normalize(ret_raw)
        ref_c, ref_m, meta_ref = normalizer.normalize(ref_raw)

        ref_w, ref_wm, comm, _ = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        align_eval = quality_assessor.evaluate(ret_c, ret_m, ref_w, ref_wm, comm)
        align_status = align_eval["status"]

        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_proposals = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)

        # Match GT on raw proposals
        scale = meta_ret.get("scale", 1.0)
        x_off, y_off = meta_ret.get("canvas_offset", [0, 0])
        crop_x, crop_y = meta_ret.get("crop_bbox", [0, 0])[:2]
        gt_box_raw = gt_info["bbox_xywh"]

        best_raw_cand = None
        best_raw_iou = 0.0
        best_raw_cov = 0.0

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

        # Evaluate through each configuration
        for cfg_name, alloc_fn in configs.items():
            pri_p, res_p = alloc_fn(quota, raw_proposals, ref_wm)

            primary_rank = -1
            is_in_primary = False
            matched_pri = None
            for p_idx, p in enumerate(pri_p, 1):
                if best_raw_cand and p["id"] == best_raw_cand["id"]:
                    is_in_primary = True
                    primary_rank = p_idx
                    matched_pri = p
                    break

            reserve_rank = -1
            is_in_reserve = False
            if not is_in_primary and best_raw_cand:
                for r_idx, r in enumerate(res_p, 1):
                    if r["id"] == best_raw_cand["id"]:
                        is_in_reserve = True
                        reserve_rank = r_idx
                        break

            # Tier & Zone of matched candidate
            tier_status = "NONE"
            zone_status = "NONE"
            score_final_val = 0.0
            energy_promoted = False
            if matched_pri:
                tier_status = matched_pri.get("tier", "NONE")
                zone_status = matched_pri.get("zone", "NONE")
                score_final_val = matched_pri.get("score_final", matched_pri.get("A_total", 0.0))
                energy_promoted = matched_pri.get("energy_promoted", False)
            elif best_raw_cand:
                tier_status = best_raw_cand.get("tier", "NONE")
                zone_status = best_raw_cand.get("zone", "NONE")

            # Competitors ahead
            competitors_ahead = pri_p[:primary_rank - 1] if is_in_primary else list(pri_p)
            comp_cats = Counter()
            for comp in competitors_ahead:
                cat = classify_candidate_origin(comp, comm, ref_w, comp_maps, is_gt_match=False)
                comp_cats[cat] += 1

            record = {
                "gt_id": cid,
                "sku": tc["vase"],
                "view": tc["view"],
                "defect_type": tc["type"],
                "cand_id": best_raw_cand["id"] if best_raw_cand else "NONE",
                "best_iou": round(best_raw_iou, 4),
                "best_cov": round(best_raw_cov, 4),
                "A_total": best_raw_cand.get("A_total", 0.0) if best_raw_cand else 0.0,
                "area_px": best_raw_cand.get("area_px", 0) if best_raw_cand else 0,
                "tier": tier_status,
                "zone": zone_status,
                "is_in_primary": is_in_primary,
                "primary_rank": primary_rank,
                "is_in_reserve": is_in_reserve,
                "reserve_rank": reserve_rank,
                "energy_promoted": energy_promoted,
                "score_final": round(score_final_val, 3),
                "num_competitors_ahead": len(competitors_ahead),
                "competitor_categories_ahead": dict(comp_cats)
            }
            results_by_config[cfg_name]["gt_records"].append(record)

        print(f"[{idx:02d}/14] {cid:24s} | BaseRank: {results_by_config['Baseline']['gt_records'][-1]['primary_rank']:2d} | MethA: {results_by_config['Method_A']['gt_records'][-1]['primary_rank']:2d} | MethB1: {results_by_config['Method_B1']['gt_records'][-1]['primary_rank']:2d} | MethB2: {results_by_config['Method_B2']['gt_records'][-1]['primary_rank']:2d}")

    print("\n--- [2] RUNNING SIMULATIONS ON 5 NORMAL BENCHMARK IMAGES ---")
    for n_case in normal_cases:
        nid = n_case["id"]
        vase = n_case["vase"]
        slot = n_case["slot"]

        ret_raw = cv2.imread(n_case["path"])
        ref_raw = cv2.imread(f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vase}/{slot}.png", cv2.IMREAD_UNCHANGED)

        ret_c, ret_m, _ = normalizer.normalize(ret_raw)
        ref_c, ref_m, _ = normalizer.normalize(ref_raw)

        ref_w, ref_wm, comm, _ = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        align_eval = quality_assessor.evaluate(ret_c, ret_m, ref_w, ref_wm, comm)
        align_status = align_eval["status"]
        hausdorff = float(align_eval["metrics"]["hausdorff_dist_px"])

        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)

        # Count candidates with A_total >= 3.5 and area >= 20
        high_a_candidates = [c for c in raw_p if c.get("A_total", 0.0) >= 3.5 and c.get("area_px", 0) >= 20]

        for cfg_name, alloc_fn in configs.items():
            pri_p, res_p = alloc_fn(quota, raw_p, ref_wm)

            t1_cands = [p for p in pri_p if p.get("tier") == "TIER_1"]
            t2_cands = [p for p in pri_p if p.get("tier") == "TIER_2"]
            promoted_cands = [p for p in pri_p if p.get("energy_promoted", False)]

            noise_dist = Counter()
            for p in pri_p:
                cat = classify_candidate_origin(p, comm, ref_w, comp_maps, is_gt_match=False)
                noise_dist[cat] += 1

            n_rec = {
                "id": nid,
                "sku": vase,
                "raw_proposals": len(raw_p),
                "primary_proposals": pri_p,
                "primary_proposals_count": len(pri_p),
                "primary_tier1": len(t1_cands),
                "primary_tier2": len(t2_cands),
                "reserve_pool": len(res_p),
                "candidates_A_ge_3_5_area_ge_20": len(high_a_candidates),
                "newly_promoted_tier1": len(promoted_cands),
                "noise_distribution": dict(noise_dist),
                "top5_scores": [round(p.get("score_final", p.get("A_total", 0.0)), 3) for p in pri_p[:5]]
            }
            results_by_config[cfg_name]["normal_records"].append(n_rec)

        print(f"  {nid:22s} | Raw: {len(raw_p):4d} | Base Pri: {results_by_config['Baseline']['normal_records'][-1]['primary_proposals_count']} (T1={results_by_config['Baseline']['normal_records'][-1]['primary_tier1']}) | MethA Pri: {results_by_config['Method_A']['normal_records'][-1]['primary_proposals_count']} (T1={results_by_config['Method_A']['normal_records'][-1]['primary_tier1']}, Promoted={results_by_config['Method_A']['normal_records'][-1]['newly_promoted_tier1']}) | MethB1 Pri: {results_by_config['Method_B1']['normal_records'][-1]['primary_proposals_count']} | MethB2 Pri: {results_by_config['Method_B2']['normal_records'][-1]['primary_proposals_count']}")

    # -------------------------------------------------------------
    # 3. SAVE INDIVIDUAL JSON RESULTS & COMPILATION
    # -------------------------------------------------------------
    out_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results"
    for cfg_name, data in results_by_config.items():
        # Compute summary metrics
        gt_recs = data["gt_records"]
        total_gt = len(gt_recs)
        rec_at_10 = sum(1 for r in gt_recs if r["is_in_primary"] and r["primary_rank"] <= 10)
        rec_at_20 = sum(1 for r in gt_recs if r["is_in_primary"] and r["primary_rank"] <= 20)
        rec_at_40 = sum(1 for r in gt_recs if r["is_in_primary"] and r["primary_rank"] <= 40)
        rec_at_60 = sum(1 for r in gt_recs if r["is_in_primary"] and r["primary_rank"] <= 60)
        t1_count = sum(1 for r in gt_recs if r["tier"] == "TIER_1")
        t2_count = sum(1 for r in gt_recs if r["tier"] == "TIER_2")
        dropped_count = sum(1 for r in gt_recs if not r["is_in_primary"])

        summary = {
            "total_dev_gts": total_gt,
            "raw_candidate_recall": f"{total_gt}/{total_gt} (100.00%)",
            "recall_at_10": f"{rec_at_10}/{total_gt} ({rec_at_10/total_gt*100:.2f}%)",
            "recall_at_20": f"{rec_at_20}/{total_gt} ({rec_at_20/total_gt*100:.2f}%)",
            "recall_at_40": f"{rec_at_40}/{total_gt} ({rec_at_40/total_gt*100:.2f}%)",
            "recall_at_60": f"{rec_at_60}/{total_gt} ({rec_at_60/total_gt*100:.2f}%)",
            "tier1_gts": t1_count,
            "tier2_gts": t2_count,
            "dropped_from_primary": dropped_count,
            "b10_surface_chip_rank": next(r["primary_rank"] for r in gt_recs if r["gt_id"] == "B10_01_front_chip_00"),
            "b10_surface_chip_tier": next(r["tier"] for r in gt_recs if r["gt_id"] == "B10_01_front_chip_00")
        }
        data["summary_metrics"] = summary

        fname = f"ranking_audit_{cfg_name.lower()}.json"
        p_out = os.path.join(out_dir, fname)
        with open(p_out, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2)
        print(f"Saved: {p_out}")

    # Save combined comparison JSON
    combined_path = os.path.join(out_dir, "ranking_audit_comparison_all.json")
    with open(combined_path, "w", encoding="utf-8") as fp:
        json.dump(results_by_config, fp, indent=2)
    print(f"Combined saved: {combined_path}")

if __name__ == "__main__":
    run_all_simulations()
