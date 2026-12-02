"""
training/experiments_v3d/simulate_sensitivity_analysis_b1.py
============================================================
Strictly READ-ONLY Sensitivity Analysis of Global Ranking B1:
  Score_final = A_total + w_tier1 * I(Tier1)
over w_tier1 in [0.5, 3.0] with adaptive fine-grid transition scanning.

Evaluates:
  1. 14 Development GT defect cases (Recall@10/@20/@40/@60, individual ranks, mean/median/worst rank, tier bonus impact).
  2. 5 Development Normal benchmark cases (Top 1, Top 5, Top 10 candidate origins, high-energy candidates, downstream consensus verdicts).
  3. Stability plateau, sensitivity of individual GTs, and tie-breaking.
  4. Precise reconciliation of Raw Energy Rank vs Baseline Rank vs Score_final Rank.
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


def run_sensitivity_analysis():
    print("=" * 85)
    print("      V3-D READ-ONLY SENSITIVITY ANALYSIS: GLOBAL RANKING B1 (w in [0.5, 3.0])     ")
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

    # Pre-extract proposals and baseline allocation for all 14 GTs and 5 Normal images
    print("\n[Step 1] Pre-extracting Method A proposals and Baseline Primary sets...")
    gt_cache = []
    for tc in dev_cases:
        cid = tc["id"]
        gt_info = gt_map[cid]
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
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)

        # Baseline allocation (Primary <= 60, Tier 1 <= 35, Tier 2 <= 25)
        pri_baseline, res_baseline = quota.allocate(copy.deepcopy(raw_p), ref_wm)

        # Match GT on raw and primary proposals
        scale = meta_ret.get("scale", 1.0)
        x_off, y_off = meta_ret.get("canvas_offset", [0, 0])
        crop_x, crop_y = meta_ret.get("crop_bbox", [0, 0])[:2]
        gt_box_raw = gt_info["bbox_xywh"]

        best_cand = None
        best_iou = 0.0
        best_cov = 0.0

        for c in raw_p:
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

            if (iou >= 0.15 or cov >= 0.50) and (iou > best_iou or (iou == best_iou and cov > best_cov)):
                best_iou = iou
                best_cov = cov
                best_cand = c

        # Find Baseline Rank
        base_rank = -1
        for idx, p in enumerate(pri_baseline, 1):
            if best_cand and p["id"] == best_cand["id"]:
                base_rank = idx
                break

        gt_cache.append({
            "tc": tc,
            "raw_proposals": raw_p,
            "pri_baseline": pri_baseline,
            "best_cand": best_cand,
            "best_iou": best_iou,
            "best_cov": best_cov,
            "baseline_rank": base_rank,
            "comm": comm,
            "ref_w": ref_w,
            "comp_maps": comp_maps,
            "align_status": align_status
        })

    print(f"Pre-extracted 14 GT cases successfully.")

    normal_cache = []
    for nc in normal_cases:
        ret_raw = cv2.imread(nc["path"])
        ref_raw = cv2.imread(f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{nc['vase']}/{nc['slot']}.png", cv2.IMREAD_UNCHANGED)

        ret_c, ret_m, _ = normalizer.normalize(ret_raw)
        ref_c, ref_m, _ = normalizer.normalize(ref_raw)

        ref_w, ref_wm, comm, _ = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        align_eval = quality_assessor.evaluate(ret_c, ret_m, ref_w, ref_wm, comm)
        align_status = align_eval["status"]

        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)

        pri_baseline, res_baseline = quota.allocate(copy.deepcopy(raw_p), ref_wm)

        normal_cache.append({
            "nc": nc,
            "raw_proposals": raw_p,
            "pri_baseline": pri_baseline,
            "comm": comm,
            "ref_w": ref_w,
            "comp_maps": comp_maps,
            "align_status": align_status,
            "ret_c": ret_c,
            "ret_m": ret_m,
            "ref_wm": ref_wm
        })

    print(f"Pre-extracted 5 Normal benchmark cases successfully.")

    # -------------------------------------------------------------
    # 2. RUN SENSITIVITY GRID
    # -------------------------------------------------------------
    primary_weights = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]

    def evaluate_weight(w: float):
        gt_results = []
        for item in gt_cache:
            tc = item["tc"]
            pri_cands = copy.deepcopy(item["pri_baseline"])
            best_cand_id = item["best_cand"]["id"] if item["best_cand"] else "NONE"

            # Compute Score_final
            for p in pri_cands:
                is_t1 = 1.0 if p.get("tier") == "TIER_1" else 0.0
                p["score_final"] = float(p.get("A_total", 0.0) + w * is_t1)

            # Sort stably: highest score_final first, tie-breaker A_total, then ID
            pri_cands.sort(key=lambda c: (c["score_final"], c.get("A_total", 0.0), -int(c["id"].split("_")[1])), reverse=True)

            gt_rank = -1
            matched_p = None
            for r_idx, p in enumerate(pri_cands, 1):
                if p["id"] == best_cand_id:
                    gt_rank = r_idx
                    matched_p = p
                    break

            # Categorize reason for high rank
            a_tot = matched_p.get("A_total", 0.0) if matched_p else 0.0
            is_tier1 = (matched_p.get("tier") == "TIER_1") if matched_p else False
            score_f = matched_p.get("score_final", 0.0) if matched_p else 0.0

            rank_reason = "INTRINSIC_ENERGY" if a_tot >= 10.0 else ("TIER1_BONUS" if is_tier1 else "INTRINSIC_ENERGY_BODY")

            gt_results.append({
                "gt_id": tc["id"],
                "cand_id": best_cand_id,
                "A_total": round(a_tot, 3),
                "tier": matched_p.get("tier", "NONE") if matched_p else "NONE",
                "score_final": round(score_f, 3),
                "baseline_rank": item["baseline_rank"],
                "rank_at_w": gt_rank,
                "delta_vs_baseline": item["baseline_rank"] - gt_rank, # positive means improved
                "rank_reason": rank_reason
            })

        # Summary GT metrics
        ranks = [r["rank_at_w"] for r in gt_results]
        rec10 = sum(1 for r in ranks if r <= 10)
        rec20 = sum(1 for r in ranks if r <= 20)
        rec40 = sum(1 for r in ranks if r <= 40)
        rec60 = sum(1 for r in ranks if r <= 60)
        top5 = sum(1 for r in ranks if r <= 5)

        mean_rank = float(np.mean(ranks))
        median_rank = float(np.median(ranks))
        worst_rank = int(np.max(ranks))

        improved_cnt = sum(1 for r in gt_results if r["delta_vs_baseline"] > 0)
        unchanged_cnt = sum(1 for r in gt_results if r["delta_vs_baseline"] == 0)
        demoted_cnt = sum(1 for r in gt_results if r["delta_vs_baseline"] < 0)

        # Normal images evaluation
        normal_results = []
        for n_item in normal_cache:
            nc = n_item["nc"]
            pri_cands = copy.deepcopy(n_item["pri_baseline"])

            for p in pri_cands:
                is_t1 = 1.0 if p.get("tier") == "TIER_1" else 0.0
                p["score_final"] = float(p.get("A_total", 0.0) + w * is_t1)

            pri_cands.sort(key=lambda c: (c["score_final"], c.get("A_total", 0.0), -int(c["id"].split("_")[1])), reverse=True)

            top10_cands = []
            for r_idx, p in enumerate(pri_cands[:10], 1):
                orig = classify_candidate_origin(p, n_item["comm"], n_item["ref_w"], n_item["comp_maps"], is_gt_match=False)
                top10_cands.append({
                    "rank": r_idx,
                    "id": p["id"],
                    "A_total": round(p.get("A_total", 0.0), 3),
                    "tier": p.get("tier", "NONE"),
                    "score_final": round(p.get("score_final", 0.0), 3),
                    "origin": orig
                })

            # Consensus simulation on Normal image
            ret_lab = cv2.cvtColor(n_item["ret_c"], cv2.COLOR_BGR2LAB).astype(np.float32)
            ref_lab = cv2.cvtColor(n_item["ref_w"], cv2.COLOR_BGR2LAB).astype(np.float32)
            delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])

            confirmed_cnt = 0
            review_cnt = 0
            normal_cnt = 0

            for p in pri_cands:
                ck = crack_expert.evaluate(p, n_item["ret_c"], delta_L_dep, n_item["comm"], n_item["align_status"])
                cp = chip_expert.evaluate(p, n_item["ret_c"], n_item["ref_w"], n_item["ret_m"], n_item["ref_wm"], n_item["comm"], n_item["align_status"])
                st = stain_expert.evaluate(p, ret_lab, ref_lab, n_item["comm"], n_item["align_status"])
                scores = {"crack": platt(ck["score"]), "chip": platt(cp["score"]), "stain": platt(st["score"]), "other": 0.0526}
                st_dec, cat, rule = eval_consensus(scores, n_item["align_status"])
                if st_dec == "CONFIRMED_DEFECT": confirmed_cnt += 1
                elif st_dec == "NEEDS_HUMAN_REVIEW": review_cnt += 1
                else: normal_cnt += 1

            product_verdict = "FAIL" if confirmed_cnt > 0 else ("NEEDS_HUMAN_REVIEW" if review_cnt > 0 else "PASS")

            normal_results.append({
                "id": nc["id"],
                "total_primary": len(pri_cands),
                "top1_origin": top10_cands[0]["origin"],
                "top1_id": top10_cands[0]["id"],
                "top1_score_final": top10_cands[0]["score_final"],
                "top10": top10_cands,
                "confirmed_defects": confirmed_cnt,
                "needs_review": review_cnt,
                "normal_candidates": normal_cnt,
                "product_verdict": product_verdict
            })

        return {
            "w_tier1": round(w, 3),
            "summary_gt": {
                "recall_at_10": f"{rec10}/14 ({rec10/14*100:.2f}%)",
                "recall_at_20": f"{rec20}/14 ({rec20/14*100:.2f}%)",
                "recall_at_40": f"{rec40}/14 ({rec40/14*100:.2f}%)",
                "recall_at_60": f"{rec60}/14 ({rec60/14*100:.2f}%)",
                "top5_count": top5,
                "top10_count": rec10,
                "top20_count": rec20,
                "mean_rank": round(mean_rank, 3),
                "median_rank": round(median_rank, 2),
                "worst_rank": worst_rank,
                "improved_vs_baseline": improved_cnt,
                "unchanged_vs_baseline": unchanged_cnt,
                "demoted_vs_baseline": demoted_cnt,
                "b10_surface_chip_rank": next(r["rank_at_w"] for r in gt_results if r["gt_id"] == "B10_01_front_chip_00")
            },
            "gt_details": gt_results,
            "normal_summary": normal_results
        }

    # Run primary grid
    print("\n[Step 2] Running primary sensitivity grid (11 weights)...")
    grid_results = []
    for w in primary_weights:
        res = evaluate_weight(w)
        grid_results.append(res)
        s = res["summary_gt"]
        print(f"  w = {w:4.2f} | Rec@10: {s['recall_at_10']:15s} | MeanRank: {s['mean_rank']:5.2f} | WorstRank: {s['worst_rank']:2d} | B10 Chip: Rank {s['b10_surface_chip_rank']:2d} | Improved: {s['improved_vs_baseline']:2d} | Demoted: {s['demoted_vs_baseline']:2d}")

    # Check for transitions in B10 Surface Chip rank or other GT ranks
    print("\n[Step 3] Scanning for transition points...")
    transition_weights = []
    for i in range(len(grid_results) - 1):
        w1 = grid_results[i]["w_tier1"]
        w2 = grid_results[i+1]["w_tier1"]
        r1 = [g["rank_at_w"] for g in grid_results[i]["gt_details"]]
        r2 = [g["rank_at_w"] for g in grid_results[i+1]["gt_details"]]
        if r1 != r2:
            print(f"  Transition detected between w={w1} and w={w2}: Ranks shift!")
            # Add fine-grained sub-steps
            for sub_w in np.linspace(w1, w2, 5)[1:-1]:
                transition_weights.append(float(round(sub_w, 3)))

    fine_results = []
    if transition_weights:
        print(f"  Running {len(transition_weights)} fine-grained sub-steps around transition points: {transition_weights}")
        for tw in transition_weights:
            res = evaluate_weight(tw)
            fine_results.append(res)
            s = res["summary_gt"]
            print(f"    sub_w = {tw:5.3f} | Rec@10: {s['recall_at_10']:15s} | MeanRank: {s['mean_rank']:5.2f} | WorstRank: {s['worst_rank']:2d} | B10 Chip: Rank {s['b10_surface_chip_rank']:2d}")

    all_results = sorted(grid_results + fine_results, key=lambda x: x["w_tier1"])

    # -------------------------------------------------------------
    # 3. SAVE JSON RESULTS
    # -------------------------------------------------------------
    out_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results"
    
    # Save individual JSON per primary weight
    for res in grid_results:
        w_val = res["w_tier1"]
        fname = f"sensitivity_b1_w_{w_val:.2f}.json".replace(".", "_") + ".json"
        p_out = os.path.join(out_dir, fname)
        with open(p_out, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)

    # Save comprehensive master JSON
    master_path = os.path.join(out_dir, "sensitivity_analysis_b1_all.json")
    with open(master_path, "w", encoding="utf-8") as fp:
        json.dump({
            "primary_weights": primary_weights,
            "transition_weights": transition_weights,
            "all_runs": all_results
        }, fp, indent=2)
    print(f"\nMaster JSON saved successfully: {master_path}")

if __name__ == "__main__":
    run_sensitivity_analysis()
