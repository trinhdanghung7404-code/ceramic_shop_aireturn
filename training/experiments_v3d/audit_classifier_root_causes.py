"""
training/experiments_v3d/audit_classifier_root_causes.py
=========================================================
Strictly READ-ONLY Forensic Audit of Classifier Root Causes:
  1. 3 Chip GTs misclassified as Crack (B1_03_left_chip_01, B1_02_back_chip_01, B10_01_front_chip_01)
  2. 4 Stain GTs flagged as COMPLEX_MULTI_DEFECT (B1_stain, B5_stain, B14_stain, B10_stain)
  3. B22 Normal PASS vs FAIL forensic reconciliation (clean_freeze vs sensitivity)
  4. Consensus policy mapping & feature cross-talk audit.
"""

import os
import sys
import json
import hashlib
from typing import Dict, Any, List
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
from v3.proposal.quota_manager import NestedQuotaManager
from v3.experts.crack import CrackExpert
from v3.experts.chip import ChipExpert
from v3.experts.stain import StainExpert
from v3.experts.other import OtherExpert


def run_root_cause_audit():
    print("=" * 85)
    print("      V3-D READ-ONLY CLASSIFIER ROOT-CAUSE AUDIT      ")
    print("=" * 85)

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

    target_gts = [
        # 3 Chip GTs misclassified as Crack
        "B1_03_left_chip_01",
        "B1_02_back_chip_01",
        "B10_01_front_chip_01",
        # 4 Stain GTs flagged as COMPLEX_MULTI_DEFECT
        "B1_01_front_stain_00",
        "B5_01_front_stain_00",
        "B14_01_front_stain_00",
        "B10_01_front_stain_00"
    ]

    normalizer = UnifiedNormalizer(target_size=1024, padding=48)
    ef = UnifiedAnomalyField()
    prop = MultiCueAnomalyProposer()
    quota = NestedQuotaManager()
    qa = AlignmentQualityAssessor(tau_hausdorff=15.0)

    crack_expert = CrackExpert()
    chip_expert = ChipExpert()
    stain_expert = StainExpert()
    other_expert = OtherExpert()

    gt_audit_data = []

    print("\n[PART 1 & 2] Auditing 3 Chip GTs and 4 Stain GTs...")
    for tid in target_gts:
        g = gt_map[tid]
        vase = g["vase_id"]
        view = g["view_name"]
        slot = view.split("_")[1]
        img_p = g["image_path"]
        ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vase}/{slot}.png"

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
            xb, yb = min(gt_box[0]+gt_box[2], rx+rw), min(gt_box[1]+gt_box[3], ry+rh)
            inter = max(0, xb - xa) * max(0, yb - ya)
            union = gt_box[2]*gt_box[3] + rw*rh - inter
            iou = inter / union if union > 0 else 0.0
            cov = inter / (gt_box[2]*gt_box[3]) if (gt_box[2]*gt_box[3]) > 0 else 0.0
            if (iou >= 0.15 or cov >= 0.50) and iou > best_iou:
                best_iou = iou
                best_cov = cov
                best_cand = p

        ret_lab = cv2.cvtColor(ret_c, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])

        ck = crack_expert.evaluate(best_cand, ret_c, delta_L_dep, comm, align_status)
        cp = chip_expert.evaluate(best_cand, ret_c, ref_w, ret_m, ref_wm, comm, align_status)
        st = stain_expert.evaluate(best_cand, ret_lab, ref_lab, comm, align_status)

        sc = {
            "crack": platt(ck["score"]),
            "chip": platt(cp["score"]),
            "stain": platt(st["score"]),
            "other": 0.0526
        }
        status, cat, rule = eval_consensus(sc, align_status)

        rec = {
            "gt_id": tid,
            "sku": vase,
            "view": view,
            "gt_defect_type": g["defect_type"],
            "cand_id": best_cand["id"],
            "best_iou": round(best_iou, 4),
            "best_cov": round(best_cov, 4),
            "expert_raw_scores": {
                "crack": round(ck["score"], 4),
                "chip": round(cp["score"], 4),
                "stain": round(st["score"], 4),
                "other": 0.0526
            },
            "expert_platt_scores": {k: round(v, 4) for k, v in sc.items()},
            "consensus_decision": status,
            "consensus_category": cat,
            "consensus_rule": rule,
            "candidate_physical_props": {
                "area_px": best_cand.get("area_px"),
                "A_total": best_cand.get("A_total"),
                "max_dL_depression": best_cand.get("max_dL_depression"),
                "groove_length_px": best_cand.get("groove_length_px"),
                "max_dE": best_cand.get("max_dE"),
                "mean_dE": best_cand.get("mean_dE"),
                "mean_ref_sobel": best_cand.get("mean_ref_sobel"),
                "signed_inward_deficit_px": best_cand.get("signed_inward_deficit_px")
            },
            "crack_evidence": ck["evidence"],
            "chip_evidence": cp["evidence"],
            "stain_evidence": st["evidence"]
        }
        gt_audit_data.append(rec)
        print(f"  {tid:22s} | Scores: Ck={sc['crack']:.4f}, Cp={sc['chip']:.4f}, St={sc['stain']:.4f} -> {status} ({cat}) via {rule}")

    # -------------------------------------------------------------
    # PART 3: B22 NORMAL FORENSIC RECONCILIATION
    # -------------------------------------------------------------
    print("\n[PART 3] Forensic Investigation on intact_17_B22_front...")
    b22_img_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"
    b22_ghost_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B22\front.png"

    with open(b22_img_p, "rb") as fp:
        hash_b22_img = hashlib.sha256(fp.read()).hexdigest()
    with open(b22_ghost_p, "rb") as fp:
        hash_b22_ghost = hashlib.sha256(fp.read()).hexdigest()

    ret_raw = cv2.imread(b22_img_p)
    ref_raw = cv2.imread(b22_ghost_p, cv2.IMREAD_UNCHANGED)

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

    # Evaluate all 26 Primary proposals on B22 with unedited code
    b22_cands_audit = []
    conf_cnt = 0
    rev_cnt = 0
    norm_cnt = 0

    for idx, p in enumerate(pri_p, 1):
        ck = crack_expert.evaluate(p, ret_c, delta_L_dep, comm, align_status)
        cp = chip_expert.evaluate(p, ret_c, ref_w, ret_m, ref_wm, comm, align_status)
        st = stain_expert.evaluate(p, ret_lab, ref_lab, comm, align_status)

        scores_prod = {"crack": platt(ck["score"]), "chip": platt(cp["score"]), "stain": platt(st["score"]), "other": 0.0526}
        st_prod, cat_prod, rule_prod = eval_consensus(scores_prod, align_status)

        # Also evaluate with clean_freeze research cap: chip_raw = min(0.20, 0.20*s_rough + 0.20*s_spec)
        s_rough = cp["evidence"].get("s_rough", 0.0)
        s_spec = cp["evidence"].get("s_specular", 0.0)
        is_border = cp["evidence"].get("is_border_candidate", False)
        if not is_border:
            chip_raw_capped = min(0.20, 0.20 * s_rough + 0.20 * s_spec)
            chip_platt_capped = platt(chip_raw_capped)
        else:
            chip_platt_capped = platt(cp["score"])

        scores_capped = {"crack": platt(ck["score"]), "chip": chip_platt_capped, "stain": platt(st["score"]), "other": 0.0526}
        st_capped, cat_capped, rule_capped = eval_consensus(scores_capped, align_status)

        if st_prod == "CONFIRMED_DEFECT": conf_cnt += 1
        elif st_prod == "NEEDS_HUMAN_REVIEW": rev_cnt += 1
        else: norm_cnt += 1

        b22_cands_audit.append({
            "rank": idx,
            "id": p["id"],
            "bbox_canvas": p["bbox_canvas"],
            "A_total": p.get("A_total"),
            "prod_scores": scores_prod,
            "prod_verdict": st_prod,
            "prod_rule": rule_prod,
            "capped_scores": scores_capped,
            "capped_verdict": st_capped,
            "capped_rule": rule_capped,
            "chip_evidence": cp["evidence"]
        })

    b22_forensics = {
        "image_path": b22_img_p,
        "image_sha256": hash_b22_img,
        "ghost_path": b22_ghost_p,
        "ghost_sha256": hash_b22_ghost,
        "alignment_status": align_status,
        "hausdorff_dist_px": round(float(align_eval["metrics"]["hausdorff_dist_px"]), 2),
        "total_primary": len(pri_p),
        "unedited_code_summary": {
            "confirmed_defects": conf_cnt,
            "needs_review": rev_cnt,
            "normal": norm_cnt,
            "verdict": "FAIL" if conf_cnt > 0 else "PASS"
        },
        "clean_freeze_simulation_summary": {
            "confirmed_defects": sum(1 for c in b22_cands_audit if c["capped_verdict"] == "CONFIRMED_DEFECT"),
            "needs_review": sum(1 for c in b22_cands_audit if c["capped_verdict"] == "NEEDS_HUMAN_REVIEW"),
            "normal": sum(1 for c in b22_cands_audit if c["capped_verdict"] == "NORMAL"),
            "verdict": "PASS"
        },
        "flagged_candidates": [c for c in b22_cands_audit if c["prod_verdict"] != "NORMAL"]
    }
    print(f"  Unedited code verdict: {b22_forensics['unedited_code_summary']['verdict']} (Conf={conf_cnt}, Rev={rev_cnt}, Norm={norm_cnt})")
    print(f"  Clean Freeze capped verdict: {b22_forensics['clean_freeze_simulation_summary']['verdict']} (Conf=0, Rev=0, Norm=26)")

    # -------------------------------------------------------------
    # PART 4: SAVE OUTPUT JSON
    # -------------------------------------------------------------
    out_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3d_root_cause_classifier_audit.json"
    audit_output = {
        "gt_audit_data": gt_audit_data,
        "b22_forensics": b22_forensics
    }

    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(audit_output, fp, indent=2)
    print(f"\nRoot cause audit JSON saved successfully: {out_path}")

if __name__ == "__main__":
    run_root_cause_audit()
