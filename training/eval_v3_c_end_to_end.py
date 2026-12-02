"""
End-to-End Evaluation Script for Phase V3-C Inspection Pipeline.
Evaluates the 14 Ground Truth defect benchmark and 5 Normal intact cases.
Tracks precision, recall, conflict resolution rules triggered, and audit metrics.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md.
"""

import sys
import json
from pathlib import Path
import numpy as np
import cv2
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3

def compute_iou_iog_dist(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = w1 * h1 + w2 * h2 - inter
    iou = inter / union if union > 0 else 0.0
    iog = inter / (w1 * h1) if (w1 * h1) > 0 else 0.0
    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
    dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    return float(iou), float(iog), float(dist)

def run_evaluation():
    p = ReferencePipelineV3()

    # Load 14 GT defect cases from v3_b_proposal_recall_summary.json
    summary_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json"
    with open(summary_path, "r", encoding="utf-8") as f:
        v3_b_summary = json.load(f)

    defect_cases = v3_b_summary["defect_cases"]

    defect_results = []
    print("=" * 80)
    print("PHASE V3-C EVALUATION: 14 GROUND TRUTH DEFECT CASES")
    print("=" * 80)

    for case in defect_cases:
        cid = case["id"]
        ctype = case["type"]
        gt_box = case["gt_bbox"]

        # Parse vase and side from id (e.g. B1_01_front_crack_00 -> prof_id = B1_01_front)
        parts = cid.split("_")
        prof_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
        img_path = f"E:\\Ceramic_Defect_Benchmark\\D1_Standard\\{cid}.png"
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"

        rep = p.inspect_return(img_path, prof_path)
        verdict = rep["inspection_verdict"]
        conf_defects = rep["confirmed_defects"]
        review_items = rep["needs_human_review_items"]

        all_flagged = conf_defects + review_items

        # Match GT box to flagged candidates
        best_cand = None
        best_iou = 0.0
        best_iog = 0.0
        best_dist = 999.0

        for cand in all_flagged:
            iou, iog, dist = compute_iou_iog_dist(gt_box, cand["bbox_raw"])
            if iou > best_iou or (iou == best_iou and iog > best_iog):
                best_iou = iou
                best_iog = iog
                best_dist = dist
                best_cand = cand

        # If not matched in flagged, search all proposals
        all_pri = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        best_pri_cand = None
        best_pri_iou = 0.0
        best_pri_iog = 0.0
        best_pri_dist = 999.0
        for cand in all_pri:
            iou, iog, dist = compute_iou_iog_dist(gt_box, cand["bbox_raw"])
            if iou > best_pri_iou or (iou == best_pri_iou and iog > best_pri_iog):
                best_pri_iou = iou
                best_pri_iog = iog
                best_pri_dist = dist
                best_pri_cand = cand

        is_detected = (best_cand is not None and (best_iou >= 0.15 or best_iog >= 0.50))

        cand_info = best_cand if best_cand else best_pri_cand

        res_item = {
            "id": cid,
            "expected_type": ctype,
            "verdict": verdict,
            "gt_bbox": gt_box,
            "detected": is_detected,
            "best_iou": round(best_iou, 4) if best_cand else round(best_pri_iou, 4),
            "best_iog": round(best_iog, 4) if best_cand else round(best_pri_iog, 4),
            "best_dist_px": round(best_dist, 2) if best_cand else round(best_pri_dist, 2),
            "assigned_category": cand_info["assigned_category"] if cand_info else "NONE",
            "decision_status": cand_info["status"] if cand_info else "NONE",
            "rule_triggered": cand_info["rule_triggered"] if cand_info else "NONE",
            "confidence_score": cand_info["confidence_score"] if cand_info else 0.0,
            "fused_scores": cand_info["fused_scores"] if cand_info else {},
            "total_confirmed_in_image": len(conf_defects),
            "total_review_in_image": len(review_items)
        }
        defect_results.append(res_item)

        print(f"\n[{cid}] Expected: {ctype.upper():5s} | Verdict: {verdict:4s}")
        if cand_info:
            print(f" -> Matched Cand: {cand_info['candidate_id']} | Cat: {cand_info['assigned_category']} ({cand_info['status']})")
            print(f"    Rule: {cand_info['rule_triggered']} | Conf: {cand_info['confidence_score']:.4f}")
            print(f"    IoU: {res_item['best_iou']:.3f} | IoG: {res_item['best_iog']:.3f} | Dist: {res_item['best_dist_px']:.1f}px")
            print(f"    Scores: Crack={cand_info['fused_scores']['crack']:.3f}, Chip={cand_info['fused_scores']['chip']:.3f}, Stain={cand_info['fused_scores']['stain']:.3f}, Other={cand_info['fused_scores']['other']:.3f}")
        else:
            print(" -> NO MATCHING CANDIDATE!")

    # -------------------------------------------------------------
    # 5 NORMAL INTACT CASES
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE V3-C EVALUATION: 5 NORMAL INTACT BENCHMARK CASES")
    print("=" * 80)

    normal_cases = [
        {"id": "intact_01_B1_front", "prof_id": "B1_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"},
        {"id": "intact_02_B1_back", "prof_id": "B1_02_back", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png"},
        {"id": "intact_05_B5_front", "prof_id": "B5_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png"},
        {"id": "intact_09_B14_front", "prof_id": "B14_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"},
        {"id": "intact_17_B22_front", "prof_id": "B22_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"}
    ]

    normal_results = []
    for nc in normal_cases:
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{nc['prof_id']}_profile.pt"
        rep_n = p.inspect_return(nc["path"], prof_path)

        verdict_n = rep_n["inspection_verdict"]
        conf_n = rep_n["confirmed_defects"]
        rev_n = rep_n["needs_human_review_items"]
        norm_n = rep_n["normal_candidates"]

        item_n = {
            "id": nc["id"],
            "verdict": verdict_n,
            "confirmed_count": len(conf_n),
            "review_count": len(rev_n),
            "normal_count": len(norm_n),
            "confirmed_details": [
                {"id": c["candidate_id"], "cat": c["assigned_category"], "score": c["confidence_score"], "rule": c["rule_triggered"]}
                for c in conf_n
            ],
            "review_details": [
                {"id": c["candidate_id"], "cat": c["assigned_category"], "score": c["confidence_score"], "rule": c["rule_triggered"]}
                for c in rev_n
            ]
        }
        normal_results.append(item_n)

        print(f"\n[{nc['id']}] Verdict: {verdict_n} | Confirmed: {len(conf_n)} | Review: {len(rev_n)} | Normal: {len(norm_n)}")
        if len(conf_n) > 0:
            for c in conf_n:
                print(f"  * FP Confirmed: {c['candidate_id']} -> {c['assigned_category']} ({c['confidence_score']:.4f}) by {c['rule_triggered']}")
        if len(rev_n) > 0:
            print(f"  * Review items: {len(rev_n)} flagged")

    # -------------------------------------------------------------
    # SUMMARY AUDIT
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE V3-C EXECUTIVE SUMMARY")
    print("=" * 80)
    detected_count = sum(1 for c in defect_results if c["detected"])
    fail_verdict_count = sum(1 for c in defect_results if c["verdict"] == "FAIL")
    review_verdict_count = sum(1 for c in defect_results if c["verdict"] == "NEEDS_HUMAN_REVIEW")

    normal_pass_count = sum(1 for c in normal_results if c["verdict"] == "PASS")
    normal_fp_confirmed = sum(c["confirmed_count"] for c in normal_results)

    print(f"1. Defect Cases Recall (Preserved & Flagged): {detected_count} / {len(defect_results)} ({detected_count/len(defect_results)*100:.1f}%)")
    print(f"2. Defect Image-level Detection Rate:        {fail_verdict_count + review_verdict_count} / {len(defect_results)} (FAIL: {fail_verdict_count}, REVIEW: {review_verdict_count})")
    print(f"3. Normal Cases Evaluation (5 Images):")
    print(f"   - PASS (Clean Normal):                    {normal_pass_count} / 5")
    print(f"   - Total Confirmed FP Defects:             {normal_fp_confirmed}")

    # Save summary JSON
    out_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_c_end_to_end_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "pipeline": "V3-C",
            "defect_detection_rate": (fail_verdict_count + review_verdict_count) / len(defect_results),
            "defect_results": defect_results,
            "normal_results": normal_results
        }, f, indent=2)
    print(f"\nSaved detailed summary to {out_path}")

if __name__ == "__main__":
    run_evaluation()
