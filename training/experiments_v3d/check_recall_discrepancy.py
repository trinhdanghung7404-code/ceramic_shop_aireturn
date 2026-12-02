"""
training/experiments_v3d/check_recall_discrepancy.py
====================================================
Cross-examines the 90/96 vs 94/96 Candidate Recall discrepancy
between One-Shot Blind Test (frozen) and Ablation script.
"""

import json
import cv2
import torch
import numpy as np
import sys

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer
from training.experiments_v3d.test_alignment_methods import align_similarity_4dof
from v3.proposal.energy_field import UnifiedAnomalyField
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.proposal.quota_manager import NestedQuotaManager

def run():
    # 1. Load One-Shot Frozen Records
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\blind_test_v3c_final_summary.json", "r", encoding="utf-8") as f:
        bt = json.load(f)
    # ed has 'sku', 'view', 'expected_type', 'gt_bbox'
    def match_key(sku, view, dtype, bbox):
        return f"{sku}_{view}_{dtype}_{bbox[0]}_{bbox[1]}"

    ed_map = {match_key(r["sku"], r["view"], r["expected_type"], r["gt_bbox"]): r for r in bt["eval_details"]}

    # 2. Load GT Benchmark
    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_all = json.load(f)
    skus = ["B13", "B15", "B17", "B19"]
    blind_gt_items = [it for it in gt_all if it.get("vase_id") in skus]

    base_normalizer = CanvasNormalizer(1024, 48)
    ef = UnifiedAnomalyField()
    prop = MultiCueAnomalyProposer()
    quota = NestedQuotaManager()

    discrepant_cases = []

    for it in blind_gt_items:
        vid = it["vase_id"]
        slot = it["view_name"]
        img_p = it["image_path"]
        gt_box = it["bbox_xywh"]
        key = match_key(vid, slot, it["defect_type"], gt_box)
        nid = it.get("defect_id", key)

        ret_raw = cv2.imread(img_p)
        prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{vid}_{it['view_name']}_profile.pt"
        prof = torch.load(prof_p, map_location="cpu", weights_only=False)

        ret_c, ret_m, meta_ret, _ = base_normalizer.normalize(ret_raw)
        ref_w, ref_wm, comm, _ = align_similarity_4dof(prof["reference_bgr"], prof["fg_mask"], ret_c, ret_m)
        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)
        pri_p, res_p = quota.allocate(raw_p, ref_wm)

        scale = meta_ret["scale"]
        x_off, y_off = meta_ret["canvas_offset"]

        # In Ablation script, it searched over pri_p
        best_pri_iou, best_pri_cov = 0.0, 0.0
        best_pri_cand = None
        for p in pri_p:
            bx, by, bw, bh = p["bbox_canvas"]
            rx = int(round((bx - x_off) / scale))
            ry = int(round((by - y_off) / scale))
            rw = int(round(bw / scale))
            rh = int(round(bh / scale))
            xa, ya = max(gt_box[0], rx), max(gt_box[1], ry)
            xb, yb = min(gt_box[0]+gt_box[2], rx+rw), min(gt_box[1]+gt_box[3], ry+rh)
            inter = max(0, xb - xa) * max(0, yb - ya)
            union = gt_box[2]*gt_box[3] + rw*rh - inter
            iou = inter / union if union > 0 else 0.0
            cov = inter / (gt_box[2]*gt_box[3]) if (gt_box[2]*gt_box[3]) > 0 else 0.0
            if iou > best_pri_iou:
                best_pri_iou = iou
                best_pri_cand = p["id"]
            if cov > best_pri_cov:
                best_pri_cov = cov

        pres_ablation = (best_pri_iou >= 0.15 or best_pri_cov >= 0.50)

        # Frozen One-Shot record
        frozen_r = ed_map.get(nid, {})
        pres_frozen = frozen_r.get("is_preserved", False)

        if pres_ablation != pres_frozen:
            discrepant_cases.append({
                "neutral_id": nid,
                "sku": vid,
                "view": slot,
                "defect_type": it["defect_type"],
                "pres_frozen": pres_frozen,
                "frozen_iou": frozen_r.get("best_iou"),
                "frozen_iog": frozen_r.get("best_iog"),
                "frozen_cand": frozen_r.get("matched_cand_id"),
                "pres_ablation": pres_ablation,
                "ablation_iou": round(best_pri_iou, 4),
                "ablation_iog": round(best_pri_cov, 4),
                "ablation_cand": best_pri_cand
            })

    print(f"Total Discrepant Cases: {len(discrepant_cases)}")
    for d in discrepant_cases:
        print(f"  {d['neutral_id']} {d['sku']} {d['view']} {d['defect_type']}: Frozen={d['pres_frozen']} (IoU={d['frozen_iou']}, IoG={d['frozen_iog']}, Cand={d['frozen_cand']}) vs Ablation={d['pres_ablation']} (IoU={d['ablation_iou']}, IoG={d['ablation_iog']}, Cand={d['ablation_cand']})")

if __name__ == "__main__":
    run()
