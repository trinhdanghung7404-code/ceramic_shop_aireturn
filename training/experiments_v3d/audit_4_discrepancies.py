"""
training/experiments_v3d/audit_4_discrepancies.py
=================================================
Exact audit of the 4 discrepant cases between One-Shot (90/96) and Ablation (94/96).
"""

import os
import sys
import json
import cv2
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer
from training.experiments_v3d.test_alignment_methods import align_similarity_4dof
from v3.proposal.energy_field import UnifiedAnomalyField
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.proposal.quota_manager import NestedQuotaManager

def run():
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\blind_test_v3c_final_summary.json", "r", encoding="utf-8") as f:
        bt = json.load(f)
    ed_map = {r["neutral_id"]: r for r in bt["eval_details"]}

    with open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json", "r", encoding="utf-8") as f:
        gt_all = json.load(f)

    base_norm = CanvasNormalizer(1024, 48)
    ef = UnifiedAnomalyField()
    prop = MultiCueAnomalyProposer()
    quota = NestedQuotaManager()

    test_nids = [
        "BLIND_055_B17_02_back_crack_01",
        "BLIND_056_B17_02_back_chip_00",
        "BLIND_058_B17_02_back_stain_00",
        "BLIND_060_B17_03_left_crack_00",
        "BLIND_030_B15_02_back_crack_00",
        "BLIND_069_B17_04_right_chip_01"
    ]

    out_records = []

    for nid in test_nids:
        r_one = ed_map[nid]
        matches = [
            x for x in gt_all
            if x["vase_id"] == r_one["sku"]
            and x["view_name"] == r_one["view"]
            and x["defect_type"] == r_one["expected_type"]
            and x["bbox_xywh"] == r_one["gt_bbox"]
        ]
        it = matches[0]

        img_p = it["image_path"]
        vid = it["vase_id"]
        vname = it["view_name"]
        slot = vname.split("_")[-1]
        prof_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/profiles/{vid}_{vname}_profile.pt"
        ref_ghost_p = f"C:/Users/Admin/Documents/Module4_AIReturn/data/ghost_overlays/{vid}/{slot}.png"

        ret_raw = cv2.imread(img_p)
        prof = torch.load(prof_p, map_location="cpu", weights_only=False)
        ref_raw = cv2.imread(ref_ghost_p, cv2.IMREAD_UNCHANGED) if os.path.exists(ref_ghost_p) else prof["reference_bgr"]

        # Run ablation baseline
        ret_c, ret_m, meta_ret, _ = base_norm.normalize(ret_raw)
        ref_c, ref_m, meta_ref, _ = base_norm.normalize(ref_raw)
        ref_w, ref_wm, comm, _ = align_similarity_4dof(ref_c, ref_m, ret_c, ret_m)
        A_field, comp_maps, _ = ef.compute(ret_c, ref_w, comm)
        raw_p = prop.propose(A_field, comp_maps, ret_m, ref_wm, comm)
        pri_p, res_p = quota.allocate(raw_p, ref_wm)

        scale = meta_ret["scale"]
        x_off, y_off = meta_ret["canvas_offset"]
        gt_box = it["bbox_xywh"]

        # Match in Primary
        best_pri_iou, best_pri_cov = 0.0, 0.0
        best_pri_cand, best_pri_rbox, best_pri_cbox = None, None, None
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
            if iou > best_pri_iou or cov > best_pri_cov:
                if iou > best_pri_iou: best_pri_iou = iou
                if cov > best_pri_cov: best_pri_cov = cov
                best_pri_cand = p["id"]
                best_pri_rbox = [rx, ry, rw, rh]
                best_pri_cbox = [bx, by, bw, bh]

        is_pres_ab = (best_pri_iou >= 0.15 or best_pri_cov >= 0.50)

        rec = {
            "neutral_id": nid,
            "sku": vid,
            "view": vname,
            "defect_type": it["defect_type"],
            "gt_bbox": gt_box,
            "one_shot_frozen": {
                "is_preserved": r_one["is_preserved"],
                "candidate_id": r_one["matched_cand_id"],
                "iou": r_one["best_iou"],
                "coverage": r_one["best_iog"],
                "reference_source": "profile.pt [reference_bgr directly, no normalizer]"
            },
            "ablation_baseline": {
                "is_preserved": is_pres_ab,
                "candidate_id": best_pri_cand,
                "iou": round(best_pri_iou, 4),
                "coverage": round(best_pri_cov, 4),
                "bbox_canvas": best_pri_cbox,
                "bbox_raw": best_pri_rbox,
                "reference_source": "ghost_overlay png -> base_normalizer.normalize()",
                "pool": "Primary"
            }
        }
        out_records.append(rec)
        print(f"[{nid}]")
        print(f"  One-Shot: is_pres={rec['one_shot_frozen']['is_preserved']} (Cand={rec['one_shot_frozen']['candidate_id']}, IoU={rec['one_shot_frozen']['iou']}, Cov={rec['one_shot_frozen']['coverage']})")
        print(f"  Ablation: is_pres={rec['ablation_baseline']['is_preserved']} (Cand={rec['ablation_baseline']['candidate_id']}, IoU={rec['ablation_baseline']['iou']}, Cov={rec['ablation_baseline']['coverage']})")

    out_json = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\reconciliation_4_cases.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_records, f, indent=2)
    print(f"\nSaved discrepancy audit to {out_json}")

if __name__ == "__main__":
    run()
