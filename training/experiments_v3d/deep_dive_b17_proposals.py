"""
training/experiments_v3d/deep_dive_b17_proposals.py
===================================================
Analyzes the exact proposal ranking on B17_02_back_stain_00
under Baseline (V3-C) vs Method A (Unified Preprocessing + Similarity).
"""

import os
import sys
import json
import cv2
import torch
import numpy as np

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer
from v3.proposal.energy_field import UnifiedAnomalyField
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.proposal.quota_manager import NestedQuotaManager
from training.experiments_v3d.test_alignment_methods import UnifiedNormalizer, align_similarity_4dof

def run():
    img_p = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B17_02_back_stain_00.png"
    gt_box = [233, 513, 75, 56] # x, y, w, h in D1 raw coords

    ret_raw = cv2.imread(img_p)
    prof = torch.load(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B17_02_back_profile.pt", map_location="cpu", weights_only=False)
    ref_raw = cv2.imread(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B17\back.png", cv2.IMREAD_UNCHANGED)
    if ref_raw is None:
        ref_raw = prof["reference_bgr"]

    ef = UnifiedAnomalyField()
    prop = MultiCueAnomalyProposer()
    quota = NestedQuotaManager()

    def compute_iou(b1, b2):
        xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1])
        xb, yb = min(b1[0]+b1[2], b2[0]+b2[2]), min(b1[1]+b1[3], b2[1]+b2[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        union = b1[2]*b1[3] + b2[2]*b2[3] - inter
        return float(inter / union) if union > 0 else 0.0

    def compute_coverage(cand_box, gt_b):
        xa, ya = max(cand_box[0], gt_b[0]), max(cand_box[1], gt_b[1])
        xb, yb = min(cand_box[0]+cand_box[2], gt_b[0]+gt_b[2]), min(cand_box[1]+cand_box[3], gt_b[1]+gt_b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        return float(inter / (gt_b[2]*gt_b[3])) if gt_b[2]*gt_b[3] > 0 else 0.0

    def to_raw(p, meta):
        scale = meta["scale"]
        x_off, y_off = meta["canvas_offset"]
        crop_x, crop_y = meta.get("crop_bbox", [0, 0])[:2]
        bx, by, bw, bh = p["bbox_canvas"]
        rx = int(round((bx - x_off) / scale + crop_x))
        ry = int(round((by - y_off) / scale + crop_y))
        rw = int(round(bw / scale))
        rh = int(round(bh / scale))
        return [rx, ry, rw, rh]

    # 1. BASELINE V3-C
    base_norm = CanvasNormalizer(1024, 48)
    b_ret_c, b_ret_m, meta_b, _ = base_norm.normalize(ret_raw)
    b_ref_w, b_ref_wm, b_comm, _ = align_similarity_4dof(prof["reference_bgr"], prof["fg_mask"], b_ret_c, b_ret_m)
    A_b, c_maps_b, _ = ef.compute(b_ret_c, b_ref_w, b_comm)
    raw_p_b = prop.propose(A_b, c_maps_b, b_ret_m, b_ref_wm, b_comm)
    pri_b, res_b = quota.allocate(raw_p_b, b_ref_wm)

    # 2. METHOD A (UNIFIED)
    u_norm = UnifiedNormalizer(1024, 48)
    u_ret_c, u_ret_m, meta_u = u_norm.normalize(ret_raw)
    u_ref_c, u_ref_m, _ = u_norm.normalize(ref_raw)
    u_ref_w, u_ref_wm, u_comm, _ = align_similarity_4dof(u_ref_c, u_ref_m, u_ret_c, u_ret_m)
    A_u, c_maps_u, _ = ef.compute(u_ret_c, u_ref_w, u_comm)
    raw_p_u = prop.propose(A_u, c_maps_u, u_ret_m, u_ref_wm, u_comm)
    pri_u, res_u = quota.allocate(raw_p_u, u_ref_wm)

    # Eval Baseline
    all_b_eval = []
    for idx, p in enumerate(raw_p_b):
        rbox = to_raw(p, {"scale": meta_b["scale"], "canvas_offset": meta_b["canvas_offset"], "crop_bbox": [0, 0]})
        iou = compute_iou(rbox, gt_box)
        cov = compute_coverage(rbox, gt_box)
        all_b_eval.append({
            "rank": idx, "id": p["id"], "A_total": p.get("A_total", 0.0),
            "area_px": p.get("area_px", 0), "iou": iou, "coverage": cov,
            "rbox": rbox, "pool": "Primary" if idx < 60 else "Reserve"
        })

    best_b = max(all_b_eval, key=lambda x: x["iou"])
    print("=== BASELINE RESULTS ===")
    print(f"Total Raw: {len(raw_p_b)}, Primary: {len(pri_b)}, Reserve: {len(res_b)}")
    print(f"Best GT Match: Rank {best_b['rank']}, ID={best_b['id']}, A_total={best_b['A_total']}, IoU={best_b['iou']:.4f}, Cov={best_b['coverage']:.4f}, Pool={best_b['pool']}")

    # Eval Method A
    all_u_eval = []
    for idx, p in enumerate(raw_p_u):
        rbox = to_raw(p, meta_u)
        iou = compute_iou(rbox, gt_box)
        cov = compute_coverage(rbox, gt_box)
        all_u_eval.append({
            "rank": idx, "id": p["id"], "A_total": p.get("A_total", 0.0),
            "area_px": p.get("area_px", 0), "iou": iou, "coverage": cov,
            "rbox": rbox, "pool": "Primary" if idx < 60 else "Reserve"
        })

    best_u = max(all_u_eval, key=lambda x: x["iou"])
    print("\n=== METHOD A RESULTS ===")
    print(f"Total Raw: {len(raw_p_u)}, Primary: {len(pri_u)}, Reserve: {len(res_u)}")
    print(f"Best GT Match: Rank {best_u['rank']}, ID={best_u['id']}, A_total={best_u['A_total']}, IoU={best_u['iou']:.4f}, Cov={best_u['coverage']:.4f}, Pool={best_u['pool']}")

    # Analyze Top 60 in Method A
    top_60_u = raw_p_u[:60]
    dt = cv2.distanceTransform((u_comm > 0).astype(np.uint8), cv2.DIST_L2, 3)
    border_cnt = 0
    interior_cnt = 0
    for p in top_60_u:
        cx, cy = int(round(p["centroid"][0])), int(round(p["centroid"][1]))
        d = dt[cy, cx] if 0 <= cy < dt.shape[0] and 0 <= cx < dt.shape[1] else 0
        if d <= 15.0:
            border_cnt += 1
        else:
            interior_cnt += 1

    print(f"\nMethod A Top 60 Breakdown:")
    print(f"  Border Candidates (d <= 15px): {border_cnt} / 60 ({border_cnt/60*100:.1f}%)")
    print(f"  Interior Texture Candidates (d > 15px): {interior_cnt} / 60 ({interior_cnt/60*100:.1f}%)")

    # Salience distribution
    print(f"\nSalience Distribution (A_total):")
    print(f"  Rank 0 (Top 1):    {raw_p_u[0]['A_total']}")
    print(f"  Rank 10:           {raw_p_u[9]['A_total']}")
    print(f"  Rank 59 (Top 60):  {raw_p_u[59]['A_total']}")
    print(f"  Best GT Match:     {best_u['A_total']} (Rank {best_u['rank']})")

    # Save detailed JSON
    out_p = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\b17_proposals_forensic.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({
            "baseline": {"best_gt_match": best_b, "top_60": all_b_eval[:60]},
            "method_a": {"best_gt_match": best_u, "top_60": all_u_eval[:60], "border_count": border_cnt, "interior_count": interior_cnt}
        }, f, indent=2)
    print(f"\nSaved detailed proposal forensic to: {out_p}")

if __name__ == "__main__":
    run()
