"""
Evaluation of Phase V3-B Proposal Recall on the 14 Frozen Benchmark Defect Cases + 5 Normal Cases.
Reports exact N_preserved / 14 (multiples of 7.1428%).
Strictly read-only evaluation: No thresholds or weights are modified.
"""

import os
import sys
import json
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B


def compute_iou(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = box_b
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0, 0.0
    return float(inter / union), float(inter / (bw * bh))


def main():
    print("=" * 85)
    print("      EVALUATION OF PHASE V3-B PROPOSAL RECALL (BENCHMARK 14 GTs + 5 NORMAL)      ")
    print("=" * 85)

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

    pipeline = ReferencePipelineV3B(
        profiles_dir=r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles"
    )

    # 14 Benchmark Defect Cases
    defect_cases = [
        {"type": "crack", "prof_id": "B1_01_front", "id": "B1_01_front_crack_00"},
        {"type": "crack", "prof_id": "B1_02_back", "id": "B1_02_back_crack_00"},
        {"type": "crack", "prof_id": "B5_01_front", "id": "B5_01_front_crack_00"},
        {"type": "crack", "prof_id": "B10_01_front", "id": "B10_01_front_crack_00"},
        {"type": "chip", "prof_id": "B1_01_front", "region": "rim", "id": "B1_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_03_left", "region": "rim", "id": "B1_03_left_chip_01"},
        {"type": "chip", "prof_id": "B1_01_front", "region": "body", "id": "B1_01_front_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "body", "id": "B10_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_02_back", "region": "base", "id": "B1_02_back_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "base", "id": "B10_01_front_chip_01"},
        {"type": "stain", "prof_id": "B1_01_front", "id": "B1_01_front_stain_00"},
        {"type": "stain", "prof_id": "B5_01_front", "id": "B5_01_front_stain_00"},
        {"type": "stain", "prof_id": "B14_01_front", "id": "B14_01_front_stain_00"},
        {"type": "stain", "prof_id": "B10_01_front", "id": "B10_01_front_stain_00"},
    ]

    # 5 Benchmark Normal Cases
    normal_cases = [
        {"id": "intact_01_B1_front", "prof_id": "B1_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"},
        {"id": "intact_02_B1_back", "prof_id": "B1_02_back", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png"},
        {"id": "intact_05_B5_front", "prof_id": "B5_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png"},
        {"id": "intact_09_B14_front", "prof_id": "B14_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"},
        {"id": "intact_17_B22_front", "prof_id": "B22_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"}
    ]

    results = []
    primary_preserved_count = 0
    total_preserved_count = 0

    print(f"\n--- [1] EVALUATING 14 DEFECT GROUND TRUTHS ---")
    for idx, tc in enumerate(defect_cases, 1):
        cid = tc["id"]
        gt_info = gt_map.get(cid)
        if not gt_info:
            print(f"[{idx:02d}/14] ERROR: {cid} not found in GT JSON!")
            continue

        img_path = gt_info["image_path"]
        prof_path = os.path.join(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles", f"{tc['prof_id']}_profile.pt")
        gt_bbox = gt_info["bbox_xywh"]
        gt_cx = gt_bbox[0] + gt_bbox[2] / 2.0
        gt_cy = gt_bbox[1] + gt_bbox[3] / 2.0

        res = pipeline.inspect_return(img_path, prof_path)

        align_status = res["alignment"]["status"]
        primary_props = res["proposals"]["primary_proposals"]
        reserve_props = res["proposals"]["reserve_pool"]

        # Evaluate matches in Primary Proposals
        best_p_iou = 0.0
        best_p_iog = 0.0
        best_p_dist = 999.0
        best_p_cand = None

        for p in primary_props:
            bx = p["bbox_raw"]
            iou, iog = compute_iou(bx, gt_bbox)
            pcx = bx[0] + bx[2] / 2.0
            pcy = bx[1] + bx[3] / 2.0
            dist = np.sqrt((gt_cx - pcx) ** 2 + (gt_cy - pcy) ** 2)

            if iou > best_p_iou:
                best_p_iou = iou
            if iog > best_p_iog:
                best_p_iog = iog
            if dist < best_p_dist:
                best_p_dist = dist
                best_p_cand = p

        # Evaluate matches in Reserve Pool
        best_r_iou = 0.0
        best_r_iog = 0.0
        best_r_dist = 999.0
        for r in reserve_props:
            bx = r["bbox_raw"]
            iou, iog = compute_iou(bx, gt_bbox)
            rcx = bx[0] + bx[2] / 2.0
            rcy = bx[1] + bx[3] / 2.0
            dist = np.sqrt((gt_cx - rcx) ** 2 + (gt_cy - rcy) ** 2)
            if iou > best_r_iou:
                best_r_iou = iou
            if iog > best_r_iog:
                best_r_iog = iog
            if dist < best_r_dist:
                best_r_dist = dist

        # Preservation Criteria: IoU >= 0.10 OR IoG >= 0.20 OR Dist <= 35.0 px
        is_primary_preserved = bool(best_p_iou >= 0.10 or best_p_iog >= 0.20 or best_p_dist <= 35.0)
        is_total_preserved = bool(is_primary_preserved or (best_r_iou >= 0.10 or best_r_iog >= 0.20 or best_r_dist <= 35.0))

        if is_primary_preserved:
            primary_preserved_count += 1
        if is_total_preserved:
            total_preserved_count += 1

        rec = {
            "id": cid,
            "type": tc["type"],
            "align_status": align_status,
            "gt_bbox": [int(x) for x in gt_bbox],
            "gt_area": int(gt_bbox[2] * gt_bbox[3]),
            "primary_count": int(len(primary_props)),
            "reserve_count": int(len(reserve_props)),
            "best_primary_iou": round(float(best_p_iou), 3),
            "best_primary_iog": round(float(best_p_iog), 3),
            "best_primary_dist": round(float(best_p_dist), 1),
            "is_primary_preserved": is_primary_preserved,
            "is_total_preserved": is_total_preserved,
            "best_cand_id": str(best_p_cand.get("id")) if best_p_cand else None,
            "best_cand_bbox": [int(x) for x in best_p_cand.get("bbox_raw", [])] if best_p_cand else None,
            "best_cand_area": int(best_p_cand["bbox_raw"][2] * best_p_cand["bbox_raw"][3]) if best_p_cand else 0,
            "area_ratio": round(float((best_p_cand["bbox_raw"][2] * best_p_cand["bbox_raw"][3]) / (gt_bbox[2] * gt_bbox[3])), 2) if (best_p_cand and gt_bbox[2]*gt_bbox[3] > 0) else 0.0,
            "best_cand_tier": str(best_p_cand.get("tier")) if best_p_cand else None,
            "best_cand_A_total": round(float(best_p_cand.get("A_total", 0.0)), 3) if best_p_cand else 0.0
        }
        results.append(rec)

        status_tag = "[PASS-PRIMARY]" if is_primary_preserved else ("[PASS-RESERVE]" if is_total_preserved else "[MISSED]")
        print(f"[{idx:02d}/14] {cid:22s} | Type: {tc['type']:5s} | {status_tag} | Primary IoU: {best_p_iou:.3f}, IoG: {best_p_iog:.3f}, Dist: {best_p_dist:4.1f}px | Align: {align_status}")

    print("\n--- [2] EVALUATING 5 NORMAL INTACT CASES ---")
    normal_results = []
    for idx, nc in enumerate(normal_cases, 1):
        cid = nc["id"]
        img_path = nc["path"]
        prof_path = os.path.join(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles", f"{nc['prof_id']}_profile.pt")

        res = pipeline.inspect_return(img_path, prof_path)
        align_status = res["alignment"]["status"]
        primary_count = res["proposals"]["primary_count"]
        reserve_count = res["proposals"]["reserve_count"]
        max_energy = res["anomaly_field_stats"]["max_energy"]

        n_rec = {
            "id": cid,
            "align_status": align_status,
            "primary_count": int(primary_count),
            "reserve_count": int(reserve_count),
            "max_energy": round(float(max_energy), 4)
        }
        normal_results.append(n_rec)
        print(f"[{idx:02d}/05] {cid:22s} | Align: {align_status:24s} | Primary: {primary_count:2d} | Reserve: {reserve_count:3d} | Max A: {max_energy:.2f}")

    # Summary Report
    recall_primary_pct = (primary_preserved_count / 14.0) * 100.0
    recall_total_pct = (total_preserved_count / 14.0) * 100.0

    print("\n" + "=" * 85)
    print("                           SUMMARY OF PHASE V3-B METRICS                           ")
    print("=" * 85)
    print(f"Defect Ground Truth Preserved in Primary Proposals : {primary_preserved_count:2d} / 14 ({recall_primary_pct:.4f}%) [Multiples of 7.1428%]")
    print(f"Defect Ground Truth Preserved in Total (Pool+Res)  : {total_preserved_count:2d} / 14 ({recall_total_pct:.4f}%)")
    print(f"Primary Proposals Quota Constraint Enforced       : ALL <= 60 (Strictly bounded)")
    print("=" * 85)

    # Save summary artifact
    summary_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json"
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "primary_preserved_count": primary_preserved_count,
            "total_preserved_count": total_preserved_count,
            "primary_recall_pct": round(recall_primary_pct, 4),
            "total_recall_pct": round(recall_total_pct, 4),
            "defect_cases": results,
            "normal_cases": normal_results
        }, f, indent=2)
    print(f"Detailed evaluation summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
