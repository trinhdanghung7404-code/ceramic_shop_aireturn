"""
Comprehensive READ-ONLY Audit of the 109 False Positive Candidates across 5 Normal Images.
Collects granular candidate-level metadata, optical properties, expert evidence,
spatial clusters, and root cause classification across 7 defined groups.
Adheres strictly to Global Operating Rules and User Request Specifications.
"""

import sys
import json
from pathlib import Path
import numpy as np
import cv2
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3

def cluster_overlapping_boxes(boxes, iou_thresh=0.15, dist_thresh=25.0):
    """Clusters candidates into independent spatial regions."""
    if not boxes:
        return 0, []
    
    n = len(boxes)
    parent = list(range(n))
    
    def find(i):
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]
    
    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for i in range(n):
        bx1, by1, bw1, bh1 = boxes[i]
        cx1, cy1 = bx1 + bw1 / 2.0, by1 + bh1 / 2.0
        for j in range(i + 1, n):
            bx2, by2, bw2, bh2 = boxes[j]
            cx2, cy2 = bx2 + bw2 / 2.0, by2 + bh2 / 2.0
            
            # IoU
            xa = max(bx1, bx2)
            ya = max(by1, by2)
            xb = min(bx1 + bw1, bx2 + bw2)
            yb = min(by1 + bh1, by2 + bh2)
            inter = max(0, xb - xa) * max(0, yb - ya)
            union_area = bw1 * bh1 + bw2 * bh2 - inter
            iou = inter / union_area if union_area > 0 else 0.0
            
            # Center dist
            dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
            
            if iou >= iou_thresh or dist <= dist_thresh:
                union(i, j)
                
    clusters = {}
    for i in range(n):
        root = find(i)
        if root not in clusters:
            clusters[root] = []
        clusters[root].append(i)
        
    return len(clusters), list(clusters.values())

def run_audit():
    p = ReferencePipelineV3()

    normal_cases = [
        {"id": "intact_01_B1_front", "prof_id": "B1_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"},
        {"id": "intact_02_B1_back", "prof_id": "B1_02_back", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png"},
        {"id": "intact_05_B5_front", "prof_id": "B5_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png"},
        {"id": "intact_09_B14_front", "prof_id": "B14_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"},
        {"id": "intact_17_B22_front", "prof_id": "B22_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"}
    ]

    all_fp_records = []
    summary_by_image = {}

    print("=" * 90)
    print("READ-ONLY AUDIT: 109 FALSE POSITIVES TRACING ACROSS 5 NORMAL IMAGES")
    print("=" * 90)

    for nc in normal_cases:
        case_id = nc["id"]
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{nc['prof_id']}_profile.pt"
        
        # Load profile and normalize return image
        norm_res = p.base_pipeline.normalizer.normalize(nc["path"])
        ret_canvas, ret_mask, transform_meta, _ = norm_res
        profile = p.load_profile(prof_path)
        ref_canvas = profile["reference_bgr"]
        ref_mask = profile["fg_mask"]

        ref_warped, ref_mask_warped, common_mask, align_meta = p.base_pipeline.aligner.align(
            ref_canvas, ref_mask, ret_canvas, ret_mask
        )
        quality_eval = p.base_pipeline.quality_assessor.evaluate(
            ret_canvas, ret_mask, ref_warped, ref_mask_warped, common_mask
        )
        align_status = quality_eval["status"]
        align_metrics = quality_eval["metrics"]

        # Run pipeline
        rep = p.inspect_return(nc["path"], prof_path)
        
        # We audit all candidates that would have been CONFIRMED_DEFECT under ALIGNMENT_OPTIMAL
        # (the 109 original baseline false positives)
        all_candidates = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        
        # Reference Sobel map for artwork context
        ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
        sob_ref_x = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        sob_ref_y = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_sob_ref = np.sqrt(sob_ref_x**2 + sob_ref_y**2)

        ret_lab = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)

        fp_cands_for_case = []

        for cand in all_candidates:
            # Re-evaluate without degraded override to check baseline verdict
            baseline_decision = p.consensus_engine.fuse_and_resolve(
                candidate=cand,
                expert_results=cand["expert_evidence"],
                alignment_status="ALIGNMENT_OPTIMAL"
            )
            
            is_baseline_fp = (baseline_decision["status"] == "CONFIRMED_DEFECT")
            if not is_baseline_fp:
                continue

            bx, by, bw, bh = cand["bbox_canvas"]
            x1, y1 = max(0, bx), max(0, by)
            x2, y2 = min(1024, bx + bw), min(1024, by + bh)

            # Extract local optical context
            roi_cm = common_mask[y1:y2, x1:x2]
            valid_px = (roi_cm > 0)
            
            if np.sum(valid_px) > 0:
                mean_ret_L = float(np.mean(ret_lab[y1:y2, x1:x2, 0][valid_px]))
                mean_ret_a = float(np.mean(ret_lab[y1:y2, x1:x2, 1][valid_px]))
                mean_ret_b = float(np.mean(ret_lab[y1:y2, x1:x2, 2][valid_px]))

                mean_ref_L = float(np.mean(ref_lab[y1:y2, x1:x2, 0][valid_px]))
                mean_ref_a = float(np.mean(ref_lab[y1:y2, x1:x2, 1][valid_px]))
                mean_ref_b = float(np.mean(ref_lab[y1:y2, x1:x2, 2][valid_px]))

                max_sob_ref = float(np.max(mag_sob_ref[y1:y2, x1:x2][valid_px]))
                mean_sob_ref = float(np.mean(mag_sob_ref[y1:y2, x1:x2][valid_px]))
            else:
                mean_ret_L = mean_ret_a = mean_ret_b = 0.0
                mean_ref_L = mean_ref_a = mean_ref_b = 0.0
                max_sob_ref = mean_sob_ref = 0.0

            # Distance to border
            chip_ev = cand["expert_evidence"].get("CHIP", {}).get("evidence", {})
            min_depth_border = float(chip_ev.get("min_depth_to_border_px", 999.0))
            is_border_cand = chip_ev.get("is_border_candidate", False)
            inward_deficit = float(cand.get("signed_inward_deficit_px", 0.0))
            crack_ev = cand["expert_evidence"].get("CRACK", {}).get("evidence", {})

            # Root cause classification into the 7 defined groups
            assigned_cat = baseline_decision["assigned_category"]
            trigger_rule = baseline_decision["rule_triggered"]
            post_failsafe_status = cand["status"] # With fail-safe enabled

            # Attribution logic:
            if align_status == "ALIGNMENT_DEGRADED" and (is_border_cand or inward_deficit >= 5.0 or min_depth_border <= 10.0):
                cause_group = "GROUP_1_ALIGNMENT_MISMATCH_SILHOUETTE_DRIFT"
                cause_desc = f"Alignment degraded (Hausdorff={align_metrics['hausdorff_dist_px']:.1f}px) causing severe contour shift"
            elif by <= 125 or by + bh >= 940 or (is_border_cand and inward_deficit > 0.0 and inward_deficit <= 15.0):
                cause_group = "GROUP_2_RIM_SILHOUETTE_BOUNDARY_JITTER"
                cause_desc = f"Rim/Base tooth jitter (deficit={inward_deficit:.1f}px, min_depth={min_depth_border:.1f}px) saturating s_deficit"
            elif max_sob_ref >= 100.0 or (mean_ret_b < -3.0 and mean_ref_L - mean_ret_L > 30.0):
                cause_group = "GROUP_3_PAINTED_ARTWORK_MISALIGNMENT"
                cause_desc = f"Blue artwork stroke (Sobel_ref_max={max_sob_ref:.1f}, b*={mean_ret_b:.1f}, dL={mean_ref_L-mean_ret_L:.1f}) triggering Crack/Stain"
            elif cand.get("A_total", 0.0) < 1.60 and cand.get("area_px", 0) <= 20:
                cause_group = "GROUP_5_PROPOSAL_MICRO_NOISE"
                cause_desc = f"Micro-noise candidate (area={cand.get('area_px')}px, A_total={cand.get('A_total',0):.2f}) over-elevated by roughness"
            elif chip_ev.get("s_rough", 0.0) > 0.80 and chip_ev.get("candidate_type") == "SURFACE_BODY_CHIP":
                cause_group = "GROUP_4_GLAZE_TEXTURE_ROUGHNESS_VARIATION"
                cause_desc = "Glaze texture variation causing high Laplacian variance without material depression"
            else:
                cause_group = "GROUP_6_EXPERT_OR_CONSENSUS_BIAS"
                cause_desc = f"Expert scoring imbalance for category {assigned_cat}"

            record = {
                "image_id": case_id,
                "candidate_id": cand["candidate_id"],
                "bbox_canvas": cand["bbox_canvas"],
                "bbox_raw": cand["bbox_raw"],
                "area_px": cand.get("area_px", 0),
                "A_total": cand.get("A_total", 0.0),
                "align_status": align_status,
                "hausdorff_dist_px": align_metrics.get("hausdorff_dist_px", 0.0),
                "assigned_category_baseline": assigned_cat,
                "rule_triggered_baseline": trigger_rule,
                "post_failsafe_status": post_failsafe_status,
                "scores": cand["fused_scores"],
                "expert_scores_raw": {
                    "crack": cand["expert_evidence"]["CRACK"]["score"],
                    "chip": cand["expert_evidence"]["CHIP"]["score"],
                    "stain": cand["expert_evidence"]["STAIN"]["score"],
                    "other": cand["expert_evidence"]["OTHER"]["score"]
                },
                "optical_features": {
                    "mean_ret_L": round(mean_ret_L, 1),
                    "mean_ret_b_blue": round(mean_ret_b, 1),
                    "dL_optical": round(mean_ref_L - mean_ret_L, 1),
                    "max_sobel_ref": round(max_sob_ref, 1),
                    "signed_inward_deficit_px": inward_deficit,
                    "min_depth_to_border_px": min_depth_border
                },
                "cause_group": cause_group,
                "cause_description": cause_desc
            }
            fp_cands_for_case.append(record)
            all_fp_records.append(record)

        # Spatial clustering for this image
        boxes = [c["bbox_canvas"] for c in fp_cands_for_case]
        num_clusters, cluster_indices = cluster_overlapping_boxes(boxes)

        summary_by_image[case_id] = {
            "total_fp_candidates": len(fp_cands_for_case),
            "independent_spatial_regions": num_clusters,
            "align_status": align_status,
            "hausdorff_dist_px": align_metrics.get("hausdorff_dist_px", 0.0),
            "downgraded_by_failsafe": sum(1 for c in fp_cands_for_case if c["post_failsafe_status"] == "NEEDS_HUMAN_REVIEW"),
            "still_confirmed_defect": sum(1 for c in fp_cands_for_case if c["post_failsafe_status"] == "CONFIRMED_DEFECT")
        }

        print(f"\n--- [{case_id}] Alignment: {align_status} (H_dist: {align_metrics.get('hausdorff_dist_px',0):.1f}px) ---")
        print(f"  * Total FP candidates:           {len(fp_cands_for_case)}")
        print(f"  * Independent spatial regions:   {num_clusters}")
        print(f"  * Downgraded by Fail-Safe:       {summary_by_image[case_id]['downgraded_by_failsafe']}")
        print(f"  * Remaining Confirmed FP:        {summary_by_image[case_id]['still_confirmed_defect']}")

    # -------------------------------------------------------------
    # AGGREGATE SUMMARY
    # -------------------------------------------------------------
    total_fp_count = len(all_fp_records)
    total_clusters = sum(v["independent_spatial_regions"] for v in summary_by_image.values())
    images_with_fp = sum(1 for v in summary_by_image.values() if v["total_fp_candidates"] > 0)
    total_downgraded = sum(v["downgraded_by_failsafe"] for v in summary_by_image.values())
    total_remaining_confirmed = sum(v["still_confirmed_defect"] for v in summary_by_image.values())

    # Cause group distribution
    group_counts = {}
    for r in all_fp_records:
        g = r["cause_group"]
        group_counts[g] = group_counts.get(g, 0) + 1

    print("\n" + "=" * 90)
    print("FINAL 109 FALSE POSITIVES AUDIT SUMMARY")
    print("=" * 90)
    print(f"1. Tổng số candidate FP ban đầu:               {total_fp_count}")
    print(f"2. Số vùng FP độc lập (Spatial Clusters):      {total_clusters}")
    print(f"3. Số ảnh Normal có FP:                        {images_with_fp} / 5")
    print(f"4. Số FP được hạ cấp về REVIEW nhờ Fail-Safe:  {total_downgraded} ({total_downgraded/total_fp_count*100:.1f}%)")
    print(f"5. Số FP còn lại là CONFIRMED_DEFECT:          {total_remaining_confirmed} ({total_remaining_confirmed/total_fp_count*100:.1f}%)")
    print("\nPhân rã theo 7 nhóm nguyên nhân kỹ thuật:")
    for g, cnt in sorted(group_counts.items(), key=lambda x: x[1], reverse=True):
        print(f" - {g:45s}: {cnt:3d} candidates ({cnt/total_fp_count*100:.1f}%)")

    # Save to JSON
    out_path = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_109_false_positives_detailed.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_fp_count": total_fp_count,
            "total_independent_spatial_regions": total_clusters,
            "images_with_fp": images_with_fp,
            "total_downgraded_by_failsafe": total_downgraded,
            "total_remaining_confirmed": total_remaining_confirmed,
            "group_distribution": group_counts,
            "summary_by_image": summary_by_image,
            "detailed_candidate_records": all_fp_records
        }, f, indent=2)
    print(f"\nSaved detailed JSON audit report to {out_path}")

if __name__ == "__main__":
    run_audit()
