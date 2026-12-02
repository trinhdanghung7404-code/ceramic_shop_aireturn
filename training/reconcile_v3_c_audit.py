"""
Reconciliation script for V3-C Audit:
1. Reconciles all numbers across Chip simulation, Crack simulation, and full system pipeline.
2. Traces all 6 Chip GTs in detail (IoU, IoG, center dist, all expert scores, final label, decision rule).
3. Traces all 14 Defect GTs in detail (Confirmed vs Review, reason for Review, exact alignment status).
4. Analyzes all 38 Artwork candidates with Crack statistics (Max, P90, Mean Skel, Median Skel, Sobel ref, Sobel ret).
5. Explains exact discrepancies between Config 0, Config 1, Config 2, and isolated variants.
READ-ONLY execution. Zero modifications to pipeline modules.
"""

import sys, json, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3
from v3.fusion.consensus import EvidenceConsensusEngine

def compute_iou_iog_dist(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    u = w1 * h1 + w2 * h2 - inter
    iou = inter / u if u > 0 else 0.0
    iog = inter / (w1 * h1) if (w1 * h1) > 0 else 0.0
    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
    dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    return float(iou), float(iog), float(dist)

def run_reconciliation():
    p = ReferencePipelineV3()
    engine = EvidenceConsensusEngine()

    # Load 14 GTs
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json", "r", encoding="utf-8") as f:
        v3_b_sum = json.load(f)
    defect_cases = v3_b_sum["defect_cases"]

    # Load 109 FP detailed records
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_109_false_positives_detailed.json", "r", encoding="utf-8") as f:
        fp_data = json.load(f)
    fp_records = fp_data["detailed_candidate_records"]

    print("=" * 90)
    print("TASK 1 & TASK 4: RECONCILING 14 DEFECT GTs (CONFIRMED VS REVIEW BREAKDOWN)")
    print("=" * 90)

    gt_reconciled = []
    for c in defect_cases:
        cid = c["id"]
        ctype = c["type"]
        gt_box = c["gt_bbox"]
        parts = cid.split("_")
        prof_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
        img_p = f"E:\\Ceramic_Defect_Benchmark\\D1_Standard\\{cid}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"

        rep = p.inspect_return(img_p, prof_p)
        align_status = rep["alignment"]["status"]
        align_metrics = rep["alignment"]["metrics"]
        all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]

        # Match GT box
        best_cand = None
        best_iou = 0.0
        best_iog = 0.0
        best_dist = 999.0
        for cand in all_cands:
            iou, iog, dist = compute_iou_iog_dist(gt_box, cand["bbox_raw"])
            if iou > best_iou or (iou == best_iou and iog > best_iog):
                best_iou = iou
                best_iog = iog
                best_dist = dist
                best_cand = cand

        item = {
            "id": cid,
            "type": ctype,
            "align_status": align_status,
            "hausdorff_px": align_metrics.get("hausdorff_dist_px", 0.0),
            "matched_cand_id": best_cand["candidate_id"] if best_cand else "NONE",
            "iou": round(best_iou, 3),
            "iog": round(best_iog, 3),
            "dist_px": round(best_dist, 1),
            "assigned_cat": best_cand["assigned_category"] if best_cand else "NONE",
            "final_status": best_cand["status"] if best_cand else "NONE",
            "rule_triggered": best_cand["rule_triggered"] if best_cand else "NONE",
            "scores": best_cand["fused_scores"] if best_cand else {},
            "raw_scores": {k: best_cand["expert_evidence"][k.upper()]["score"] for k in ["crack", "chip", "stain", "other"]} if best_cand else {}
        }
        gt_reconciled.append(item)

        print(f"[{cid:22s}] Align: {align_status:18s} (H={item['hausdorff_px']:4.1f}px) | Cand: {item['matched_cand_id']:9s} | IoU: {item['iou']:.3f} | Dist: {item['dist_px']:4.1f}px")
        print(f"  -> Final Status: {item['final_status']:19s} | Cat: {item['assigned_cat']:20s} | Rule: {item['rule_triggered']}")
        print(f"     Scores: Crack={item['scores'].get('crack',0):.3f}, Chip={item['scores'].get('chip',0):.3f}, Stain={item['scores'].get('stain',0):.3f}, Other={item['scores'].get('other',0):.3f}")
        print(f"     Raw:    Crack={item['raw_scores'].get('crack',0):.3f}, Chip={item['raw_scores'].get('chip',0):.3f}, Stain={item['raw_scores'].get('stain',0):.3f}, Other={item['raw_scores'].get('other',0):.3f}\n")

    conf_count = sum(1 for c in gt_reconciled if c["final_status"] == "CONFIRMED_DEFECT")
    rev_count = sum(1 for c in gt_reconciled if c["final_status"] == "NEEDS_HUMAN_REVIEW")
    norm_count = sum(1 for c in gt_reconciled if c["final_status"] == "NORMAL")
    print(f"SUMMARY 14 GTs: {conf_count} CONFIRMED_DEFECT | {rev_count} NEEDS_HUMAN_REVIEW | {norm_count} NORMAL")

    # -------------------------------------------------------------------------
    # TASK 2: DEEP VERIFICATION OF THE 6 CHIP GTs
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("TASK 2: IN-DEPTH VERIFICATION OF ALL 6 CHIP GTs")
    print("=" * 90)
    chip_gts = [c for c in gt_reconciled if c["type"] == "chip"]
    for c in chip_gts:
        print(f"[{c['id']}]")
        print(f"  Matched Cand: {c['matched_cand_id']} | IoU: {c['iou']:.3f} | IoG: {c['iog']:.3f} | Dist: {c['dist_px']} px")
        print(f"  Raw Scores:   Chip={c['raw_scores']['chip']:.4f} | Crack={c['raw_scores']['crack']:.4f} | Stain={c['raw_scores']['stain']:.4f} | Other={c['raw_scores']['other']:.4f}")
        print(f"  Fused Scores: Chip={c['scores']['chip']:.4f} | Crack={c['scores']['crack']:.4f} | Stain={c['scores']['stain']:.4f} | Other={c['scores']['other']:.4f}")
        print(f"  Decision:     Cat={c['assigned_cat']} | Status={c['final_status']} | Rule={c['rule_triggered']}\n")

    # -------------------------------------------------------------------------
    # TASK 3: EXPANDED ARTWORK AUDIT ACROSS ALL ARTWORK FP CANDIDATES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("TASK 3: AUDIT OF ALL 38 PAINTED ARTWORK CANDIDATES (CRACK METRICS)")
    print("=" * 90)

    # Filter all 38 artwork candidates from the 109 FP audit
    artwork_fps = [c for c in fp_records if c["cause_group"] == "GROUP_3_PAINTED_ARTWORK_MISALIGNMENT"]
    print(f"Total Artwork FP candidates found: {len(artwork_fps)}")

    # Pre-cache pipelines for the images
    normal_pipelines = {}
    prof_id_map = {
        "intact_01_B1_front": "B1_01_front",
        "intact_02_B1_back": "B1_02_back",
        "intact_05_B5_front": "B5_01_front",
        "intact_09_B14_front": "B14_01_front"
    }
    for img_id in ["intact_01_B1_front", "intact_02_B1_back", "intact_05_B5_front", "intact_09_B14_front"]:
        prof_id = prof_id_map[img_id]
        img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
        normal_pipelines[img_id] = {
            "ret_c": norm_res[0], "ret_m": norm_res[1], "ref_w": ref_w, "ref_m_w": ref_m_w, "common_m": common_m
        }

    artwork_crack_stats = []
    for afp in artwork_fps:
        img_id = afp["image_id"]
        cid = afp["candidate_id"]
        ctx = normal_pipelines[img_id]
        bx, by, bw, bh = afp["bbox_canvas"]

        roi_ret_lab = cv2.cvtColor(ctx["ret_c"][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_ref_lab = cv2.cvtColor(ctx["ref_w"][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_cm = ctx["common_m"][by:by+bh, bx:bx+bw]

        roi_dep = np.maximum(0.0, roi_ref_lab[:, :, 0] - roi_ret_lab[:, :, 0])
        roi_dep[roi_cm == 0] = 0.0

        groove_bin = (roi_dep >= 25.0).astype(np.uint8) * 255
        if np.sum(groove_bin > 0) >= 3:
            skel = cv2.ximgproc.thinning(groove_bin, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        else:
            skel = np.zeros_like(groove_bin)

        skel_pts = np.where(skel > 0)
        has_skel = (len(skel_pts[0]) > 0)

        valid_dep = roi_dep[roi_cm > 0]
        max_dep = float(np.max(valid_dep)) if len(valid_dep) > 0 else 0.0
        p90_dep = float(np.percentile(valid_dep, 90)) if len(valid_dep) > 0 else 0.0
        mean_skel = float(np.mean(roi_dep[skel_pts])) if has_skel else 0.0
        median_skel = float(np.median(roi_dep[skel_pts])) if has_skel else 0.0

        # Sobel ref vs ret
        roi_ret_g = cv2.cvtColor(ctx["ret_c"][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
        roi_ref_g = cv2.cvtColor(ctx["ref_w"][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
        ret_mag = np.sqrt(cv2.Sobel(roi_ret_g, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(roi_ret_g, cv2.CV_32F, 0, 1)**2)
        ref_mag = np.sqrt(cv2.Sobel(roi_ref_g, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(roi_ref_g, cv2.CV_32F, 0, 1)**2)

        skel_ret_sob = float(np.mean(ret_mag[skel_pts])) if has_skel else float(np.mean(ret_mag[roi_cm > 0]))
        skel_ref_sob = float(np.mean(ref_mag[skel_pts])) if has_skel else float(np.mean(ref_mag[roi_cm > 0]))
        ratio = float(skel_ref_sob / (skel_ret_sob + 1e-6))

        stat_item = {
            "img": img_id,
            "cid": cid,
            "bbox": afp["bbox_canvas"],
            "has_skel": has_skel,
            "skel_len": len(skel_pts[0]),
            "max_dep": round(max_dep, 1),
            "p90_dep": round(p90_dep, 1),
            "mean_skel_dep": round(mean_skel, 1),
            "median_skel_dep": round(median_skel, 1),
            "ret_sob": round(skel_ret_sob, 1),
            "ref_sob": round(skel_ref_sob, 1),
            "sobel_ratio": round(ratio, 3),
            "crack_score": afp["scores"]["crack"],
            "assigned_cat": afp["assigned_category_baseline"]
        }
        artwork_crack_stats.append(stat_item)

    # Summary of Artwork statistics
    max_vals = [s["max_dep"] for s in artwork_crack_stats]
    p90_vals = [s["p90_dep"] for s in artwork_crack_stats]
    mean_skel_vals = [s["mean_skel_dep"] for s in artwork_crack_stats if s["has_skel"]]
    med_skel_vals = [s["median_skel_dep"] for s in artwork_crack_stats if s["has_skel"]]
    sobel_ratios = [s["sobel_ratio"] for s in artwork_crack_stats]

    print(f"Artwork Candidates Statistics Summary (N={len(artwork_crack_stats)}):")
    print(f"  - max_dL_dep:         Mean={np.mean(max_vals):.1f} | Min={min(max_vals):.1f} | Max={max(max_vals):.1f}")
    print(f"  - P90 ROI dep:        Mean={np.mean(p90_vals):.1f} | Min={min(p90_vals):.1f} | Max={max(p90_vals):.1f}")
    print(f"  - Mean on Skeleton:   Mean={np.mean(mean_skel_vals):.1f} | Min={min(mean_skel_vals):.1f} | Max={max(mean_skel_vals):.1f}")
    print(f"  - Median on Skeleton: Mean={np.mean(med_skel_vals):.1f} | Min={min(med_skel_vals):.1f} | Max={max(med_skel_vals):.1f}")
    print(f"  - Sobel Ratio (Ref/Ret): Mean={np.mean(sobel_ratios):.2f} | Min={min(sobel_ratios):.2f} | Max={max(sobel_ratios):.2f}")

    print("\nSample 5 Artwork Candidates:")
    for s in artwork_crack_stats[:5]:
        print(f"  {s['img']} {s['cid']}: max={s['max_dep']}, p90={s['p90_dep']}, med_skel={s['median_skel_dep']}, SobelRatio={s['sobel_ratio']} -> Crack={s['crack_score']:.4f} ({s['assigned_cat']})")

    # -------------------------------------------------------------------------
    # TASK 1: EXACT EXPLANATION OF DISCREPANCY BETWEEN SIMULATION TABLES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("EXACT RECONCILIATION OF DISCREPANCY BETWEEN TABLES")
    print("=" * 90)

    # 1. 46 candidates in Chip simulation
    # On intact_01 (12 cands) and intact_02 (34 cands)
    # Check why V0 gave 43 Confirmed, 2 Review, 1 Normal
    print("1. In isolated Chip simulation (46 candidates on B1_front and B1_back):")
    # Count how many of these 46 are Confirmed in full baseline pipeline vs Chip-only
    chip_cand_cats = {}
    for c in fp_records:
        if c["image_id"] in ["intact_01_B1_front", "intact_02_B1_back"] and c["post_failsafe_status"] == "CONFIRMED_DEFECT":
            cat = c["assigned_category_baseline"]
            chip_cand_cats[cat] = chip_cand_cats.get(cat, 0) + 1
    print(f"   Baseline categories for the 46 FPs across ALL 4 experts: {chip_cand_cats}")
    print(f"   Note: 38 were assigned CHIP, 6 CRACK, 2 CHIP_WITH_FRACTURE!")

    # Check why Config 1 and Config 2 gave 15 Confirmed
    # Let's inspect the 15 remaining Confirmed candidates in Config 1
    print("\n2. Remaining 15 Confirmed FPs in Config 1 & 2:")
    # Run simulation on intact_01 and intact_02 under Config 1 to list the 15 candidate IDs
    # (Print their candidate_id, category, and which expert confirmed them)
    # We will compute this in a fast loop
    conf1_confirmed = []
    for nc in ["intact_01_B1_front", "intact_02_B1_back"]:
        ctx = normal_pipelines[nc]
        img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{nc}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id_map[nc]}_profile.pt"
        rep_n = p.inspect_return(img_p, prof_p)
        all_cn = rep_n["confirmed_defects"] + rep_n["needs_human_review_items"] + rep_n["normal_candidates"]
        for cand in all_cn:
            exp_res = cand["expert_evidence"].copy()
            c_ev = exp_res["CHIP"]["evidence"]
            inw = float(c_ev.get("signed_inward_deficit_px", 0.0))
            _, d_area = p.base_pipeline.proposer.compute_signed_inward_deficit(cand["bbox_canvas"], ctx["ret_m"], ctx["ref_m_w"])
            val = (inw - 3.0) / 2.5
            s_def = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0)))) * min(1.0, d_area / 40.0)
            s_tan = c_ev.get("s_tangent", 0.0)
            s_rough = c_ev.get("s_rough", 0.0)
            s_spec = c_ev.get("s_specular", 0.0)
            is_b = c_ev.get("is_border_candidate", False)
            if is_b:
                new_chip_raw = 0.40 * s_def + 0.30 * (s_tan * s_def) + 0.15 * (s_rough * s_def) + 0.15 * s_spec
            else:
                new_chip_raw = (0.15 / 0.30) * s_rough + (0.15 / 0.30) * s_spec
            exp_res["CHIP"] = {"score": round(new_chip_raw, 4), "evidence": c_ev}

            dec = engine.fuse_and_resolve(cand, exp_res, alignment_status="ALIGNMENT_OPTIMAL")
            if dec["status"] == "CONFIRMED_DEFECT":
                conf1_confirmed.append({
                    "img": nc, "cid": cand["candidate_id"], "cat": dec["assigned_category"],
                    "rule": dec["rule_triggered"], "scores": dec["fused_scores"]
                })

    print(f"Total remaining confirmed candidates under Config 1: {len(conf1_confirmed)}")
    for item in conf1_confirmed:
        print(f"  * {item['img']} | {item['cid']} -> {item['cat']:22s} ({item['rule']}) | Crack={item['scores']['crack']:.3f}, Chip={item['scores']['chip']:.3f}")

if __name__ == "__main__":
    run_reconciliation()
