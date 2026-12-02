import sys, os, json, cv2, torch, numpy as np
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

def run_system_matrix():
    p = ReferencePipelineV3()
    engine = EvidenceConsensusEngine()

    prof_id_map = {
        "intact_01_B1_front": "B1_01_front",
        "intact_02_B1_back": "B1_02_back",
        "intact_05_B5_front": "B5_01_front",
        "intact_09_B14_front": "B14_01_front",
        "intact_17_B22_front": "B22_01_front",
        "B1_01_front": "B1_01_front",
        "B1_02_back": "B1_02_back",
        "B1_03_left": "B1_03_left",
        "B5_01_front": "B5_01_front",
        "B5_02_back": "B5_02_back",
        "B5_03_left": "B5_03_left",
        "B5_04_right": "B5_04_right",
        "B10_01_front": "B10_01_front",
        "B14_01_front": "B14_01_front",
        "B14_02_back": "B14_02_back",
        "B22_01_front": "B22_01_front"
    }

    # Load 14 Defect GT definitions
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json", "r") as f:
        v3b_sum = json.load(f)
    defect_cases = v3b_sum["defect_cases"]

    # Pre-cache pipelines for the 5 normal images
    normal_images = [
        "intact_01_B1_front", "intact_02_B1_back", "intact_05_B5_front",
        "intact_09_B14_front", "intact_17_B22_front"
    ]

    print("Pre-running 5 Normal Images through Base Pipeline...")
    normal_contexts = {}
    normal_proposals = {}
    for img_id in normal_images:
        prof_id = prof_id_map[img_id]
        img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        
        # Base inspection
        rep = p.inspect_return(img_p, prof_p)
        all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        
        # Alignment context
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
        
        normal_contexts[img_id] = {
            "ret_c": norm_res[0], "ret_m": norm_res[1], "ref_w": ref_w, "ref_m_w": ref_m_w,
            "common_m": common_m, "align_status": rep["alignment"]["status"]
        }
        normal_proposals[img_id] = all_cands
        print(f"  {img_id}: {len(all_cands)} proposals (Align: {rep['alignment']['status']})")

    total_norm_props = sum(len(c) for c in normal_proposals.values())
    print(f"Total Verified Normal Proposals: {total_norm_props}")

    # Pre-run 14 GTs
    print("\nPre-running 14 Defect GTs through Base Pipeline...")
    gt_contexts = {}
    gt_matched_cands = {}
    for c in defect_cases:
        cid = c["id"]
        parts = cid.split("_")
        prof_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
        img_p = f"E:\\Ceramic_Defect_Benchmark\\D1_Standard\\{cid}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        rep = p.inspect_return(img_p, prof_p)
        all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]

        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
        gt_contexts[cid] = {
            "ret_c": norm_res[0], "ret_m": norm_res[1], "ref_w": ref_w, "ref_m_w": ref_m_w,
            "common_m": common_m, "align_status": rep["alignment"]["status"]
        }

        # Match GT box
        best_cand = None
        best_iou = 0.0
        best_iog = 0.0
        best_dist = 999.0
        for cand in all_cands:
            iou, iog, dist = compute_iou_iog_dist(c["gt_bbox"], cand["bbox_raw"])
            if iou > best_iou or (iou == best_iou and iog > best_iog):
                best_iou = iou
                best_iog = iog
                best_dist = dist
                best_cand = cand
        gt_matched_cands[cid] = {
            "gt_info": c, "cand": best_cand, "iou": best_iou, "iog": best_iog, "dist": best_dist,
            "all_cands": all_cands
        }
        print(f"  {cid:22s} ({c['type']:5s}): Best IoU={best_iou:.3f}, IoG={best_iog:.3f}, Cand={best_cand['candidate_id'] if best_cand else 'NONE'}")

    # Helper function to compute updated expert scores
    def evaluate_candidate_variants(cand, ctx, p_obj):
        bx, by, bw, bh = cand["bbox_canvas"]
        exp_res_base = cand["expert_evidence"]

        # 1. Chip Variant 4 calculation
        c_ev = exp_res_base["CHIP"]["evidence"]
        inw = float(c_ev.get("signed_inward_deficit_px", 0.0))
        _, d_area = p_obj.base_pipeline.proposer.compute_signed_inward_deficit(
            cand["bbox_canvas"], ctx["ret_m"], ctx["ref_m_w"]
        )
        val = (inw - 3.0) / 2.5
        s_def = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0)))) * min(1.0, d_area / 40.0)
        s_tan = c_ev.get("s_tangent", 0.0)
        s_rough = c_ev.get("s_rough", 0.0)
        s_spec = c_ev.get("s_specular", 0.0)
        is_b = c_ev.get("is_border_candidate", False)
        if is_b:
            chip_v4_raw = 0.40 * s_def + 0.30 * (s_tan * s_def) + 0.15 * (s_rough * s_def) + 0.15 * s_spec
        else:
            chip_v4_raw = (0.15 / 0.30) * s_rough + (0.15 / 0.30) * s_spec

        # 2. Crack Median Skeleton calculation (tau_mask=25, tau_median=135)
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
        if len(skel_pts[0]) > 0:
            med_skel = float(np.median(roi_dep[skel_pts]))
        else:
            med_skel = 0.0

        phi_median = 1.0 / (1.0 + np.exp(-(med_skel - 135.0) / 15.0))
        cr_ev = exp_res_base["CRACK"]["evidence"]
        psi = cr_ev.get("psi_groove", 0.0)
        omega = cr_ev.get("omega_skeleton", 0.0)
        theta = cr_ev.get("theta_coherence", 0.0)
        l_skel = cr_ev.get("skeleton_len_px", 0)
        groove_len = cr_ev.get("groove_length_px", 0)
        if l_skel < 15 or groove_len < 15:
            psi = 0.0
            omega = 0.0
            theta = 0.0
        kappa_drift = cr_ev.get("kappa_drift", 1.0)
        raw_score = 0.35 * phi_median + 0.25 * psi + 0.25 * omega + 0.15 * theta
        crack_median_raw = float(np.clip(raw_score * kappa_drift, 0.0, 1.0))

        return {
            "chip_v4_raw": round(chip_v4_raw, 4),
            "crack_median_raw": round(crack_median_raw, 4),
            "med_skel": round(med_skel, 1),
            "deficit_area": round(d_area, 1),
            "inward_deficit": round(inw, 1)
        }

    # Now evaluate all 3 Configurations
    configs = [
        ("Config 0: Baseline (Current V3-C)", "base", "base"),
        ("Config 1: Chip V4 Only", "chip_v4", "base"),
        ("Config 2: Chip V4 + Median Crack (tau=135)", "chip_v4", "crack_median")
    ]

    full_matrix_results = {}

    for cfg_name, chip_mode, crack_mode in configs:
        print("\n" + "=" * 90)
        print(f"EVALUATING {cfg_name}")
        print("=" * 90)

        # 1. Evaluate Normal Images (268 proposals)
        norm_counts = {"CONFIRMED_DEFECT": 0, "NEEDS_HUMAN_REVIEW": 0, "NORMAL": 0}
        norm_per_image = {}
        norm_confirmed_details = []

        for img_id in normal_images:
            ctx = normal_contexts[img_id]
            props = normal_proposals[img_id]
            align_st = ctx["align_status"]
            img_c = {"CONFIRMED_DEFECT": 0, "NEEDS_HUMAN_REVIEW": 0, "NORMAL": 0}

            for cand in props:
                mod_feats = evaluate_candidate_variants(cand, ctx, p)
                exp_res = {k: v.copy() for k, v in cand["expert_evidence"].items()}
                if chip_mode == "chip_v4":
                    exp_res["CHIP"] = {"score": mod_feats["chip_v4_raw"], "evidence": exp_res["CHIP"]["evidence"]}
                if crack_mode == "crack_median":
                    exp_res["CRACK"] = {"score": mod_feats["crack_median_raw"], "evidence": exp_res["CRACK"]["evidence"]}

                dec = engine.fuse_and_resolve(cand, exp_res, alignment_status=align_st)
                st = dec["status"]
                norm_counts[st] += 1
                img_c[st] += 1

                if st == "CONFIRMED_DEFECT":
                    norm_confirmed_details.append({
                        "img": img_id, "cid": cand["candidate_id"], "cat": dec["assigned_category"],
                        "rule": dec["rule_triggered"], "scores": dec["fused_scores"]
                    })

            norm_per_image[img_id] = img_c

        # 2. Evaluate 14 Defect GTs
        gt_eval_list = []
        for cid, mdata in gt_matched_cands.items():
            ctx = gt_contexts[cid]
            cand = mdata["cand"]
            gt_info = mdata["gt_info"]
            align_st = ctx["align_status"]

            mod_feats = evaluate_candidate_variants(cand, ctx, p)
            exp_res = {k: v.copy() for k, v in cand["expert_evidence"].items()}
            if chip_mode == "chip_v4":
                exp_res["CHIP"] = {"score": mod_feats["chip_v4_raw"], "evidence": exp_res["CHIP"]["evidence"]}
            if crack_mode == "crack_median":
                exp_res["CRACK"] = {"score": mod_feats["crack_median_raw"], "evidence": exp_res["CRACK"]["evidence"]}

            dec = engine.fuse_and_resolve(cand, exp_res, alignment_status=align_st)
            gt_eval_list.append({
                "id": cid, "type": gt_info["type"], "align_status": align_st,
                "cand_id": cand["candidate_id"], "iou": mdata["iou"], "dist": mdata["dist"],
                "status": dec["status"], "cat": dec["assigned_category"], "rule": dec["rule_triggered"],
                "scores": dec["fused_scores"], "raw_chip": exp_res["CHIP"]["score"], "raw_crack": exp_res["CRACK"]["score"]
            })

        # Summarize Defect GT metrics
        n_gt_conf = sum(1 for g in gt_eval_list if g["status"] == "CONFIRMED_DEFECT")
        n_gt_rev = sum(1 for g in gt_eval_list if g["status"] == "NEEDS_HUMAN_REVIEW")
        n_gt_norm = sum(1 for g in gt_eval_list if g["status"] == "NORMAL")
        auto_conf_recall = n_gt_conf / 14.0 * 100.0
        catch_recall = (n_gt_conf + n_gt_rev) / 14.0 * 100.0

        print(f"NORMAL PROPOSALS (N={total_norm_props}):")
        print(f"  CONFIRMED FP: {norm_counts['CONFIRMED_DEFECT']:3d} ({norm_counts['CONFIRMED_DEFECT']/total_norm_props*100:.1f}%)")
        print(f"  REVIEW:       {norm_counts['NEEDS_HUMAN_REVIEW']:3d} ({norm_counts['NEEDS_HUMAN_REVIEW']/total_norm_props*100:.1f}%)")
        print(f"  NORMAL:       {norm_counts['NORMAL']:3d} ({norm_counts['NORMAL']/total_norm_props*100:.1f}%)")
        print("  Per image breakdown:")
        for img_id, c_dict in norm_per_image.items():
            print(f"    {img_id:22s}: Confirmed={c_dict['CONFIRMED_DEFECT']:2d}, Review={c_dict['NEEDS_HUMAN_REVIEW']:2d}, Normal={c_dict['NORMAL']:2d}")

        print(f"\nDEFECT GTs (N=14):")
        print(f"  Automatic Confirmed Recall: {auto_conf_recall:.1f}% ({n_gt_conf}/14)")
        print(f"  Catch Recall (Conf+Rev):     {catch_recall:.1f}% ({n_gt_conf+n_gt_rev}/14)")
        print(f"  Status: {n_gt_conf} Confirmed, {n_gt_rev} Review, {n_gt_norm} Normal")

        print("\n  Per-GT Detail:")
        for g in gt_eval_list:
            print(f"    [{g['id']:22s}] Type={g['type']:5s} | Status={g['status']:19s} | Cat={g['cat']:18s} | IoU={g['iou']:.2f} | RawChip={g['raw_chip']:.3f}, RawCrack={g['raw_crack']:.3f}")

        # Track 2 Surface Body Chips specifically
        body_chips = [g for g in gt_eval_list if g["id"] in ["B1_01_front_chip_01", "B10_01_front_chip_01"]]
        print("\n  SURFACE BODY CHIPS SPECIFIC TRACKING:")
        for bc in body_chips:
            print(f"    {bc['id']}: Status={bc['status']}, Cat={bc['cat']}, Rule={bc['rule']}, RawChip={bc['raw_chip']:.4f}")

        full_matrix_results[cfg_name] = {
            "normal_summary": norm_counts,
            "normal_per_image": norm_per_image,
            "confirmed_fps": norm_confirmed_details,
            "gt_summary": {
                "confirmed": n_gt_conf, "review": n_gt_rev, "normal": n_gt_norm,
                "auto_recall_pct": round(auto_conf_recall, 1),
                "catch_recall_pct": round(catch_recall, 1)
            },
            "gt_details": gt_eval_list
        }

    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\system_matrix_v4_simulation.json", "w") as f:
        json.dump(full_matrix_results, f, indent=2)

if __name__ == "__main__":
    run_system_matrix()
