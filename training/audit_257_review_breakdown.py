import sys, os, json, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3
from v3.fusion.consensus import EvidenceConsensusEngine

def audit_257_reviews():
    p = ReferencePipelineV3()
    engine = EvidenceConsensusEngine()

    prof_id_map = {
        "intact_01_B1_front": "B1_01_front",
        "intact_02_B1_back": "B1_02_back",
        "intact_05_B5_front": "B5_01_front",
        "intact_09_B14_front": "B14_01_front",
        "intact_17_B22_front": "B22_01_front"
    }
    normal_images = [
        "intact_01_B1_front", "intact_02_B1_back", "intact_05_B5_front",
        "intact_09_B14_front", "intact_17_B22_front"
    ]

    all_reviewed_proposals = []
    rule_counts_cfg2 = {}
    group_counts_cfg2 = {
        "GROUP_1_ALIGNMENT_DEGRADED_FAILSAFE": 0,
        "GROUP_2_EXPERT_CONFLICT_AMBIGUOUS": 0,
        "GROUP_3_UNCERTAIN_LOW_CONFIDENCE": 0,
        "GROUP_4_CONSENSUS_DEFAULT_RULE_7A": 0,
        "GROUP_5_OTHER_HIGH_ANOMALY": 0
    }

    for img_id in normal_images:
        prof_id = prof_id_map[img_id]
        img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        
        rep = p.inspect_return(img_p, prof_p)
        align_st = rep["alignment"]["status"]
        all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]

        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])

        for cand in all_cands:
            cid = cand["candidate_id"]
            bx, by, bw, bh = cand["bbox_canvas"]
            a_tot = cand.get("A_total", 0.0)
            area = cand.get("area_px", cand.get("area", bw * bh))

            # Chip V4 calculation
            c_ev = cand["expert_evidence"]["CHIP"]["evidence"]
            inw = float(c_ev.get("signed_inward_deficit_px", 0.0))
            _, d_area = p.base_pipeline.proposer.compute_signed_inward_deficit(
                cand["bbox_canvas"], norm_res[1], ref_m_w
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

            # Median Crack calculation
            roi_ret_lab = cv2.cvtColor(norm_res[0][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2LAB).astype(np.float32)
            roi_ref_lab = cv2.cvtColor(ref_w[by:by+bh, bx:bx+bw], cv2.COLOR_BGR2LAB).astype(np.float32)
            roi_cm = common_m[by:by+bh, bx:bx+bw]
            roi_dep = np.maximum(0.0, roi_ref_lab[:, :, 0] - roi_ret_lab[:, :, 0])
            roi_dep[roi_cm == 0] = 0.0
            groove_bin = (roi_dep >= 25.0).astype(np.uint8) * 255
            if np.sum(groove_bin > 0) >= 3:
                skel = cv2.ximgproc.thinning(groove_bin, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
            else:
                skel = np.zeros_like(groove_bin)
            skel_pts = np.where(skel > 0)
            med_skel = float(np.median(roi_dep[skel_pts])) if len(skel_pts[0]) > 0 else 0.0
            phi_median = 1.0 / (1.0 + np.exp(-(med_skel - 135.0) / 15.0))
            cr_ev = cand["expert_evidence"]["CRACK"]["evidence"]
            psi = cr_ev.get("psi_groove", 0.0)
            omega = cr_ev.get("omega_skeleton", 0.0)
            theta = cr_ev.get("theta_coherence", 0.0)
            l_skel = len(skel_pts[0])
            groove_len = cr_ev.get("groove_length_px", 0)
            if l_skel < 15 or groove_len < 15:
                psi, omega, theta = 0.0, 0.0, 0.0
            kappa_drift = cr_ev.get("kappa_drift", 1.0)
            crack_median_raw = float(np.clip((0.35 * phi_median + 0.25 * psi + 0.25 * omega + 0.15 * theta) * kappa_drift, 0.0, 1.0))

            # Run Config 0, 1, 2
            # 1. Config 0
            d0 = engine.fuse_and_resolve(cand, cand["expert_evidence"], alignment_status=align_st)
            
            # 2. Config 1
            exp_c1 = {k: v.copy() for k, v in cand["expert_evidence"].items()}
            exp_c1["CHIP"] = {"score": round(chip_v4_raw, 4), "evidence": exp_c1["CHIP"]["evidence"]}
            d1 = engine.fuse_and_resolve(cand, exp_c1, alignment_status=align_st)

            # 3. Config 2
            exp_c2 = {k: v.copy() for k, v in cand["expert_evidence"].items()}
            exp_c2["CHIP"] = {"score": round(chip_v4_raw, 4), "evidence": exp_c2["CHIP"]["evidence"]}
            exp_c2["CRACK"] = {"score": round(crack_median_raw, 4), "evidence": exp_c2["CRACK"]["evidence"]}
            d2 = engine.fuse_and_resolve(cand, exp_c2, alignment_status=align_st)

            status_c2 = d2["status"]
            rule_c2 = d2["rule_triggered"]
            cat_c2 = d2["assigned_category"]

            if status_c2 == "NEEDS_HUMAN_REVIEW":
                rule_counts_cfg2[rule_c2] = rule_counts_cfg2.get(rule_c2, 0) + 1
                
                # Classify into 5 requested groups
                if align_st == "ALIGNMENT_DEGRADED" and "DEGRADED_HOLD" in rule_c2:
                    grp = "GROUP_1_ALIGNMENT_DEGRADED_FAILSAFE"
                elif rule_c2 == "LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION":
                    grp = "GROUP_2_EXPERT_CONFLICT_AMBIGUOUS"
                elif rule_c2 == "LEVEL_6_ISOLATED_HIGH_OTHER":
                    grp = "GROUP_5_OTHER_HIGH_ANOMALY"
                elif rule_c2 == "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE":
                    # Check whether it was triggered because a_total >= 0.35 or scores >= 0.35
                    f_scores = d2["fused_scores"]
                    top1_s = max(f_scores.values())
                    if top1_s < 0.35 and a_tot >= 0.35:
                        grp = "GROUP_4_CONSENSUS_DEFAULT_RULE_7A" # Triggered solely by A_total >= 0.35 default!
                    else:
                        grp = "GROUP_3_UNCERTAIN_LOW_CONFIDENCE"
                else:
                    grp = "GROUP_1_ALIGNMENT_DEGRADED_FAILSAFE" if align_st == "ALIGNMENT_DEGRADED" else "GROUP_4_CONSENSUS_DEFAULT_RULE_7A"

                group_counts_cfg2[grp] += 1

                all_reviewed_proposals.append({
                    "img": img_id,
                    "cid": cid,
                    "align_status": align_st,
                    "A_total": round(a_tot, 2),
                    "area_px": area,
                    "med_skel": round(med_skel, 1),
                    "raw_scores": {
                        "crack": round(crack_median_raw, 4),
                        "chip": round(chip_v4_raw, 4),
                        "stain": cand["expert_evidence"]["STAIN"]["score"],
                        "other": cand["expert_evidence"]["OTHER"]["score"]
                    },
                    "fused_scores": d2["fused_scores"],
                    "status_c0": d0["status"], "cat_c0": d0["assigned_category"],
                    "status_c1": d1["status"], "cat_c1": d1["assigned_category"],
                    "status_c2": d2["status"], "cat_c2": d2["assigned_category"],
                    "rule_c2": rule_c2,
                    "review_group": grp
                })

    print(f"Total Reviewed Proposals analyzed: {len(all_reviewed_proposals)}")
    print("\nBreakdown by Rule in Config 2:")
    for r, cnt in sorted(rule_counts_cfg2.items(), key=lambda x: x[1], reverse=True):
        print(f"  {r:50s}: {cnt:3d}")

    print("\nBreakdown by 5 Requested Groups in Config 2:")
    for g, cnt in group_counts_cfg2.items():
        print(f"  {g:45s}: {cnt:3d}")

    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_257_reviews_detailed.json", "w") as f:
        json.dump(all_reviewed_proposals, f, indent=2)

if __name__ == "__main__":
    audit_257_reviews()
