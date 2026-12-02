import sys, os, json, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3
from v3.fusion.consensus import EvidenceConsensusEngine

def trace_50_confirmed_and_policy_c():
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

    # Pre-cache pipelines for the 5 normal images
    normal_contexts = {}
    for img_id in normal_images:
        prof_id = prof_id_map[img_id]
        img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        
        rep = p.inspect_return(img_p, prof_p)
        all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
        b_res = p.base_pipeline.inspect_return(img_p, prof_p)
        primary_proposals = b_res["proposals"]["primary_proposals"]
        pri_dict = {pr["id"]: pr for pr in primary_proposals}

        normal_contexts[img_id] = {
            "ret_c": norm_res[0], "ret_m": norm_res[1], "ref_w": ref_w, "ref_m_w": ref_m_w,
            "common_m": common_m, "align_status": rep["alignment"]["status"],
            "all_cands": all_cands, "pri_dict": pri_dict
        }

    # Evaluate all 268 candidates under both Policy 0 (Config 2) and Policy C
    eval_records = []

    for img_id in normal_images:
        ctx = normal_contexts[img_id]
        align_st = ctx["align_status"]

        for cand in ctx["all_cands"]:
            cid = cand["candidate_id"]
            bx, by, bw, bh = cand["bbox_canvas"]
            pr_data = ctx["pri_dict"].get(cid, {})
            a_tot = cand.get("A_total", pr_data.get("A_total", 0.0))
            area = cand.get("area_px", pr_data.get("area_px", bw * bh))
            zone = pr_data.get("zone", "UNKNOWN")
            tier_flag = pr_data.get("tier_flag", pr_data.get("tier", "UNKNOWN"))

            # 1. Chip V4 calculation with full sub-component breakdown
            c_ev = cand["expert_evidence"]["CHIP"]["evidence"]
            inw = float(c_ev.get("signed_inward_deficit_px", 0.0))
            _, d_area = p.base_pipeline.proposer.compute_signed_inward_deficit(
                cand["bbox_canvas"], ctx["ret_m"], ctx["ref_m_w"]
            )
            val = (inw - 3.0) / 2.5
            s_def = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0)))) * min(1.0, d_area / 40.0)
            s_tan = float(c_ev.get("s_tangent", 0.0))
            s_rough = float(c_ev.get("s_rough", 0.0))
            s_spec = float(c_ev.get("s_specular", 0.0))
            is_b = bool(c_ev.get("is_border_candidate", False))

            if is_b:
                chip_v4_raw = 0.40 * s_def + 0.30 * (s_tan * s_def) + 0.15 * (s_rough * s_def) + 0.15 * s_spec
            else:
                chip_v4_raw = (0.15 / 0.30) * s_rough + (0.15 / 0.30) * s_spec

            # 2. Crack Median Skeleton calculation (tau=135, tau_mask=25)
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

            # 3. Stain raw
            stain_raw = cand["expert_evidence"]["STAIN"]["score"]

            # 4. Other raw (Config 2 / Baseline formula)
            other_raw_base = cand["expert_evidence"]["OTHER"]["score"]

            # 5. Other raw (Policy C formula: requires energy > 3.5 or suppressed)
            # In Policy C simulation: if a_tot < 3.5, other is suppressed based on energy beyond 3.5
            if a_tot < 3.5:
                other_raw_pol_c = float(1.0 / (1.0 + np.exp(-1.5 * (a_tot - 4.5))))
            else:
                other_raw_pol_c = other_raw_base

            # Decisions under Policy 0 (Config 2)
            exp_p0 = {
                "CRACK": {"score": round(crack_median_raw, 4), "evidence": cr_ev},
                "CHIP": {"score": round(chip_v4_raw, 4), "evidence": c_ev},
                "STAIN": {"score": round(stain_raw, 4), "evidence": cand["expert_evidence"]["STAIN"]["evidence"]},
                "OTHER": {"score": round(other_raw_base, 4), "evidence": cand["expert_evidence"]["OTHER"]["evidence"]}
            }
            dec_p0 = engine.fuse_and_resolve(cand, exp_p0, alignment_status=align_st)

            # Decisions under Policy C
            exp_pC = {
                "CRACK": {"score": round(crack_median_raw, 4), "evidence": cr_ev},
                "CHIP": {"score": round(chip_v4_raw, 4), "evidence": c_ev},
                "STAIN": {"score": round(stain_raw, 4), "evidence": cand["expert_evidence"]["STAIN"]["evidence"]},
                "OTHER": {"score": round(other_raw_pol_c, 4), "evidence": cand["expert_evidence"]["OTHER"]["evidence"]}
            }
            # Custom consensus resolution for Policy C:
            # - Uses exp_pC fused scores
            # - Consensus Level 7A/7B does NOT use a_total >= 0.35
            fused_pC = {
                "crack": engine.platt_scale(crack_median_raw),
                "chip": engine.platt_scale(chip_v4_raw),
                "stain": engine.platt_scale(stain_raw),
                "other": engine.platt_scale(other_raw_pol_c)
            }
            # DINO bonus
            dino_probs = cand.get("dino_probabilities")
            if dino_probs is not None:
                p_norm = float(dino_probs.get("normal", 0.0))
                for c_k in ["crack", "chip", "stain"]:
                    p_c = float(dino_probs.get(c_k, 0.0))
                    fused_pC[c_k] += engine.compute_dino_bonus(fused_pC[c_k], p_c, p_norm)

            top1_c = max(fused_pC, key=lambda k: fused_pC[k])
            top1_s = fused_pC[top1_c]
            sorted_s = sorted(fused_pC.values(), reverse=True)
            gap = sorted_s[0] - sorted_s[1]
            phys = ["crack", "chip", "stain"]
            high_p = [k for k in phys if fused_pC[k] >= 0.50]

            if all(fused_pC[k] >= 0.50 for k in phys):
                cat_c, stat_c, rule_c = "COMPLEX_MULTI_DEFECT", "NEEDS_HUMAN_REVIEW", "LEVEL_1_COMPLEX_MULTI_DEFECT"
            elif len(high_p) == 2:
                stat_c = "CONFIRMED_DEFECT"
                cat_c = "CHIP_WITH_FRACTURE" if ("crack" in high_p and "chip" in high_p) else "DISCOLORED_CRACK"
                rule_c = "LEVEL_2_DUAL_PHYSICAL"
            elif any(fused_pC[k] >= 0.50 for k in phys) and fused_pC["other"] >= 0.50:
                best_k = max(phys, key=lambda k: fused_pC[k])
                cat_c, stat_c, rule_c = best_k.upper(), "CONFIRMED_DEFECT", "LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY"
            elif gap < 0.15 and top1_s >= 0.40:
                cat_c, stat_c, rule_c = "AMBIGUOUS_EVIDENCE", "NEEDS_HUMAN_REVIEW", "LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION"
            elif top1_s >= 0.50 and gap >= 0.15 and top1_c in phys:
                cat_c, stat_c, rule_c = top1_c.upper(), "CONFIRMED_DEFECT", "LEVEL_5_DOMINANT_SINGLE_DEFECT"
            elif fused_pC["other"] >= 0.60 and max(fused_pC[k] for k in phys) < 0.35:
                cat_c, stat_c, rule_c = "UNKNOWN_HIGH_ANOMALY", "NEEDS_HUMAN_REVIEW", "LEVEL_6_ISOLATED_HIGH_OTHER"
            elif top1_s >= 0.35:
                cat_c, stat_c, rule_c = "UNCERTAIN_LOW_CONFIDENCE", "NEEDS_HUMAN_REVIEW", "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"
            else:
                cat_c, stat_c, rule_c = "NORMAL", "NORMAL", "LEVEL_7B_NORMAL_SURFACE"

            if align_st == "ALIGNMENT_DEGRADED" and stat_c == "CONFIRMED_DEFECT":
                stat_c = "NEEDS_HUMAN_REVIEW"
                rule_c = f"{rule_c}_DEGRADED_HOLD"

            eval_records.append({
                "img": img_id,
                "cid": cid,
                "bbox": cand["bbox_canvas"],
                "zone": zone,
                "tier_flag": tier_flag,
                "A_total": round(a_tot, 2),
                "area_px": area,
                "is_border": is_b,
                "inward_deficit": round(inw, 2),
                "deficit_area": round(d_area, 2),
                "s_def": round(s_def, 4),
                "s_tan": round(s_tan, 4),
                "s_rough": round(s_rough, 4),
                "s_spec": round(s_spec, 4),
                "chip_v4_raw": round(chip_v4_raw, 4),
                "chip_fused_p0": round(dec_p0["fused_scores"]["chip"], 4),
                "chip_fused_pC": round(fused_pC["chip"], 4),
                "other_fused_p0": round(dec_p0["fused_scores"]["other"], 4),
                "other_fused_pC": round(fused_pC["other"], 4),
                "scores_p0": dec_p0["fused_scores"],
                "status_p0": dec_p0["status"],
                "cat_p0": dec_p0["assigned_category"],
                "rule_p0": dec_p0["rule_triggered"],
                "scores_pC": {k: round(v, 4) for k, v in fused_pC.items()},
                "status_pC": stat_c,
                "cat_pC": cat_c,
                "rule_pC": rule_c
            })

    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\policy_c_deep_trace_268.json", "w") as f:
        json.dump(eval_records, f, indent=2)

    # 1. Total summary for Policy 0 vs Policy C
    print("=" * 80)
    print("RECONCILIATION SUMMARY ACROSS 268 CANDIDATES")
    print("=" * 80)
    for p_name, st_key in [("Policy 0 (Config 2)", "status_p0"), ("Policy C", "status_pC")]:
        cnts = {}
        for r in eval_records:
            cnts[r[st_key]] = cnts.get(r[st_key], 0) + 1
        print(f"{p_name}: {cnts}")

    # Per image breakdown in Policy C
    print("\nPolicy C Breakdown Per Image:")
    img_cnts = {}
    for r in eval_records:
        img = r["img"]
        st = r["status_pC"]
        if img not in img_cnts:
            img_cnts[img] = {"CONFIRMED_DEFECT": 0, "NEEDS_HUMAN_REVIEW": 0, "NORMAL": 0}
        img_cnts[img][st] += 1
    for img, c in img_cnts.items():
        print(f"  {img:22s}: Confirmed={c['CONFIRMED_DEFECT']:2d}, Review={c['NEEDS_HUMAN_REVIEW']:2d}, Normal={c['NORMAL']:2d}")

    # Check 50 Confirmed FPs in Policy C
    conf50 = [r for r in eval_records if r["status_pC"] == "CONFIRMED_DEFECT"]
    print(f"\nTotal Confirmed FPs in Policy C: {len(conf50)}")
    conf50_cats = {}
    for r in conf50:
        conf50_cats[r["cat_pC"]] = conf50_cats.get(r["cat_pC"], 0) + 1
    print(f"Categories of 50 Confirmed FPs: {conf50_cats}")

    # Check 39 candidates that shifted from REVIEW in Policy 0 to CONFIRMED in Policy C
    shifted_39 = [r for r in eval_records if r["status_p0"] == "NEEDS_HUMAN_REVIEW" and r["status_pC"] == "CONFIRMED_DEFECT"]
    print(f"\nTotal shifted from REVIEW (Policy 0) to CONFIRMED (Policy C): {len(shifted_39)}")
    shifted_imgs = {}
    for r in shifted_39:
        shifted_imgs[r["img"]] = shifted_imgs.get(r["img"], 0) + 1
    print(f"Shifted by image: {shifted_imgs}")

    # Inspect B22 candidates that became CONFIRMED in Policy C
    b22_conf = [r for r in conf50 if r["img"] == "intact_17_B22_front"]
    print(f"\nB22 Confirmed candidates in Policy C (N={len(b22_conf)}):")
    for r in b22_conf:
        print(f"  {r['cid']}: Cat={r['cat_pC']} Rule={r['rule_pC']} Scores={r['scores_pC']} ChipRaw={r['chip_v4_raw']} is_border={r['is_border']} s_rough={r['s_rough']} s_spec={r['s_spec']}")

if __name__ == "__main__":
    trace_50_confirmed_and_policy_c()
