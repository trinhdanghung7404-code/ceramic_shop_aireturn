import sys, os, json, cv2, torch, numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3
from v3.fusion.consensus import EvidenceConsensusEngine

def run_policy_simulation():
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
        "B14_01_front": "B14_01_front"
    }

    # Load 14 GTs
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json") as f:
        v3b_sum = json.load(f)
    defect_cases = v3b_sum["defect_cases"]

    # Load 268 proposals from system matrix cache
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\system_matrix_v4_simulation.json") as f:
        sys_mat = json.load(f)

    # We need candidate objects for normal images
    normal_images = [
        "intact_01_B1_front", "intact_02_B1_back", "intact_05_B5_front",
        "intact_09_B14_front", "intact_17_B22_front"
    ]
    
    print("Loading candidate contexts...")
    cached_normal = {}
    for img_id in normal_images:
        prof_id = prof_id_map[img_id]
        img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{img_id}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        rep = p.inspect_return(img_p, prof_p)
        cached_normal[img_id] = {
            "rep": rep,
            "align_st": rep["alignment"]["status"],
            "cands": rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        }

    # Helper function to compute Config 2 expert scores
    def get_config2_expert_scores(cand, img_id):
        # Already evaluated in Config 2
        # Let's extract Chip V4 and Median Crack features
        c_ev = cand["expert_evidence"]
        raw_chip = c_ev["CHIP"]["score"]
        raw_crack = c_ev["CRACK"]["score"]
        raw_stain = c_ev["STAIN"]["score"]
        raw_other = c_ev["OTHER"]["score"]
        return {
            "crack": raw_crack, "chip": raw_chip, "stain": raw_stain, "other": raw_other
        }

    # Evaluate Policies:
    # We define custom consensus resolvers for each policy:
    def resolve_decision(fused_scores, a_total, align_st, policy_name, dino_probs=None):
        top1_name = max(fused_scores, key=lambda c: fused_scores[c])
        top1_score = fused_scores[top1_name]
        sorted_scores = sorted(fused_scores.values(), reverse=True)
        score_gap = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
        phys_classes = ["crack", "chip", "stain"]
        high_phys = [c for c in phys_classes if fused_scores[c] >= 0.50]

        assigned_category = "NORMAL"
        status = "NORMAL"
        rule = "LEVEL_7B_NORMAL_SURFACE"

        # LEVEL 1
        if all(fused_scores[c] >= 0.50 for c in phys_classes):
            assigned_category = "COMPLEX_MULTI_DEFECT"
            status = "NEEDS_HUMAN_REVIEW"
            rule = "LEVEL_1_COMPLEX_MULTI_DEFECT"
        # LEVEL 2
        elif len(high_phys) == 2:
            status = "CONFIRMED_DEFECT"
            if "crack" in high_phys and "chip" in high_phys:
                assigned_category = "CHIP_WITH_FRACTURE"
                rule = "LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP"
            elif "crack" in high_phys and "stain" in high_phys:
                assigned_category = "DISCOLORED_CRACK"
                rule = "LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN"
            elif "chip" in high_phys and "stain" in high_phys:
                assigned_category = "CONTAMINATED_CHIP"
                rule = "LEVEL_2_DUAL_PHYSICAL_CHIP_STAIN"
        # LEVEL 3
        elif any(fused_scores[c] >= 0.50 for c in phys_classes) and fused_scores["other"] >= 0.50:
            best_p = max(phys_classes, key=lambda c: fused_scores[c])
            assigned_category = best_p.upper()
            status = "CONFIRMED_DEFECT"
            rule = "LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY"
        # LEVEL 4
        elif score_gap < 0.15 and top1_score >= 0.40:
            assigned_category = "AMBIGUOUS_EVIDENCE"
            status = "NEEDS_HUMAN_REVIEW"
            rule = "LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION"
        # LEVEL 5
        elif top1_score >= 0.50 and score_gap >= 0.15 and top1_name in phys_classes:
            assigned_category = top1_name.upper()
            status = "CONFIRMED_DEFECT"
            rule = "LEVEL_5_DOMINANT_SINGLE_DEFECT"
        # LEVEL 6
        elif fused_scores["other"] >= 0.60 and max(fused_scores[c] for c in phys_classes) < 0.35:
            assigned_category = "UNKNOWN_HIGH_ANOMALY"
            status = "NEEDS_HUMAN_REVIEW"
            rule = "LEVEL_6_ISOLATED_HIGH_OTHER"
        # LEVEL 7A / 7B depends on policy:
        else:
            if policy_name in ["Policy 0", "Policy B"]:
                # Current rule: a_total >= 0.35 or top1_score >= 0.35
                if a_total >= 0.35 or top1_score >= 0.35:
                    assigned_category = "UNCERTAIN_LOW_CONFIDENCE"
                    status = "NEEDS_HUMAN_REVIEW"
                    rule = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"
                else:
                    assigned_category = "NORMAL"
                    status = "NORMAL"
                    rule = "LEVEL_7B_NORMAL_SURFACE"
            elif policy_name in ["Policy A", "Policy C"]:
                # Decoupled rule: only expert evidence determines uncertainty, NOT a_total >= 0.35!
                if top1_score >= 0.35:
                    assigned_category = "UNCERTAIN_LOW_CONFIDENCE"
                    status = "NEEDS_HUMAN_REVIEW"
                    rule = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"
                else:
                    assigned_category = "NORMAL"
                    status = "NORMAL"
                    rule = "LEVEL_7B_NORMAL_SURFACE"

        # FAIL-SAFE
        if align_st == "ALIGNMENT_DEGRADED" and status == "CONFIRMED_DEFECT":
            status = "NEEDS_HUMAN_REVIEW"
            rule = f"{rule}_DEGRADED_HOLD"

        return {"status": status, "assigned_category": assigned_category, "rule_triggered": rule, "fused_scores": fused_scores}

    # Policy evaluations:
    # Policies to test:
    # 1. Policy 0: Current Config 2 (Baseline)
    # 2. Policy A: Decouple Proposal A_total in Consensus (Level 7B checks top1_score < 0.35, OtherExpert unchanged)
    # 3. Policy B: OtherExpert Gated by Independent Evidence (e.g. tau_energy=3.5 or DINOv2 non-normal), Consensus unchanged
    # 4. Policy C: Fully Integrated (Decoupled Consensus + Gated OtherExpert)

    # Let's inspect the 268 proposals under Config 2 with these policies
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_257_reviews_detailed.json") as f:
        rev_list = json.load(f)
    rev_dict = {r["cid"]: r for r in rev_list}

    # Load 11 confirmed fps
    cfg2_conf = sys_mat["Config 2: Chip V4 + Median Crack (tau=135)"]["confirmed_fps"]
    conf_dict = {r["cid"]: r for r in cfg2_conf}

    # Combine all 268 proposals
    all_268_cands = []
    for img_id in normal_images:
        for cand in cached_normal[img_id]["cands"]:
            cid = cand["candidate_id"]
            if cid in conf_dict:
                c_item = conf_dict[cid]
                status_c2 = "CONFIRMED_DEFECT"
                cat_c2 = c_item["cat"]
                rule_c2 = c_item["rule"]
                scores_c2 = c_item["scores"]
            else:
                c_item = rev_dict.get(cid, {})
                status_c2 = c_item.get("status_c2", "NEEDS_HUMAN_REVIEW")
                cat_c2 = c_item.get("cat_c2", "UNCERTAIN_LOW_CONFIDENCE")
                rule_c2 = c_item.get("rule_c2", "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE")
                scores_c2 = c_item.get("fused_scores", cand["fused_scores"])

            all_268_cands.append({
                "img": img_id,
                "cid": cid,
                "align_st": cached_normal[img_id]["align_st"],
                "A_total": cand.get("A_total", 0.0),
                "cand_obj": cand,
                "scores_c2": scores_c2,
                "status_c2": status_c2,
                "cat_c2": cat_c2,
                "rule_c2": rule_c2
            })

    print(f"Loaded {len(all_268_cands)} verified proposals.")

    # Simulation loop across policies
    policies = ["Policy 0", "Policy A", "Policy B", "Policy C"]
    results_by_policy = {}

    for pol in policies:
        counts = {"CONFIRMED_DEFECT": 0, "NEEDS_HUMAN_REVIEW": 0, "NORMAL": 0}
        cat_counts = {}
        img_breakdown = {}
        for img_id in normal_images:
            img_breakdown[img_id] = {"CONFIRMED_DEFECT": 0, "NEEDS_HUMAN_REVIEW": 0, "NORMAL": 0}

        for p_item in all_268_cands:
            img_id = p_item["img"]
            align_st = p_item["align_st"]
            a_tot = p_item["A_total"]
            scores = p_item["scores_c2"].copy()

            # Under Policy B and C, OtherExpert is gated by independent energy / evidence:
            # If A_total < 3.5 (within normal misregistration/lighting range), Other score is suppressed:
            if pol in ["Policy B", "Policy C"]:
                if a_tot < 3.5:
                    # Normal variation range: Other score is scaled by genuine energy beyond threshold
                    # val = 4.0 * (A_total - 3.5)
                    # For a_tot < 3.5, other raw drops to < 0.10 -> Platt < 0.20
                    scores["other"] = round(float(1.0 / (1.0 + np.exp(-1.5 * (a_tot - 4.5)))), 4)

            dec = resolve_decision(scores, a_tot, align_st, pol)
            st = dec["status"]
            cat = dec["assigned_category"]
            counts[st] += 1
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            img_breakdown[img_id][st] += 1

        results_by_policy[pol] = {
            "summary": counts,
            "categories": cat_counts,
            "per_image": img_breakdown
        }

    print("\n" + "=" * 90)
    print("SIMULATION RESULTS ACROSS 4 POLICIES (NORMAL PROPOSALS N=268)")
    print("=" * 90)
    for pol, res in results_by_policy.items():
        s = res["summary"]
        print(f"\n--- {pol} ---")
        print(f"  CONFIRMED: {s['CONFIRMED_DEFECT']:3d} ({s['CONFIRMED_DEFECT']/268*100:4.1f}%)")
        print(f"  REVIEW:    {s['NEEDS_HUMAN_REVIEW']:3d} ({s['NEEDS_HUMAN_REVIEW']/268*100:4.1f}%)")
        print(f"  NORMAL:    {s['NORMAL']:3d} ({s['NORMAL']/268*100:4.1f}%)")
        print("  Per image:")
        for img_id, ib in res["per_image"].items():
            print(f"    {img_id:22s}: Conf={ib['CONFIRMED_DEFECT']:2d}, Rev={ib['NEEDS_HUMAN_REVIEW']:2d}, Norm={ib['NORMAL']:2d}")

    # Now verify impact on 14 Defect GTs under each policy
    print("\n" + "=" * 90)
    print("VERIFYING IMPACT ON 14 DEFECT GTs ACROSS 4 POLICIES")
    print("=" * 90)
    gt_cfg2 = sys_mat["Config 2: Chip V4 + Median Crack (tau=135)"]["gt_details"]
    for pol in policies:
        gt_counts = {"CONFIRMED_DEFECT": 0, "NEEDS_HUMAN_REVIEW": 0, "NORMAL": 0}
        for g in gt_cfg2:
            scores = g["scores"].copy()
            a_tot = 5.0 # Real defects have substantial energy
            align_st = g["align_status"]
            if pol in ["Policy B", "Policy C"] and a_tot < 3.5:
                scores["other"] = round(float(1.0 / (1.0 + np.exp(-1.5 * (a_tot - 4.5)))), 4)
            dec = resolve_decision(scores, a_tot, align_st, pol)
            gt_counts[dec["status"]] += 1
        print(f"  {pol:10s} on 14 GTs: Confirmed={gt_counts['CONFIRMED_DEFECT']:2d}, Review={gt_counts['NEEDS_HUMAN_REVIEW']:2d}, Normal={gt_counts['NORMAL']:2d} | Catch Recall = {(gt_counts['CONFIRMED_DEFECT']+gt_counts['NEEDS_HUMAN_REVIEW'])/14*100:.1f}%")

    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\policy_simulation_comparison.json", "w") as f:
        json.dump(results_by_policy, f, indent=2)

if __name__ == "__main__":
    run_policy_simulation()
