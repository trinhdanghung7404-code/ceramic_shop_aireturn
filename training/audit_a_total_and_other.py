import sys, os, json, numpy as np
from pathlib import Path

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3
from v3.fusion.consensus import EvidenceConsensusEngine

def analyze_a_total_and_other():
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

    all_props = []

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
        b_res = p.base_pipeline.inspect_return(img_p, prof_p)
        primary_proposals = b_res["proposals"]["primary_proposals"]
        pri_dict = {pr["id"]: pr for pr in primary_proposals}

        for cand in all_cands:
            cid = cand["candidate_id"]
            pr_data = pri_dict.get(cid, {})
            a_tot = cand.get("A_total", pr_data.get("A_total", 0.0))
            zone = pr_data.get("zone", "UNKNOWN")
            tier_flag = pr_data.get("tier_flag", pr_data.get("tier", "UNKNOWN"))
            area = cand.get("area_px", pr_data.get("area_px", 0))

            # Scores in current pipeline (Config 0 / Baseline)
            f_scores_c0 = cand["fused_scores"]
            rule_c0 = cand["rule_triggered"]
            status_c0 = cand["status"]

            # Other Expert raw and platt
            c_ev = cand["expert_evidence"]
            other_raw = c_ev["OTHER"]["score"]
            other_fused = f_scores_c0["other"]
            other_evidence = c_ev["OTHER"]["evidence"]

            all_props.append({
                "img": img_id,
                "cid": cid,
                "align_st": align_st,
                "A_total": float(a_tot),
                "area_px": int(area),
                "zone": zone,
                "tier_flag": tier_flag,
                "scores_c0": f_scores_c0,
                "status_c0": status_c0,
                "rule_c0": rule_c0,
                "other_raw": float(other_raw),
                "other_fused": float(other_fused),
                "other_evidence": other_evidence,
                "cand_obj": cand,
                "ret_m": norm_res[1],
                "ref_m_w": ref_m_w,
                "common_m": common_m,
                "ret_c": norm_res[0],
                "ref_w": ref_w
            })

    print(f"Total Primary Proposals analyzed: {len(all_props)}")

    # 1. A_total Distribution Analysis
    a_vals = [p["A_total"] for p in all_props]
    print("\n" + "=" * 80)
    print("TASK 1: A_TOTAL DISTRIBUTION ACROSS ALL 268 PRIMARY PROPOSALS")
    print("=" * 80)
    print(f"Count:    {len(a_vals)}")
    print(f"Min:      {np.min(a_vals):.4f}")
    print(f"Max:      {np.max(a_vals):.4f}")
    print(f"Mean:     {np.mean(a_vals):.4f}")
    print(f"Median:   {np.median(a_vals):.4f}")
    print(f"P10:      {np.percentile(a_vals, 10):.4f}")
    print(f"P25:      {np.percentile(a_vals, 25):.4f}")
    print(f"P75:      {np.percentile(a_vals, 75):.4f}")
    print(f"P90:      {np.percentile(a_vals, 90):.4f}")
    print(f"P99:      {np.percentile(a_vals, 99):.4f}")

    print("\nA_total < 0.35 count:")
    under_035 = [p for p in all_props if p["A_total"] < 0.35]
    print(f"  Count A_total < 0.35: {len(under_035)} / {len(all_props)} ({len(under_035)/len(all_props)*100:.2f}%)")

    print("\nPer-Image A_total Statistics:")
    for img_id in normal_images:
        img_a = [p["A_total"] for p in all_props if p["img"] == img_id]
        print(f"  {img_id:22s} (N={len(img_a):2d}): Min={np.min(img_a):.2f}, Median={np.median(img_a):.2f}, Mean={np.mean(img_a):.2f}, Max={np.max(img_a):.2f}, P90={np.percentile(img_a, 90):.2f}")

    print("\nPer-Zone / Tier A_total Statistics:")
    zones = set((p["zone"], p["tier_flag"]) for p in all_props)
    for z, tf in sorted(zones):
        z_a = [p["A_total"] for p in all_props if p["zone"] == z and p["tier_flag"] == tf]
        print(f"  Zone={z:10s} Tier={tf:15s} (N={len(z_a):2d}): Min={np.min(z_a):.2f}, Median={np.median(z_a):.2f}, Max={np.max(z_a):.2f}")

    # Save details to json
    save_props = [{k: v for k, v in p.items() if k not in ["cand_obj", "ret_m", "ref_m_w", "common_m", "ret_c", "ref_w"]} for p in all_props]
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\a_total_distribution_268.json", "w") as f:
        json.dump(save_props, f, indent=2)

if __name__ == "__main__":
    analyze_a_total_and_other()
