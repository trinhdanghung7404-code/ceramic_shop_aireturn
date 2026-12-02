"""
Audit script for ChipExpert formula and evidence metrics.
READ-ONLY script.
Analyzes exact code implementation, weights, component scores, Platt scaling,
and compares Real Chip GTs against Normal FP candidates on Rim, Body Flank, and Base.
"""

import sys, cv2, torch, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3

p = ReferencePipelineV3()

def audit_chip_samples():
    print("=" * 80)
    print("CHIP EXPERT AUDIT: REAL CHIPS VS NORMAL FP CANDIDATES")
    print("=" * 80)

    # 1. Real Chips
    real_chips = [
        ("Real Chip B1_01 Rim", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_0019"),
        ("Real Chip B1_03 Rim", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_03_left_chip_01.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_03_left_profile.pt", "PROP_0019"),
        ("Real Chip B10_01 Base", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_01.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt", "PROP_3460")
    ]

    # 2. Normal FP candidates on intact_02_B1_back
    normal_fps = [
        ("Normal Rim FP PROP_0010", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt", "PROP_0010"),
        ("Normal Rim FP PROP_0002", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt", "PROP_0002"),
        ("Normal Flank FP PROP_0014", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt", "PROP_0014")
    ]

    all_cases = real_chips + normal_fps

    for label, img_p, prof_p, cid in all_cases:
        rep = p.inspect_return(img_p, prof_p)
        all_cands = rep['confirmed_defects'] + rep['needs_human_review_items'] + rep['normal_candidates']
        cand = next((c for c in all_cands if c['candidate_id'] == cid), None)
        if not cand:
            print(f"Could not find {cid} in {label}")
            continue

        chip_ev = cand['expert_evidence']['CHIP']
        ev_data = chip_ev['evidence']
        score_raw = chip_ev['score']
        score_fused = cand['fused_scores']['chip']
        score_platt = cand['platt_scores']['chip']

        bx, by, bw, bh = cand['bbox_canvas']
        area = bw * bh
        inward_def = ev_data.get('signed_inward_deficit_px', 0.0)
        s_def = ev_data.get('s_deficit', 0.0)
        s_tan = ev_data.get('s_tangent', 0.0)
        s_rough = ev_data.get('s_rough', 0.0)
        s_spec = ev_data.get('s_specular', 0.0)
        c_type = ev_data.get('candidate_type', '')
        min_depth = ev_data.get('min_depth_to_border_px', 0.0)

        # Re-calculate DeficitArea
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        ret_c, ret_m, _, _ = norm_res
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof['reference_bgr'], prof['fg_mask'], ret_c, ret_m)
        max_inw, def_area = p.base_pipeline.proposer.compute_signed_inward_deficit(cand['bbox_canvas'], ret_m, ref_m_w)

        print(f"\n=== {label} (Cand: {cid}) ===")
        print(f"  BBox: {cand['bbox_canvas']} | BBox Area: {area} px | Candidate Type: {c_type}")
        print(f"  Min Depth to Border: {min_depth} px")
        print(f"  Signed Inward Deficit (Max): {inward_def:.1f} px | DeficitArea: {def_area:.1f} px^2")
        print(f"  Component Scores:")
        print(f"    - s_deficit:  {s_def:.4f} (Weight nu1 = 0.40)")
        print(f"    - s_tangent:  {s_tan:.4f} (Weight nu2 = 0.30)")
        print(f"    - s_rough:    {s_rough:.4f} (Weight nu3 = 0.15)")
        print(f"    - s_specular: {s_spec:.4f} (Weight nu4 = 0.15)")
        print(f"  Combined Raw Score: {score_raw:.4f}")
        print(f"  Platt Scaled Score: {score_platt:.4f} | Fused Score: {score_fused:.4f}")
        print(f"  Assigned Cat: {cand['assigned_category']} ({cand['status']}) by {cand['rule_triggered']}")

if __name__ == "__main__":
    audit_chip_samples()
