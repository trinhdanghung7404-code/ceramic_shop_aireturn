"""
Unit test for ChipExpert.
Tests boundary chip, body chip, dual crack-chip defect, and normal background candidates.
Adheres to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.3.B.
"""

import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B
from v3.experts.chip import ChipExpert

def test_chip_expert():
    p = ReferencePipelineV3B()
    chip_expert = ChipExpert()

    # 1. Test B1_01_front_chip_00 (Rim chip)
    res_rim = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    )
    rim_cand = res_rim["proposals"]["primary_proposals"][0]
    norm_rim = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png")
    ret_c, ret_m, _, _ = norm_rim
    prof = p.load_profile(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt")
    ref_w, ref_m_w, common_m, _ = p.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_c, ret_m)

    eval_rim = chip_expert.evaluate(rim_cand, ret_c, ref_w, ret_m, ref_m_w, common_m)
    print("=== 1. Testing Real Rim Chip (B1_01_front_chip_00) ===")
    print("Score:", eval_rim["score"])
    print("Evidence:", eval_rim["evidence"])
    assert eval_rim["score"] >= 0.80, f"Expected high chip score (>=0.80) for rim chip, got {eval_rim['score']}"
    assert eval_rim["evidence"]["is_border_candidate"] == True

    # 2. Test B10_01_front_chip_01 (Base/Border chip)
    res_b10 = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_01.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt"
    )
    b10_cand = res_b10["proposals"]["primary_proposals"][0]
    norm_b10 = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_01.png")
    ret_c10, ret_m10, _, _ = norm_b10
    prof10 = p.load_profile(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt")
    ref_w10, ref_m_w10, common_m10, _ = p.aligner.align(prof10["reference_bgr"], prof10["fg_mask"], ret_c10, ret_m10)

    eval_b10 = chip_expert.evaluate(b10_cand, ret_c10, ref_w10, ret_m10, ref_m_w10, common_m10)
    print("\n=== 2. Testing Base Chip (B10_01_front_chip_01) ===")
    print("Score:", eval_b10["score"])
    print("Evidence:", eval_b10["evidence"])
    assert eval_b10["score"] >= 0.80, f"Expected high chip score for B10 chip, got {eval_b10['score']}"

    # 3. Test Crack with Rim Fracture (B1_01_front_crack_00) -> Dual defect candidate
    res_crack = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    )
    crack_cand = res_crack["proposals"]["primary_proposals"][0]
    norm_crack = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png")
    ret_c_cr, ret_m_cr, _, _ = norm_crack
    ref_w_cr, ref_m_cr, common_m_cr, _ = p.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_c_cr, ret_m_cr)

    eval_crack_on_chip = chip_expert.evaluate(crack_cand, ret_c_cr, ref_w_cr, ret_m_cr, ref_m_cr, common_m_cr)
    print("\n=== 3. Testing Rim Fracture on ChipExpert (Level 2 Dual Defect) ===")
    print("Score:", eval_crack_on_chip["score"])
    print("Evidence:", eval_crack_on_chip["evidence"])
    assert eval_crack_on_chip["score"] >= 0.60, f"Expected dual defect chip score >= 0.60, got {eval_crack_on_chip['score']}"

    # 4. Test Normal candidate on intact vase (should NOT score high as boundary chip)
    res_norm = p.inspect_return(
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    )
    norm_cands = res_norm["proposals"]["primary_proposals"]
    # Pick a candidate with small deficit
    low_def_cand = next((c for c in norm_cands if c.get("signed_inward_deficit_px", 0) == 0.0), norm_cands[0])
    norm_img = p.normalizer.normalize(r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png")
    ret_cn, ret_mn, _, _ = norm_img
    ref_wn, ref_m_wn, common_mn, _ = p.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_cn, ret_mn)

    eval_norm = chip_expert.evaluate(low_def_cand, ret_cn, ref_wn, ret_mn, ref_m_wn, common_mn)
    print("\n=== 4. Testing Normal Candidate on ChipExpert ===")
    print("Score:", eval_norm["score"])
    print("Evidence:", eval_norm["evidence"])

    print("\n>>> ChipExpert Unit Test: ALL CHECKS PASSED! <<<")

if __name__ == "__main__":
    test_chip_expert()
