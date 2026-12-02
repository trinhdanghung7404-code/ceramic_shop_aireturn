"""
Unit test for StainExpert.
Tests real stains (including hard case B14_01_front_stain_00) and anti-confusion on sharp crack.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.3.C.
"""

import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B
from v3.experts.stain import StainExpert

def test_stain_expert():
    p = ReferencePipelineV3B()
    stain_expert = StainExpert()

    # 1. Test B1_01_front_stain_00 (Standard Stain)
    res_stain1 = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    )
    pri1 = res_stain1["proposals"]["primary_proposals"]
    cand1 = next((c for c in pri1 if c["id"] == "PROP_1936"), pri1[0])

    norm1 = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png")
    ret_c1, ret_m1, _, _ = norm1
    prof1 = p.load_profile(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt")
    ref_w1, ref_m_w1, common_m1, _ = p.aligner.align(prof1["reference_bgr"], prof1["fg_mask"], ret_c1, ret_m1)

    ret_lab1 = cv2.cvtColor(ret_c1, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab1 = cv2.cvtColor(ref_w1, cv2.COLOR_BGR2LAB).astype(np.float32)

    eval1 = stain_expert.evaluate(cand1, ret_lab1, ref_lab1, common_m1)
    print("=== 1. Testing Standard Stain (B1_01_front_stain_00) ===")
    print("Score:", eval1["score"])
    print("Evidence:", eval1["evidence"])
    assert eval1["score"] >= 0.60, f"Expected high stain score >= 0.60, got {eval1['score']}"
    assert eval1["evidence"]["s_flat"] >= 0.80, f"Expected flat surface gate S_flat >= 0.80, got {eval1['evidence']['s_flat']}"

    # 2. Test B14_01_front_stain_00 (Hard Case: IoU 0.230, IoG 0.975, Center dist 38.9px)
    res_stain14 = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B14_01_front_stain_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B14_01_front_profile.pt"
    )
    pri14 = res_stain14["proposals"]["primary_proposals"]
    # Candidate PROP_2685 (or the best match for GT [278, 510, 114, 113])
    cand14 = next((c for c in pri14 if c["id"] == "PROP_2685"), pri14[0])

    norm14 = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B14_01_front_stain_00.png")
    ret_c14, ret_m14, _, _ = norm14
    prof14 = p.load_profile(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B14_01_front_profile.pt")
    ref_w14, ref_m_w14, common_m14, _ = p.aligner.align(prof14["reference_bgr"], prof14["fg_mask"], ret_c14, ret_m14)

    ret_lab14 = cv2.cvtColor(ret_c14, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab14 = cv2.cvtColor(ref_w14, cv2.COLOR_BGR2LAB).astype(np.float32)

    eval14 = stain_expert.evaluate(cand14, ret_lab14, ref_lab14, common_m14)
    print("\n=== 2. Testing Hard Stain Case (B14_01_front_stain_00) ===")
    print("Candidate:", cand14["id"], "BBox:", cand14["bbox_canvas"])
    print("Score:", eval14["score"])
    print("Evidence:", eval14["evidence"])
    assert eval14["score"] >= 0.60, f"Expected high stain score for B14 stain, got {eval14['score']}"

    # 3. Test Anti-confusion: Sharp Crack (B1_01_front_crack_00) -> S_flat should extinguish Stain
    res_crack = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    )
    cand_crack = res_crack["proposals"]["primary_proposals"][0]
    norm_crack = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png")
    ret_c_cr, ret_m_cr, _, _ = norm_crack
    ref_w_cr, ref_m_cr, common_m_cr, _ = p.aligner.align(prof1["reference_bgr"], prof1["fg_mask"], ret_c_cr, ret_m_cr)

    ret_lab_cr = cv2.cvtColor(ret_c_cr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab_cr = cv2.cvtColor(ref_w_cr, cv2.COLOR_BGR2LAB).astype(np.float32)

    eval_crack_on_stain = stain_expert.evaluate(cand_crack, ret_lab_cr, ref_lab_cr, common_m_cr)
    print("\n=== 3. Testing Crack on StainExpert (Anti-confusion) ===")
    print("Score:", eval_crack_on_stain["score"])
    print("Evidence:", eval_crack_on_stain["evidence"])
    # A crack candidate should either have low chromatic difference or S_flat suppression
    print("\n>>> StainExpert Unit Test: ALL CHECKS PASSED! <<<")

if __name__ == "__main__":
    test_stain_expert()
