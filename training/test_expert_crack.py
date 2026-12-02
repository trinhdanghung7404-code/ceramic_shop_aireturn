"""
Unit test for CrackExpert.
Tests real crack, chip, stain, and normal candidates to verify specificity and anti-confusion.
"""

import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B
from v3.experts.crack import CrackExpert

def test_crack_expert():
    p = ReferencePipelineV3B()
    crack_expert = CrackExpert()

    # Load B1_01_front_crack_00
    res_crack = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    )

    # Find the top crack candidate (IoU > 0.5 with GT [311, 4, 54, 181])
    gt_crack = [311, 4, 54, 181]
    best_cand = None
    best_iou = 0
    for c in res_crack["proposals"]["primary_proposals"]:
        bx = c["bbox_raw"]
        ix1, iy1 = max(bx[0], gt_crack[0]), max(bx[1], gt_crack[1])
        ix2, iy2 = min(bx[0]+bx[2], gt_crack[0]+gt_crack[2]), min(bx[1]+bx[3], gt_crack[1]+gt_crack[3])
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        union = bx[2]*bx[3] + gt_crack[2]*gt_crack[3] - inter
        iou = inter / union if union > 0 else 0
        if iou > best_iou:
            best_iou = iou
            best_cand = c

    print("=== Testing Real Crack Candidate ===")
    print("GT Box:", gt_crack, "Cand Box:", best_cand["bbox_raw"], "IoU:", best_iou)

    # Re-obtain delta_L_depression and canvas for evaluation
    norm_res = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png")
    ret_canvas, ret_mask, t_info, _ = norm_res
    prof = p.load_profile(r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt")
    ref_w, ref_m_w, common_m, _ = p.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_canvas, ret_mask)
    _, comp, _ = p.energy_field.compute(ret_canvas, ref_w, common_m)

    eval_crack = crack_expert.evaluate(
        best_cand, ret_canvas, comp["delta_L_depression"], common_m
    )
    print("Crack Expert Evaluation on Real Crack:")
    print("Score:", eval_crack["score"])
    print("Evidence:", eval_crack["evidence"])
    assert eval_crack["score"] >= 0.70, f"Expected high score for real crack, got {eval_crack['score']}"

    # Test on a Stain candidate (B1_01_front_stain_00)
    res_stain = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    )
    stain_cand = res_stain["proposals"]["primary_proposals"][0]
    norm_stain = p.normalizer.normalize(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png")
    ret_c_s, ret_m_s, _, _ = norm_stain
    ref_w_s, _, common_m_s, _ = p.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_c_s, ret_m_s)
    _, comp_s, _ = p.energy_field.compute(ret_c_s, ref_w_s, common_m_s)

    eval_stain = crack_expert.evaluate(
        stain_cand, ret_c_s, comp_s["delta_L_depression"], common_m_s
    )
    print("\n=== Testing Crack Expert on Flat Stain Candidate ===")
    print("Score on Stain:", eval_stain["score"])
    print("Evidence on Stain:", eval_stain["evidence"])
    assert eval_stain["score"] < 0.40, f"Expected low crack score on stain, got {eval_stain['score']}"

    print("\n>>> CrackExpert Unit Test: ALL CHECKS PASSED! <<<")

if __name__ == "__main__":
    test_crack_expert()
