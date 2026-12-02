"""
CIE Lab and Optical Verification Audit: Real Cracks vs Painted Artwork False Positives.
READ-ONLY script.
Verifies OpenCV Lab conventions, a* and b* offsets, Chroma C* = sqrt((a-128)^2 + (b-128)^2),
sampling coordinates, ROI sizes, and reference vs return values.
"""

import sys, cv2, torch, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3

p = ReferencePipelineV3()

def analyze_sample(name, img_p, prof_p, target_cand_id=None):
    rep = p.inspect_return(img_p, prof_p)
    all_cands = rep['confirmed_defects'] + rep['needs_human_review_items'] + rep['normal_candidates']
    if target_cand_id:
        cand = next((c for c in all_cands if c['candidate_id'] == target_cand_id), None)
    else:
        cand = max(all_cands, key=lambda c: c['fused_scores']['crack'])
        
    bx, by, bw, bh = cand['bbox_canvas']
    norm_res = p.base_pipeline.normalizer.normalize(img_p)
    ret_c, ret_m, _, _ = norm_res
    prof = p.load_profile(prof_p)
    ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof['reference_bgr'], prof['fg_mask'], ret_c, ret_m)
    
    roi_ret_bgr = ret_c[by:by+bh, bx:bx+bw]
    roi_ref_bgr = ref_w[by:by+bh, bx:bx+bw]
    roi_cm = common_m[by:by+bh, bx:bx+bw]
    
    ret_lab = cv2.cvtColor(ret_c, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
    
    roi_ret_lab = ret_lab[by:by+bh, bx:bx+bw]
    roi_ref_lab = ref_lab[by:by+bh, bx:bx+bw]
    
    roi_dep = np.maximum(0.0, roi_ref_lab[:, :, 0] - roi_ret_lab[:, :, 0])
    roi_dep[roi_cm == 0] = 0.0
    
    core_mask = (roi_dep >= 25.0)
    if np.sum(core_mask) < 3:
        core_mask = (roi_dep >= np.percentile(roi_dep[roi_cm > 0], 80)) if np.any(roi_cm > 0) else roi_cm > 0

    # OpenCV uint8 Lab convention: a and b have +128 offset
    a_star = roi_ret_lab[:, :, 1] - 128.0
    b_star = roi_ret_lab[:, :, 2] - 128.0
    chroma_standard = np.sqrt(a_star**2 + b_star**2)
    
    ref_a_star = roi_ref_lab[:, :, 1] - 128.0
    ref_b_star = roi_ref_lab[:, :, 2] - 128.0
    ref_chroma_standard = np.sqrt(ref_a_star**2 + ref_b_star**2)
    
    ref_gray = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
    sob_x = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
    sob_y = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_sob_ref = np.sqrt(sob_x**2 + sob_y**2)[by:by+bh, bx:bx+bw]
    
    cid = cand['candidate_id']
    cat = cand['assigned_category']
    score_cr = cand['fused_scores']['crack']
    
    print(f"=== {name} | Cand: {cid} | BBox: {cand['bbox_canvas']} ===")
    print(f"  Pixels in Core: {np.sum(core_mask)} out of {bw*bh}")
    print(f"  Return BGR (Core Mean):    B={np.mean(roi_ret_bgr[core_mask, 0]):.1f}, G={np.mean(roi_ret_bgr[core_mask, 1]):.1f}, R={np.mean(roi_ret_bgr[core_mask, 2]):.1f}")
    print(f"  Reference BGR (Core Mean): B={np.mean(roi_ref_bgr[core_mask, 0]):.1f}, G={np.mean(roi_ref_bgr[core_mask, 1]):.1f}, R={np.mean(roi_ref_bgr[core_mask, 2]):.1f}")
    print(f"  Return L: {np.mean(roi_ret_lab[core_mask, 0]):.1f} | Ref L: {np.mean(roi_ref_lab[core_mask, 0]):.1f} | Delta L: {np.mean(roi_dep[core_mask]):.1f}")
    print(f"  Return a*: {np.mean(a_star[core_mask]):.2f} (offset 128 subtracted)")
    print(f"  Return b*: {np.mean(b_star[core_mask]):.2f} (offset 128 subtracted)")
    print(f"  Return Chroma: {np.mean(chroma_standard[core_mask]):.2f}")
    print(f"  Ref a*: {np.mean(ref_a_star[core_mask]):.2f} | Ref b*: {np.mean(ref_b_star[core_mask]):.2f} | Ref Chroma: {np.mean(ref_chroma_standard[core_mask]):.2f}")
    print(f"  Sobel Ref Max: {np.max(mag_sob_ref):.1f} | Sobel Ref Mean in Core: {np.mean(mag_sob_ref[core_mask]):.1f}")
    print(f"  Crack Score: {score_cr:.4f} | Final Category: {cat}\n")

if __name__ == "__main__":
    print("--- REAL CRACKS (GT) ---")
    analyze_sample("Real Crack B1_01", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt")
    analyze_sample("Real Crack B1_02", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_02_back_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt")
    analyze_sample("Real Crack B5_01", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B5_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B5_01_front_profile.pt")
    analyze_sample("Real Crack B10_01", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt")

    print("--- ARTWORK FALSE POSITIVES ---")
    analyze_sample("Artwork PROP_7878", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_7878")
    analyze_sample("Artwork PROP_5342", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_5342")
