"""
Deep Investigation Script:
1. Crack vs Cobalt Blue Painted Artwork (Chromaticity, Optical Profiles, Reference Context)
2. Rim/Boundary Deficit Jitter on intact_02_B1_back (Geometric profiles, tooth jitter vs real chips)
READ-ONLY investigation. Zero modifications to pipeline code or thresholds.
"""

import sys, json, cv2, torch, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3

def investigate():
    p = ReferencePipelineV3()

    print("=" * 80)
    print("INVESTIGATION 1: CRACK VS PAINTED ARTWORK (CIE Lab CHROMATIC ANALYSIS)")
    print("=" * 80)

    # 1. Real Cracks optical profiles
    real_cracks = [
        ("B1_01_front_crack_00", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"),
        ("B1_02_back_crack_00", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_02_back_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt"),
        ("B5_01_front_crack_00", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B5_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B5_01_front_profile.pt"),
        ("B10_01_front_crack_00", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt")
    ]

    print("\n--- Real Ground Truth Cracks ---")
    for name, img_p, prof_p in real_cracks:
        rep = p.inspect_return(img_p, prof_p)
        cand = rep["confirmed_defects"][0] if rep["confirmed_defects"] else rep["needs_human_review_items"][0]
        bx, by, bw, bh = cand["bbox_canvas"]
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        ret_lab = cv2.cvtColor(norm_res[0], cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_lab = ret_lab[by:by+bh, bx:bx+bw]
        
        # Pixels with deep depression (core crack)
        prof = p.load_profile(prof_p)
        ref_w, _, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
        ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
        dep = np.maximum(0.0, ref_lab[by:by+bh, bx:bx+bw, 0] - roi_lab[:, :, 0])
        core_mask = (dep >= 25.0)

        if np.sum(core_mask) > 0:
            core_L = float(np.mean(roi_lab[core_mask, 0]))
            core_a = float(np.mean(roi_lab[core_mask, 1]))
            core_b = float(np.mean(roi_lab[core_mask, 2]))
            chroma = float(np.mean(np.sqrt(roi_lab[core_mask, 1]**2 + roi_lab[core_mask, 2]**2)))
        else:
            core_L, core_a, core_b, chroma = 0.0, 0.0, 0.0, 0.0

        print(f"[{name:22s}] Core L={core_L:.1f}, a*={core_a:.1f}, b*={core_b:.1f}, Chroma={chroma:.1f} (Neutral gray/black)")

    # 2. Artwork False Positives
    print("\n--- Artwork False Positive Candidates on Normal Vases ---")
    artwork_cands = [
        ("intact_01_B1_front", "PROP_7878", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"),
        ("intact_01_B1_front", "PROP_5342", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt")
    ]

    for img_id, cid, img_p, prof_p in artwork_cands:
        rep = p.inspect_return(img_p, prof_p)
        cand = next((c for c in rep["confirmed_defects"] + rep["needs_human_review_items"] if c["candidate_id"] == cid), None)
        if not cand:
            continue
        bx, by, bw, bh = cand["bbox_canvas"]
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        ret_lab = cv2.cvtColor(norm_res[0], cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_lab = ret_lab[by:by+bh, bx:bx+bw]

        prof = p.load_profile(prof_p)
        ref_w, _, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
        ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
        dep = np.maximum(0.0, ref_lab[by:by+bh, bx:bx+bw, 0] - roi_lab[:, :, 0])
        core_mask = (dep >= 25.0)

        # Sobel ref
        ref_gray = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
        sob_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 1, ksize=3)
        roi_sob_ref = np.abs(sob_ref[by:by+bh, bx:bx+bw])

        if np.sum(core_mask) > 0:
            core_L = float(np.mean(roi_lab[core_mask, 0]))
            core_a = float(np.mean(roi_lab[core_mask, 1]))
            core_b = float(np.mean(roi_lab[core_mask, 2]))
            chroma = float(np.mean(np.sqrt(roi_lab[core_mask, 1]**2 + roi_lab[core_mask, 2]**2)))
            max_sob = float(np.max(roi_sob_ref))
        else:
            core_L, core_a, core_b, chroma, max_sob = 0.0, 0.0, 0.0, 0.0, 0.0

        print(f"[{img_id} / {cid:9s}] Core L={core_L:.1f}, a*={core_a:.1f}, b*={core_b:.1f}, Chroma={chroma:.1f}, MaxSobelRef={max_sob:.1f} (Cobalt blue pigment)")

    # -------------------------------------------------------------
    # INVESTIGATION 2: RIM / BOUNDARY DEFICIT JITTER ON intact_02_B1_back
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("INVESTIGATION 2: RIM/BOUNDARY JITTER ON intact_02_B1_back (34 FPs)")
    print("=" * 80)

    rep_b1_02 = p.inspect_return(
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt"
    )

    conf_b1_02 = rep_b1_02["confirmed_defects"]
    print(f"Total confirmed on intact_02_B1_back: {len(conf_b1_02)}")

    # Check categories and locations
    cat_counts = {}
    y_ranges = {"rim_y_le_125": 0, "body_125_850": 0, "base_ge_850": 0}
    area_vals = []
    deficits = []

    for c in conf_b1_02:
        cat = c["assigned_category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        bx, by, bw, bh = c["bbox_canvas"]
        area_vals.append(bw * bh)
        deficits.append(c["expert_evidence"]["CHIP"]["evidence"].get("signed_inward_deficit_px", 0.0))
        if by <= 125:
            y_ranges["rim_y_le_125"] += 1
        elif by >= 850:
            y_ranges["base_ge_850"] += 1
        else:
            y_ranges["body_125_850"] += 1

    print("Categories:", cat_counts)
    print("Zone breakdown:", y_ranges)
    print(f"Area (px): Mean={np.mean(area_vals):.1f}, Median={np.median(area_vals):.1f}, Min={min(area_vals)}, Max={max(area_vals)}")
    print(f"Deficits (px): Mean={np.mean(deficits):.1f}, Median={np.median(deficits):.1f}, Min={min(deficits)}, Max={max(deficits)}")

    # Sample top 3 candidates on intact_02_B1_back
    print("\nTop 3 Sample Candidates on intact_02_B1_back:")
    for c in conf_b1_02[:3]:
        print(f" - {c['candidate_id']}: BBox={c['bbox_canvas']}, Area={c['bbox_canvas'][2]*c['bbox_canvas'][3]}px, Cat={c['assigned_category']}, Score={c['confidence_score']:.4f}")
        print(f"   Evidence: {c['expert_evidence']['CHIP']['evidence']}")

if __name__ == "__main__":
    investigate()
