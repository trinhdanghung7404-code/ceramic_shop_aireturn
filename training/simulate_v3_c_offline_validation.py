"""
Comprehensive Offline Simulation Script for Phase V3-C Formula & Evidence Validation.
READ-ONLY execution. Zero modifications to pipeline modules, thresholds, or profiles.
Simulates:
Part A: ChipExpert formula variants (scale 2.5, DeficitArea tau sweeps, boundary gating) on all 6 Chip GTs and 46 Normal FPs.
Part B: Crack groove statistics (max, P90, skeleton mean, skeleton median) and Reference Artwork Context (Sobel ratio, orientation alignment, spatial distance).
Part C: End-to-end impact matrix across 14 GTs and 5 Normal cases.
"""

import sys
import json
from pathlib import Path
import numpy as np
import cv2
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from v3 import ReferencePipelineV3
from v3.preprocess.normalizer import CanvasNormalizer
from v3.alignment.coarse_aligner import CoarseAffineAligner
from v3.proposal.proposer import MultiCueAnomalyProposer
from v3.fusion.consensus import EvidenceConsensusEngine

def platt_scale(raw_score, lambda_k=6.0, gamma_k=-3.0):
    val = lambda_k * raw_score + gamma_k
    return float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

def run_simulation():
    p = ReferencePipelineV3()
    engine = EvidenceConsensusEngine()

    print("=" * 90)
    print("PHASE V3-C OFFLINE SIMULATION: CHIP & CRACK FORMULA VALIDATION (READ-ONLY)")
    print("=" * 90)

    # -------------------------------------------------------------------------
    # PART A: CHIP FORMULA SIMULATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART A: CHIP FORMULA SIMULATION (6 CHIP GTs vs 46 NORMAL FPs)")
    print("=" * 80)

    # Load 46 normal FPs from audit JSON
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_109_false_positives_detailed.json", "r", encoding="utf-8") as f:
        audit_data = json.load(f)
    
    all_fp_records = audit_data["detailed_candidate_records"]
    # Only the 46 remaining CONFIRMED_DEFECT on intact_01 and intact_02
    target_46_fps = [
        c for c in all_fp_records 
        if c["image_id"] in ["intact_01_B1_front", "intact_02_B1_back"] and c["post_failsafe_status"] == "CONFIRMED_DEFECT"
    ]
    print(f"Total Normal FP candidates loaded for simulation: {len(target_46_fps)}")

    # 6 Chip GT cases
    chip_gt_configs = [
        ("B1_01_front_chip_00", "Rim", "BOUNDARY_CHIP", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_0019"),
        ("B1_03_left_chip_01", "Rim", "BOUNDARY_CHIP", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_03_left_chip_01.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_03_left_profile.pt", "PROP_0019"),
        ("B1_01_front_chip_01", "Body", "SURFACE_BODY_CHIP", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_01.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_2531"),
        ("B10_01_front_chip_00", "Body", "SURFACE_BODY_CHIP", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt", "PROP_0624"),
        ("B1_02_back_chip_01", "Base/Flank", "BOUNDARY_CHIP", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_02_back_chip_01.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt", "PROP_3376"),
        ("B10_01_front_chip_01", "Base", "BOUNDARY_CHIP", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_01.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt", "PROP_3460"),
    ]

    # Pre-extract actual DeficitArea and evidence for all 6 GTs and 46 FPs
    chip_dataset = []

    # Extract for 6 GTs
    for cid, zone, ctype, img_p, prof_p, target_cand in chip_gt_configs:
        rep = p.inspect_return(img_p, prof_p)
        all_c = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        cand = next((c for c in all_c if c["candidate_id"] == target_cand), all_c[0])
        
        # Calculate actual DeficitArea
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        ret_c, ret_m, _, _ = norm_res
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_c, ret_m)
        max_inw, def_area = p.base_pipeline.proposer.compute_signed_inward_deficit(cand["bbox_canvas"], ret_m, ref_m_w)
        
        chip_ev = cand["expert_evidence"]["CHIP"]["evidence"]
        chip_dataset.append({
            "is_gt": True,
            "id": cid,
            "zone": zone,
            "cand_id": cand["candidate_id"],
            "bbox_canvas": cand["bbox_canvas"],
            "candidate_type": chip_ev.get("candidate_type", ctype),
            "is_border_candidate": chip_ev.get("is_border_candidate", False),
            "inward_deficit_px": float(chip_ev.get("signed_inward_deficit_px", 0.0)),
            "deficit_area_px": float(def_area),
            "s_deficit_raw": float(chip_ev.get("s_deficit", 0.0)),
            "s_tangent": float(chip_ev.get("s_tangent", 0.0)),
            "s_rough": float(chip_ev.get("s_rough", 0.0)),
            "s_specular": float(chip_ev.get("s_specular", 0.0)),
            "raw_score_base": float(cand["expert_evidence"]["CHIP"]["score"]),
            "platt_score_base": float(cand["platt_scores"]["chip"]),
            "assigned_cat_base": cand["assigned_category"],
            "status_base": cand["status"]
        })

    # Extract for 46 FPs
    # Pre-cache normal pipelines
    normal_pipelines = {}
    for nc, prof_id in [("intact_01_B1_front", "B1_01_front"), ("intact_02_B1_back", "B1_02_back")]:
        img_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\intact_30_benchmark\\{nc}.png"
        prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"
        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        ret_c, ret_m, _, _ = norm_res
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_c, ret_m)
        rep = p.inspect_return(img_p, prof_p)
        normal_pipelines[nc] = {
            "ret_m": ret_m, "ref_m_w": ref_m_w, "rep": rep
        }

    for fp in target_46_fps:
        img_id = fp["image_id"]
        cid = fp["candidate_id"]
        ctx = normal_pipelines[img_id]
        all_c = ctx["rep"]["confirmed_defects"] + ctx["rep"]["needs_human_review_items"] + ctx["rep"]["normal_candidates"]
        cand = next((c for c in all_c if c["candidate_id"] == cid), None)
        if not cand:
            continue
        max_inw, def_area = p.base_pipeline.proposer.compute_signed_inward_deficit(cand["bbox_canvas"], ctx["ret_m"], ctx["ref_m_w"])
        chip_ev = cand["expert_evidence"]["CHIP"]["evidence"]
        chip_dataset.append({
            "is_gt": False,
            "id": f"{img_id}_{cid}",
            "zone": "Rim" if cand["bbox_canvas"][1] <= 125 else ("Base" if cand["bbox_canvas"][1] >= 850 else "Body"),
            "cand_id": cid,
            "bbox_canvas": cand["bbox_canvas"],
            "candidate_type": chip_ev.get("candidate_type", "BOUNDARY_CHIP"),
            "is_border_candidate": chip_ev.get("is_border_candidate", False),
            "inward_deficit_px": float(chip_ev.get("signed_inward_deficit_px", 0.0)),
            "deficit_area_px": float(def_area),
            "s_deficit_raw": float(chip_ev.get("s_deficit", 0.0)),
            "s_tangent": float(chip_ev.get("s_tangent", 0.0)),
            "s_rough": float(chip_ev.get("s_rough", 0.0)),
            "s_specular": float(chip_ev.get("s_specular", 0.0)),
            "raw_score_base": float(cand["expert_evidence"]["CHIP"]["score"]),
            "platt_score_base": float(cand["platt_scores"]["chip"]),
            "assigned_cat_base": cand["assigned_category"],
            "status_base": cand["status"]
        })

    # Define formula simulation functions
    def sim_chip_score(item, scale=1.0, tau_area=None, gate_boundary_by_deficit=False):
        inward_px = item["inward_deficit_px"]
        def_area = item["deficit_area_px"]
        is_border = item["is_border_candidate"]
        
        # 1. Deficit score with chosen sigmoid scale
        val = (inward_px - 3.0) / scale
        s_def = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))
        
        # 2. DeficitArea modulation
        if tau_area is not None:
            area_factor = float(min(1.0, def_area / float(tau_area)))
            s_def = s_def * area_factor

        s_tan = item["s_tangent"]
        s_rough = item["s_rough"]
        s_spec = item["s_specular"]

        if is_border:
            if gate_boundary_by_deficit:
                # Boundary chip MUST have physical material deficit!
                # If s_def is near zero, tangent and rough are purely edge tooth artifacts
                raw = 0.40 * s_def + 0.30 * (s_tan * s_def) + 0.15 * (s_rough * s_def) + 0.15 * s_spec
            else:
                raw = 0.40 * s_def + 0.30 * s_tan + 0.15 * s_rough + 0.15 * s_spec
        else:
            # Surface body chip
            raw = (0.15 / 0.30) * s_rough + (0.15 / 0.30) * s_spec

        raw = float(np.clip(raw, 0.0, 1.0))
        platt = platt_scale(raw)
        return round(raw, 4), round(platt, 4)

    # Simulate 5 Variants:
    # 1. Baseline: scale=1.0, tau_area=None
    # 2. Variant 1: scale=2.5, tau_area=None
    # 3. Variant 2: scale=1.0, tau_area=40.0
    # 4. Variant 3: scale=2.5, tau_area=40.0
    # 5. Variant 4: scale=2.5, tau_area=40.0, gate_boundary_by_deficit=True
    variants = [
        ("1. Baseline (scale=1.0)", 1.0, None, False),
        ("2. Scale 2.5 only", 2.5, None, False),
        ("3. DeficitArea tau=40 only", 1.0, 40.0, False),
        ("4. Combined Scale 2.5 + tau=40", 2.5, 40.0, False),
        ("5. Gated Boundary + Scale 2.5 + tau=40", 2.5, 40.0, True)
    ]

    print("\n--- RESULTS ON 6 CHIP GTs ---")
    for v_name, scale, tau_a, gate in variants:
        print(f"\n>>> {v_name} <<<")
        for item in [x for x in chip_dataset if x["is_gt"]]:
            raw, platt = sim_chip_score(item, scale, tau_a, gate)
            status = "CONFIRMED" if platt >= 0.50 else ("REVIEW" if platt >= 0.35 else "NORMAL")
            print(f"  [{item['id']:22s}] Area={item['deficit_area_px']:5.1f}px^2 | Def={item['inward_deficit_px']:4.1f}px | Type={item['candidate_type']:17s} -> Raw: {raw:.4f}, Platt: {platt:.4f} ({status})")

    print("\n--- RESULTS ON 46 NORMAL FPs (Summary & Selected Candidates) ---")
    for v_name, scale, tau_a, gate in variants:
        fps_confirmed = 0
        fps_review = 0
        fps_normal = 0
        prop_0002_score = None
        prop_0010_score = None
        for item in [x for x in chip_dataset if not x["is_gt"]]:
            raw, platt = sim_chip_score(item, scale, tau_a, gate)
            if item["cand_id"] == "PROP_0002" and "intact_02" in item["id"]:
                prop_0002_score = (raw, platt)
            if item["cand_id"] == "PROP_0010" and "intact_02" in item["id"]:
                prop_0010_score = (raw, platt)
            if platt >= 0.50:
                fps_confirmed += 1
            elif platt >= 0.35:
                fps_review += 1
            else:
                fps_normal += 1
        print(f"{v_name:40s} -> Confirmed: {fps_confirmed:2d} | Review: {fps_review:2d} | Normal: {fps_normal:2d} | PROP_0002 Platt: {prop_0002_score[1] if prop_0002_score else 'N/A'}")

    # DeficitArea threshold sweep on GT vs Normal FPs
    print("\n--- DEFICIT AREA TAU SWEEP (with scale 2.5) ---")
    for tau in [20.0, 30.0, 40.0, 50.0, 60.0]:
        gt_scores = [sim_chip_score(item, 2.5, tau, False)[1] for item in chip_dataset if item["is_gt"]]
        min_gt_score = min(gt_scores)
        fp_confirmed_count = sum(1 for item in chip_dataset if not item["is_gt"] and sim_chip_score(item, 2.5, tau, False)[1] >= 0.50)
        fp_gated_confirmed = sum(1 for item in chip_dataset if not item["is_gt"] and sim_chip_score(item, 2.5, tau, True)[1] >= 0.50)
        print(f"  tau_area = {tau:4.1f} px^2 -> Min Chip GT Platt: {min_gt_score:.4f} | FP Confirmed (ungated): {fp_confirmed_count:2d} | FP Confirmed (gated): {fp_gated_confirmed:2d}")

    # -------------------------------------------------------------------------
    # PART B: CRACK GROOVE STATISTICS & REFERENCE CONTEXT SIMULATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART B: CRACK GROOVE & ARTWORK CONTEXT SIMULATION")
    print("=" * 80)

    # Test cases: 4 Crack GTs + 2 Artwork FPs (PROP_7878, PROP_5342) + B5_01 (Crack cutting across boundary/artwork)
    crack_test_cases = [
        ("Real Crack B1_01", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_0004", True),
        ("Real Crack B1_02", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_02_back_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt", "PROP_1979", True),
        ("Real Crack B5_01", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B5_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B5_01_front_profile.pt", "PROP_4577", True),
        ("Real Crack B10_01", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_crack_00.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt", "PROP_0660", True),
        ("Artwork PROP_7878", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_7878", False),
        ("Artwork PROP_5342", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt", "PROP_5342", False)
    ]

    crack_stats_results = []

    for name, img_p, prof_p, cid, is_gt in crack_test_cases:
        rep = p.inspect_return(img_p, prof_p)
        all_c = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
        cand = next((c for c in all_c if c["candidate_id"] == cid), all_c[0])
        bx, by, bw, bh = cand["bbox_canvas"]

        norm_res = p.base_pipeline.normalizer.normalize(img_p)
        ret_c, ret_m, _, _ = norm_res
        prof = p.load_profile(prof_p)
        ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], ret_c, ret_m)

        ret_lab = cv2.cvtColor(ret_c, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)

        roi_ret_lab = ret_lab[by:by+bh, bx:bx+bw]
        roi_ref_lab = ref_lab[by:by+bh, bx:bx+bw]
        roi_cm = common_m[by:by+bh, bx:bx+bw]

        roi_dep = np.maximum(0.0, roi_ref_lab[:, :, 0] - roi_ret_lab[:, :, 0])
        roi_dep[roi_cm == 0] = 0.0

        # Zhang-Suen skeleton
        groove_bin = (roi_dep >= 25.0).astype(np.uint8) * 255
        if np.sum(groove_bin > 0) >= 3:
            skel = cv2.ximgproc.thinning(groove_bin, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        else:
            skel = np.zeros_like(groove_bin)

        skel_pts = np.where(skel > 0)
        has_skel = (len(skel_pts[0]) > 0)

        # 4 Depression metrics:
        # 1. max_dL_dep (ROI masked by common_mask)
        valid_dep_all = roi_dep[roi_cm > 0]
        max_dL_dep = float(np.max(valid_dep_all)) if len(valid_dep_all) > 0 else 0.0

        # 2. P90 of depression on candidate common mask
        p90_dL_dep = float(np.percentile(valid_dep_all, 90)) if len(valid_dep_all) > 0 else 0.0

        # 3. Mean on skeleton points
        mean_skel_dep = float(np.mean(roi_dep[skel_pts])) if has_skel else 0.0

        # 4. Median on skeleton points
        median_skel_dep = float(np.median(roi_dep[skel_pts])) if has_skel else 0.0

        # Reference vs Return Sobel & Alignment Analysis
        roi_ret_gray = cv2.cvtColor(ret_c[by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
        roi_ref_gray = cv2.cvtColor(ref_w[by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)

        ret_sx = cv2.Sobel(roi_ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        ret_sy = cv2.Sobel(roi_ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        ret_mag = np.sqrt(ret_sx**2 + ret_sy**2)
        ret_theta = np.arctan2(ret_sy, ret_sx)

        ref_sx = cv2.Sobel(roi_ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        ref_sy = cv2.Sobel(roi_ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        ref_mag = np.sqrt(ref_sx**2 + ref_sy**2)
        ref_theta = np.arctan2(ref_sy, ref_sx)

        # Gradient metrics along skeleton
        if has_skel:
            skel_ret_mag = float(np.mean(ret_mag[skel_pts]))
            skel_ref_mag = float(np.mean(ref_mag[skel_pts]))
            sobel_ratio = float(skel_ref_mag / (skel_ret_mag + 1e-6))
            # Orientation alignment along skeleton |cos(theta_ret - theta_ref)|
            cos_diff = np.abs(np.cos(ret_theta[skel_pts] - ref_theta[skel_pts]))
            mean_orientation_align = float(np.mean(cos_diff))
        else:
            skel_ret_mag = skel_ref_mag = sobel_ratio = mean_orientation_align = 0.0

        # Spatial correspondence: Distance from return skeleton to nearest reference strong edge (ref_mag >= 100)
        ref_edge_bin = (ref_mag >= 100.0).astype(np.uint8) * 255
        if np.any(ref_edge_bin > 0) and has_skel:
            dt_ref_edge = cv2.distanceTransform(255 - ref_edge_bin, cv2.DIST_L2, 3)
            min_dist_to_ref_edge = float(np.mean(dt_ref_edge[skel_pts]))
        else:
            min_dist_to_ref_edge = 999.0

        rec = {
            "name": name,
            "is_gt": is_gt,
            "cand_id": cid,
            "bbox": cand["bbox_canvas"],
            "skel_len": len(skel_pts[0]),
            "max_dL_dep": max_dL_dep,
            "p90_dL_dep": p90_dL_dep,
            "mean_skel_dep": mean_skel_dep,
            "median_skel_dep": median_skel_dep,
            "skel_ret_sobel": skel_ret_mag,
            "skel_ref_sobel": skel_ref_mag,
            "sobel_ratio_ref_ret": sobel_ratio,
            "orientation_align": mean_orientation_align,
            "dist_to_ref_edge_px": min_dist_to_ref_edge
        }
        crack_stats_results.append(rec)

        print(f"\n=== {name} ({cid}) | BBox: {cand['bbox_canvas']} | Skel Pts: {len(skel_pts[0])} ===")
        print(f"  Depression Metrics:")
        print(f"    - Current max_dL_dep:    {max_dL_dep:.1f} (Single extreme pixel)")
        print(f"    - P90 of ROI depression: {p90_dL_dep:.1f}")
        print(f"    - Mean on Skeleton:      {mean_skel_dep:.1f}")
        print(f"    - Median on Skeleton:    {median_skel_dep:.1f}")
        print(f"  Reference Context Metrics:")
        print(f"    - Return Sobel on Skel:  {skel_ret_mag:.1f}")
        print(f"    - Ref Sobel on Skel:     {skel_ref_mag:.1f}")
        print(f"    - Sobel Ratio (Ref/Ret): {sobel_ratio:.3f}")
        print(f"    - Orientation Align:     {mean_orientation_align:.3f} (1.0 = collinear)")
        print(f"    - Dist to Ref Edge:      {min_dist_to_ref_edge:.1f} px")

    # -------------------------------------------------------------------------
    # PART C: SYSTEM-WIDE COMPARISON MATRIX
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART C: SYSTEM-WIDE COMPARISON MATRIX")
    print("=" * 80)

    # Load 14 GTs
    with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json", "r", encoding="utf-8") as f:
        v3_b_sum = json.load(f)
    defect_cases = v3_b_sum["defect_cases"]

    normal_cases_list = [
        {"id": "intact_01_B1_front", "prof_id": "B1_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"},
        {"id": "intact_02_B1_back", "prof_id": "B1_02_back", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png"},
        {"id": "intact_05_B5_front", "prof_id": "B5_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png"},
        {"id": "intact_09_B14_front", "prof_id": "B14_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"},
        {"id": "intact_17_B22_front", "prof_id": "B22_01_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png"}
    ]

    configs = [
        ("Config 0: Baseline V3-C (Fail-Safe)", False, False),
        ("Config 1: Chip Refined (Scale 2.5 + tau=40 + Gated)", True, False),
        ("Config 2: Chip Refined + Crack Refined", True, True)
    ]

    def eval_pipeline_simulation(chip_refined=False, crack_refined=False):
        # 1. Defect Cases
        gt_detected = 0
        gt_types = {"crack": {"total": 4, "detected": 0}, "chip": {"total": 6, "detected": 0}, "stain": {"total": 4, "detected": 0}}
        gt_status_counts = {"CONFIRMED": 0, "REVIEW": 0, "NORMAL": 0}
        gt_degraded_cases = []

        for case in defect_cases:
            cid = case["id"]
            ctype = case["type"]
            gt_box = case["gt_bbox"]
            parts = cid.split("_")
            prof_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
            img_p = f"E:\\Ceramic_Defect_Benchmark\\D1_Standard\\{cid}.png"
            prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_id}_profile.pt"

            rep = p.inspect_return(img_p, prof_p)
            align_status = rep["alignment"]["status"]
            all_c = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]

            # Re-resolve with simulated expert modifications
            sim_flagged = []
            for cand in all_c:
                exp_res = cand["expert_evidence"].copy()

                # Simulate Chip refinement
                if chip_refined:
                    c_ev = exp_res["CHIP"]["evidence"]
                    inw = float(c_ev.get("signed_inward_deficit_px", 0.0))
                    # compute deficit area
                    norm_res = p.base_pipeline.normalizer.normalize(img_p)
                    prof = p.load_profile(prof_p)
                    ref_w, ref_m_w, _, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
                    _, d_area = p.base_pipeline.proposer.compute_signed_inward_deficit(cand["bbox_canvas"], norm_res[1], ref_m_w)
                    
                    val = (inw - 3.0) / 2.5
                    s_def = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0)))) * min(1.0, d_area / 40.0)
                    s_tan = c_ev.get("s_tangent", 0.0)
                    s_rough = c_ev.get("s_rough", 0.0)
                    s_spec = c_ev.get("s_specular", 0.0)
                    is_b = c_ev.get("is_border_candidate", False)
                    if is_b:
                        new_chip_raw = 0.40 * s_def + 0.30 * (s_tan * s_def) + 0.15 * (s_rough * s_def) + 0.15 * s_spec
                    else:
                        new_chip_raw = (0.15 / 0.30) * s_rough + (0.15 / 0.30) * s_spec
                    exp_res["CHIP"] = {"score": round(new_chip_raw, 4), "evidence": c_ev}

                # Simulate Crack refinement
                if crack_refined:
                    cr_ev = exp_res["CRACK"]["evidence"]
                    max_dep = cr_ev.get("max_dL_dep", 0.0)
                    # Modulate by reference context
                    norm_res = p.base_pipeline.normalizer.normalize(img_p)
                    prof = p.load_profile(prof_p)
                    ref_w, _, cm, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
                    bx, by, bw, bh = cand["bbox_canvas"]
                    ref_g = cv2.cvtColor(ref_w[by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
                    ret_g = cv2.cvtColor(norm_res[0][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
                    ref_sob = np.mean(np.abs(cv2.Sobel(ref_g, cv2.CV_32F, 1, 1)))
                    ret_sob = np.mean(np.abs(cv2.Sobel(ret_g, cv2.CV_32F, 1, 1)))
                    ratio = ref_sob / (ret_sob + 1e-6)
                    # If reference already has a strong edge (ratio > 0.8) and depression is moderate (< 100), apply kappa
                    kappa_art = 1.0
                    if ratio >= 0.80 and max_dep < 100.0:
                        kappa_art = max(0.0, 1.0 - (ratio - 0.80) / 0.40)
                    new_cr_raw = cr_ev.get("phi_depression", 0.0) * 0.35 + cr_ev.get("psi_groove", 0.0) * 0.25 * kappa_art + cr_ev.get("omega_skeleton", 0.0) * 0.25 * kappa_art + cr_ev.get("theta_coherence", 0.0) * 0.15 * kappa_art
                    exp_res["CRACK"] = {"score": round(new_cr_raw, 4), "evidence": cr_ev}

                dec = engine.fuse_and_resolve(cand, exp_res, alignment_status=align_status)
                if dec["status"] in ["CONFIRMED_DEFECT", "NEEDS_HUMAN_REVIEW"]:
                    sim_flagged.append(dec)

            # Check GT match
            best_cand = None
            best_iou = 0.0
            best_iog = 0.0
            for d in sim_flagged:
                # Calculate IoU with GT
                x1, y1, w1, h1 = gt_box
                x2, y2, w2, h2 = d["bbox_raw"]
                xa, ya = max(x1, x2), max(y1, y2)
                xb, yb = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
                inter = max(0, xb - xa) * max(0, yb - ya)
                u = w1 * h1 + w2 * h2 - inter
                iou = inter / u if u > 0 else 0.0
                iog = inter / (w1 * h1) if (w1 * h1) > 0 else 0.0
                if iou > best_iou or (iou == best_iou and iog > best_iog):
                    best_iou = iou
                    best_iog = iog
                    best_cand = d

            if best_cand and (best_iou >= 0.15 or best_iog >= 0.50):
                gt_detected += 1
                gt_types[ctype]["detected"] += 1
                if best_cand["status"] == "CONFIRMED_DEFECT":
                    gt_status_counts["CONFIRMED"] += 1
                else:
                    gt_status_counts["REVIEW"] += 1
            else:
                gt_status_counts["NORMAL"] += 1
                gt_degraded_cases.append(cid)

        # 2. Normal Cases Simulation
        fp_confirmed_total = 0
        fp_review_total = 0
        normal_pass_count = 0

        for nc in normal_cases_list:
            prof_p = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{nc['prof_id']}_profile.pt"
            rep_n = p.inspect_return(nc["path"], prof_p)
            align_status_n = rep_n["alignment"]["status"]
            all_cn = rep_n["confirmed_defects"] + rep_n["needs_human_review_items"] + rep_n["normal_candidates"]

            conf_in_img = 0
            rev_in_img = 0
            for cand in all_cn:
                exp_res = cand["expert_evidence"].copy()
                if chip_refined:
                    c_ev = exp_res["CHIP"]["evidence"]
                    inw = float(c_ev.get("signed_inward_deficit_px", 0.0))
                    norm_res = p.base_pipeline.normalizer.normalize(nc["path"])
                    prof = p.load_profile(prof_p)
                    ref_w, ref_m_w, _, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
                    _, d_area = p.base_pipeline.proposer.compute_signed_inward_deficit(cand["bbox_canvas"], norm_res[1], ref_m_w)
                    val = (inw - 3.0) / 2.5
                    s_def = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0)))) * min(1.0, d_area / 40.0)
                    s_tan = c_ev.get("s_tangent", 0.0)
                    s_rough = c_ev.get("s_rough", 0.0)
                    s_spec = c_ev.get("s_specular", 0.0)
                    is_b = c_ev.get("is_border_candidate", False)
                    if is_b:
                        new_chip_raw = 0.40 * s_def + 0.30 * (s_tan * s_def) + 0.15 * (s_rough * s_def) + 0.15 * s_spec
                    else:
                        new_chip_raw = (0.15 / 0.30) * s_rough + (0.15 / 0.30) * s_spec
                    exp_res["CHIP"] = {"score": round(new_chip_raw, 4), "evidence": c_ev}

                if crack_refined:
                    cr_ev = exp_res["CRACK"]["evidence"]
                    max_dep = cr_ev.get("max_dL_dep", 0.0)
                    norm_res = p.base_pipeline.normalizer.normalize(nc["path"])
                    prof = p.load_profile(prof_p)
                    ref_w, _, cm, _ = p.base_pipeline.aligner.align(prof["reference_bgr"], prof["fg_mask"], norm_res[0], norm_res[1])
                    bx, by, bw, bh = cand["bbox_canvas"]
                    ref_g = cv2.cvtColor(ref_w[by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
                    ret_g = cv2.cvtColor(norm_res[0][by:by+bh, bx:bx+bw], cv2.COLOR_BGR2GRAY)
                    ref_sob = np.mean(np.abs(cv2.Sobel(ref_g, cv2.CV_32F, 1, 1)))
                    ret_sob = np.mean(np.abs(cv2.Sobel(ret_g, cv2.CV_32F, 1, 1)))
                    ratio = ref_sob / (ret_sob + 1e-6)
                    kappa_art = 1.0
                    if ratio >= 0.80 and max_dep < 100.0:
                        kappa_art = max(0.0, 1.0 - (ratio - 0.80) / 0.40)
                    new_cr_raw = cr_ev.get("phi_depression", 0.0) * 0.35 + cr_ev.get("psi_groove", 0.0) * 0.25 * kappa_art + cr_ev.get("omega_skeleton", 0.0) * 0.25 * kappa_art + cr_ev.get("theta_coherence", 0.0) * 0.15 * kappa_art
                    exp_res["CRACK"] = {"score": round(new_cr_raw, 4), "evidence": cr_ev}

                dec = engine.fuse_and_resolve(cand, exp_res, alignment_status=align_status_n)
                if dec["status"] == "CONFIRMED_DEFECT":
                    conf_in_img += 1
                    fp_confirmed_total += 1
                elif dec["status"] == "NEEDS_HUMAN_REVIEW":
                    rev_in_img += 1
                    fp_review_total += 1

            if conf_in_img == 0 and rev_in_img == 0 and align_status_n == "ALIGNMENT_OPTIMAL":
                normal_pass_count += 1

        return {
            "gt_recall": f"{gt_detected}/14 ({gt_detected/14*100:.1f}%)",
            "gt_breakdown": f"Crack: {gt_types['crack']['detected']}/4 | Chip: {gt_types['chip']['detected']}/6 | Stain: {gt_types['stain']['detected']}/4",
            "gt_confirmed": gt_status_counts["CONFIRMED"],
            "gt_review": gt_status_counts["REVIEW"],
            "gt_degraded": gt_degraded_cases,
            "fp_confirmed": fp_confirmed_total,
            "fp_review": fp_review_total,
            "normal_pass": f"{normal_pass_count}/5"
        }

    for cname, ch_ref, cr_ref in configs:
        res = eval_pipeline_simulation(ch_ref, cr_ref)
        print(f"\n>>> {cname} <<<")
        print(f"  GT Recall:          {res['gt_recall']}")
        print(f"  GT Breakdown:       {res['gt_breakdown']}")
        print(f"  GT Confirmed/Review:{res['gt_confirmed']} Confirmed | {res['gt_review']} Review")
        print(f"  GT Degraded/Lost:   {res['gt_degraded'] if res['gt_degraded'] else 'None'}")
        print(f"  FP Confirmed:       {res['fp_confirmed']}")
        print(f"  FP Review:          {res['fp_review']}")
        print(f"  Normal PASS Count:  {res['normal_pass']}")

if __name__ == "__main__":
    run_simulation()
