import sys, os, json, cv2, numpy as np

sys.path.insert(0, r'C:\Users\Admin\Documents\Module4_AIReturn')
from v3 import ReferencePipelineV3

p = ReferencePipelineV3()

# Load 36 shifted candidates to get their IDs and images
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/shifted_candidates_analysis.json') as f:
    shifted_36 = json.load(f)

# Targets to audit:
# 1. PROP_2531 on B1_01_front_chip_01
# 2. PROP_0624 on B10_01_front_chip_00
# 3. 36 normal candidates
target_images = {
    "B1_01_front_chip_01": {
        "img_path": r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_01.png",
        "prof_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt",
        "cids": ["PROP_2531"],
        "is_gt": True
    },
    "B10_01_front_chip_00": {
        "img_path": r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_00.png",
        "prof_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt",
        "cids": ["PROP_0624"],
        "is_gt": True
    },
    "intact_01_B1_front": {
        "img_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png",
        "prof_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt",
        "cids": [c["cid"] for c in shifted_36 if c["img"] == "intact_01_B1_front"],
        "is_gt": False
    },
    "intact_02_B1_back": {
        "img_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png",
        "prof_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_02_back_profile.pt",
        "cids": [c["cid"] for c in shifted_36 if c["img"] == "intact_02_B1_back"],
        "is_gt": False
    },
    "intact_17_B22_front": {
        "img_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png",
        "prof_path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B22_01_front_profile.pt",
        "cids": [c["cid"] for c in shifted_36 if c["img"] == "intact_17_B22_front"],
        "is_gt": False
    }
}

print("Running pipeline on target images and extracting physical features...")
extracted_records = []

for img_key, info in target_images.items():
    print(f"\nProcessing {img_key} (looking for {len(info['cids'])} cids)...")
    rep = p.inspect_return(info["img_path"], info["prof_path"])
    all_cands = rep["confirmed_defects"] + rep["needs_human_review_items"] + rep["normal_candidates"]
    align_status = rep["alignment"]["status"]

    # Also compute exact warped Lab images for manual physical extraction
    prof = p.load_profile(info["prof_path"])
    norm_res = p.base_pipeline.normalizer.normalize(info["img_path"])
    norm_ret, norm_mask = norm_res[0], norm_res[1]
    ref_w, ref_m_w, common_m, _ = p.base_pipeline.aligner.align(
        prof["reference_bgr"], prof["fg_mask"], norm_ret, norm_mask
    )

    ret_lab = cv2.cvtColor(norm_ret, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_w, cv2.COLOR_BGR2LAB).astype(np.float32)
    dL_map = ref_lab[:, :, 0] - ret_lab[:, :, 0] # positive when ref is brighter than return (i.e. depression)
    dL_dep_map = np.maximum(0.0, dL_map)
    dE_map = np.sqrt(
        (ref_lab[:, :, 0] - ret_lab[:, :, 0])**2 +
        (ref_lab[:, :, 1] - ret_lab[:, :, 1])**2 +
        (ref_lab[:, :, 2] - ret_lab[:, :, 2])**2
    )

    cand_map = {c["candidate_id"]: c for c in all_cands}

    for cid in info["cids"]:
        if cid not in cand_map:
            print(f"  WARNING: {cid} not found in {img_key}!")
            continue
        c = cand_map[cid]
        bx, by, bw, bh = c["bbox_canvas"]
        roi_cm = common_m[by:by+bh, bx:bx+bw]
        valid_idx = np.where(roi_cm > 0)

        # Basic properties
        area_bbox = bw * bh
        area_mask = int(np.sum(roi_cm > 0)) if roi_cm.size > 0 else area_bbox
        aspect_ratio = float(max(bw, bh) / max(1, min(bw, bh)))

        # Physical photometric depression dL_dep
        roi_dL_dep = dL_dep_map[by:by+bh, bx:bx+bw].copy()
        roi_dL_dep[roi_cm == 0] = 0.0
        max_dL_dep = float(np.max(roi_dL_dep)) if len(valid_idx[0]) > 0 else 0.0
        mean_dL_dep = float(np.mean(roi_dL_dep[valid_idx])) if len(valid_idx[0]) > 0 else 0.0
        p95_dL_dep = float(np.percentile(roi_dL_dep[valid_idx], 95)) if len(valid_idx[0]) > 0 else 0.0

        # Full dE and local contrast
        roi_dE = dE_map[by:by+bh, bx:bx+bw].copy()
        roi_dE[roi_cm == 0] = 0.0
        max_dE = float(np.max(roi_dE)) if len(valid_idx[0]) > 0 else 0.0
        mean_dE = float(np.mean(roi_dE[valid_idx])) if len(valid_idx[0]) > 0 else 0.0

        roi_ret_L = ret_lab[by:by+bh, bx:bx+bw, 0]
        std_ret_L = float(np.std(roi_ret_L[valid_idx])) if len(valid_idx[0]) > 0 else 0.0

        # Expert evidence
        c_ev = c["expert_evidence"]["CHIP"]["evidence"]
        cr_ev = c["expert_evidence"]["CRACK"]["evidence"]
        s_rough = c_ev.get("s_rough", 0.0)
        s_specular = c_ev.get("s_specular", 0.0)
        is_border = c_ev.get("is_border_candidate", False)
        inward_def = c_ev.get("signed_inward_deficit_px", 0.0)
        min_depth = c_ev.get("min_depth_to_border_px", 0.0)

        # Crack expert's own max_dL_dep
        crack_max_dL = cr_ev.get("max_dL_dep", 0.0)

        # Morphology: circularity of binary proposal
        # Compute contour circularity
        mask_u8 = (roi_cm > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(cnts) > 0:
            main_cnt = max(cnts, key=cv2.contourArea)
            c_area = cv2.contourArea(main_cnt)
            c_peri = cv2.arcLength(main_cnt, True)
            circularity = float(4.0 * np.pi * c_area / (c_peri ** 2)) if c_peri > 0 else 0.0
        else:
            circularity = 0.0

        rec = {
            "image": img_key,
            "cid": cid,
            "is_gt": info["is_gt"],
            "align_status": align_status,
            "bbox": [bx, by, bw, bh],
            "area_bbox": area_bbox,
            "area_mask": area_mask,
            "aspect_ratio": round(aspect_ratio, 2),
            "circularity": round(circularity, 3),
            "is_border": is_border,
            "min_depth_to_border": round(min_depth, 1),
            "inward_deficit": inward_def,
            "s_rough": round(s_rough, 4),
            "s_specular": round(s_specular, 4),
            "max_dL_dep": round(max_dL_dep, 2),
            "crack_max_dL": round(crack_max_dL, 2),
            "mean_dL_dep": round(mean_dL_dep, 2),
            "p95_dL_dep": round(p95_dL_dep, 2),
            "max_dE": round(max_dE, 2),
            "mean_dE": round(mean_dE, 2),
            "std_ret_L": round(std_ret_L, 2),
            "A_total": round(float(c.get("A_total", 0.0)), 3)
        }
        extracted_records.append(rec)
        print(f"  Extracted {cid}: area={area_bbox}, max_dL={max_dL_dep}, mean_dL={mean_dL_dep}, max_dE={max_dE}, s_rough={s_rough}")

with open(r"C:/Users/Admin/Documents/Module4_AIReturn/eval_results/audit_38_surface_features.json", "w") as f:
    json.dump(extracted_records, f, indent=2)

print(f"\nSuccessfully extracted and saved {len(extracted_records)} records to audit_38_surface_features.json!")
