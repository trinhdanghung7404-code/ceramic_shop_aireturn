import os
import sys
import cv2
import numpy as np
import json
import torch

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2, normalize_to_canvas_v2, canvas_bbox_to_raw

def extract_detailed_region_features(ret_bgr, ref_warped, roi_mask_canvas, bbox_canvas):
    """
    Computes fine-grained differential, colorimetric, and gradient distributions
    on any ROI on the 1024x1024 canvas.
    """
    x, y, w, h = bbox_canvas
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(1024, x + w), min(1024, y + h)

    if x2 <= x1 or y2 <= y1:
        return {}

    sub_mask = roi_mask_canvas[y1:y2, x1:x2]
    pts = sub_mask > 0
    if not np.any(pts):
        pts = np.ones((y2 - y1, x2 - x1), dtype=bool)

    # Color LAB
    ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)

    sub_ret_lab = ret_lab[y1:y2, x1:x2]
    sub_ref_lab = ref_lab[y1:y2, x1:x2]

    dL = sub_ret_lab[..., 0] - sub_ref_lab[..., 0]
    da = sub_ret_lab[..., 1] - sub_ref_lab[..., 1]
    db = sub_ret_lab[..., 2] - sub_ref_lab[..., 2]
    dE = np.sqrt(dL**2 + da**2 + db**2)

    # Gradients
    ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)

    sob_rx = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
    sob_ry = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
    sob_r = cv2.magnitude(sob_rx, sob_ry)[y1:y2, x1:x2]

    sob_refx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
    sob_refy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
    sob_ref = cv2.magnitude(sob_refx, sob_refy)[y1:y2, x1:x2]
    d_sobel = np.abs(sob_r - sob_ref)

    # Foreign purity (Red)
    ret_b = ret_bgr[y1:y2, x1:x2, 0].astype(np.float32)
    ret_g = ret_bgr[y1:y2, x1:x2, 1].astype(np.float32)
    ret_r = ret_bgr[y1:y2, x1:x2, 2].astype(np.float32)
    sum_rgb = ret_b + ret_g + ret_r + 1e-6
    red_pur = np.maximum(0.0, (ret_r - np.maximum(ret_g, ret_b)) / sum_rgb)

    # Masked values
    dE_vals = dE[pts]
    dL_vals = dL[pts]
    abs_dL_vals = np.abs(dL_vals)
    d_sobel_vals = d_sobel[pts]
    sob_ref_vals = sob_ref[pts]
    sob_r_vals = sob_r[pts]
    red_pur_vals = red_pur[pts]

    total_pixels = int(np.sum(pts))
    bbox_area = int((x2 - x1) * (y2 - y1))

    # Signal density & threshold exceedance ratios
    ratio_dE_ge_10 = float(np.mean(dE_vals >= 10.0)) if total_pixels > 0 else 0.0
    ratio_dE_ge_16 = float(np.mean(dE_vals >= 16.0)) if total_pixels > 0 else 0.0
    ratio_dE_ge_25 = float(np.mean(dE_vals >= 25.0)) if total_pixels > 0 else 0.0

    ratio_abs_dL_ge_12 = float(np.mean(abs_dL_vals >= 12.0)) if total_pixels > 0 else 0.0
    ratio_abs_dL_ge_20 = float(np.mean(abs_dL_vals >= 20.0)) if total_pixels > 0 else 0.0
    ratio_neg_dL_le_16 = float(np.mean(dL_vals <= -16.0)) if total_pixels > 0 else 0.0

    # Connected component analysis for spatial continuity
    active_mask = (dE >= 10.0) | (abs(dL) >= 12.0) | (d_sobel >= 180.0)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(active_mask.astype(np.uint8))
    largest_cc_area = int(np.max(stats[1:, cv2.CC_STAT_AREA])) if num_labels > 1 else 0
    cc_density = float(largest_cc_area / float(max(1, bbox_area)))

    return {
        "total_pixels": total_pixels,
        "bbox_area": bbox_area,
        "fill_ratio": round(total_pixels / float(max(1, bbox_area)), 3),
        # dE
        "dE_mean": round(float(np.mean(dE_vals)), 2) if total_pixels > 0 else 0.0,
        "dE_median": round(float(np.median(dE_vals)), 2) if total_pixels > 0 else 0.0,
        "dE_p90": round(float(np.percentile(dE_vals, 90)), 2) if total_pixels > 0 else 0.0,
        "dE_max": round(float(np.max(dE_vals)), 2) if total_pixels > 0 else 0.0,
        # dL
        "dL_mean": round(float(np.mean(dL_vals)), 2) if total_pixels > 0 else 0.0,
        "dL_min": round(float(np.min(dL_vals)), 2) if total_pixels > 0 else 0.0,
        "dL_p05": round(float(np.percentile(dL_vals, 5)), 2) if total_pixels > 0 else 0.0,
        "abs_dL_mean": round(float(np.mean(abs_dL_vals)), 2) if total_pixels > 0 else 0.0,
        # Threshold ratios
        "ratio_dE_ge_10": round(ratio_dE_ge_10, 3),
        "ratio_dE_ge_16": round(ratio_dE_ge_16, 3),
        "ratio_dE_ge_25": round(ratio_dE_ge_25, 3),
        "ratio_abs_dL_ge_12": round(ratio_abs_dL_ge_12, 3),
        "ratio_abs_dL_ge_20": round(ratio_abs_dL_ge_20, 3),
        "ratio_neg_dL_le_16": round(ratio_neg_dL_le_16, 3),
        # Gradient
        "d_sobel_mean": round(float(np.mean(d_sobel_vals)), 1) if total_pixels > 0 else 0.0,
        "d_sobel_max": round(float(np.max(d_sobel_vals)), 1) if total_pixels > 0 else 0.0,
        "sob_ref_mean": round(float(np.mean(sob_ref_vals)), 1) if total_pixels > 0 else 0.0,
        "sob_ref_max": round(float(np.max(sob_ref_vals)), 1) if total_pixels > 0 else 0.0,
        "sob_ret_max": round(float(np.max(sob_r_vals)), 1) if total_pixels > 0 else 0.0,
        # Red purity
        "red_purity_mean": round(float(np.mean(red_pur_vals)), 3) if total_pixels > 0 else 0.0,
        "red_purity_max": round(float(np.max(red_pur_vals)), 3) if total_pixels > 0 else 0.0,
        # Spatial continuity
        "largest_cc_area": largest_cc_area,
        "spatial_continuity_ratio": round(cc_density, 3)
    }

def analyze_all_distributions():
    print("=== TRÍCH XUẤT ĐẶC TRƯNG VI PHÂN: 59 FALSE POSITIVES VS 14 GROUND TRUTHS ===")
    pipe = ReferencePipelineV2()

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

    # Load 59 FP records from previous audit
    audit_fp_file = os.path.join(BASE_DIR, "data", "normal_fps_audit", "normal_fps_detailed_audit.json")
    with open(audit_fp_file, "r", encoding="utf-8") as f:
        fp_audit = json.load(f)

    # 1. Analyze 59 FPs
    fp_feature_records = []
    normal_case_profiles = {
        "intact_01_B1_front": "B1_01_front",
        "intact_02_B1_back": "B1_02_back",
        "intact_05_B5_front": "B5_01_front",
        "intact_09_B14_front": "B14_01_front"
    }
    normal_case_paths = {
        "intact_01_B1_front": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png",
        "intact_02_B1_back": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png",
        "intact_05_B5_front": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png",
        "intact_09_B14_front": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png"
    }

    # Cache preprocessed canvases
    canvases = {}
    for cid, img_p in normal_case_paths.items():
        prof_id = normal_case_profiles[cid]
        prof = pipe._load_profile(prof_id)
        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]
        ret_bgr, ret_fg, t_info = normalize_to_canvas_v2(img_p, target_size=1024)

        # SIFT align ref to ret
        sift = cv2.SIFT_create(nfeatures=2500)
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
        kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)
        M_align = None
        if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
            if len(matches) >= 8:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                if M is not None and inliers is not None and inliers.sum() >= 10:
                    M_align = M
        if M_align is None:
            M_align = np.array([[1.0, 0, 0], [0, 1.0, 0]], dtype=np.float32)

        ref_warped = cv2.warpAffine(ref_bgr, M_align, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        canvases[cid] = {"ret_bgr": ret_bgr, "ref_warped": ref_warped, "t_info": t_info}

    for r in fp_audit["records"]:
        cid = r["case_id"]
        c_data = canvases[cid]
        bbox_canv = r["bbox_canvas"]
        roi_mask = np.zeros((1024, 1024), dtype=np.uint8)
        x, y, w, h = bbox_canv
        roi_mask[y:y+h, x:x+w] = 255

        feats = extract_detailed_region_features(c_data["ret_bgr"], c_data["ref_warped"], roi_mask, bbox_canv)
        fp_feature_records.append({
            "id": f"{cid}_fp_{r['fp_index']}",
            "origin": "NORMAL_FP",
            "assigned_cat": r["category"],
            "bbox_raw": r["bbox_raw"],
            "features": feats
        })

    # 2. Analyze 14 Defective Ground Truths
    defective_cases = [
        # Crack (4)
        {"id": "B1_01_front_crack_00", "prof_id": "B1_01_front", "type": "crack"},
        {"id": "B1_02_back_crack_00", "prof_id": "B1_02_back", "type": "crack"},
        {"id": "B5_01_front_crack_00", "prof_id": "B5_01_front", "type": "crack"},
        {"id": "B10_01_front_crack_00", "prof_id": "B10_01_front", "type": "crack"},
        # Chip (6)
        {"id": "B1_01_front_chip_00", "prof_id": "B1_01_front", "type": "chip"},
        {"id": "B1_03_left_chip_01", "prof_id": "B1_03_left", "type": "chip"},
        {"id": "B1_01_front_chip_01", "prof_id": "B1_01_front", "type": "chip"},
        {"id": "B10_01_front_chip_00", "prof_id": "B10_01_front", "type": "chip"},
        {"id": "B1_02_back_chip_01", "prof_id": "B1_02_back", "type": "chip"},
        {"id": "B10_01_front_chip_01", "prof_id": "B10_01_front", "type": "chip"},
        # Stain (4)
        {"id": "B1_01_front_stain_00", "prof_id": "B1_01_front", "type": "stain"},
        {"id": "B5_01_front_stain_00", "prof_id": "B5_01_front", "type": "stain"},
        {"id": "B14_01_front_stain_00", "prof_id": "B14_01_front", "type": "stain"},
        {"id": "B10_01_front_stain_00", "prof_id": "B10_01_front", "type": "stain"},
    ]

    gt_feature_records = []

    for dcase in defective_cases:
        cid = dcase["id"]
        gt_type = dcase["type"]
        prof_id = dcase["prof_id"]
        gt_item = gt_map[cid]
        img_p = gt_item["image_path"]
        gx, gy, gw, gh = gt_item["bbox_xywh"]

        prof = pipe._load_profile(prof_id)
        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]
        ret_bgr, ret_fg, t_info = normalize_to_canvas_v2(img_p, target_size=1024)

        # Align
        sift = cv2.SIFT_create(nfeatures=2500)
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
        kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)
        M_align = None
        if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
            if len(matches) >= 8:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                if M is not None and inliers is not None and inliers.sum() >= 10:
                    M_align = M
        if M_align is None:
            M_align = np.array([[1.0, 0, 0], [0, 1.0, 0]], dtype=np.float32)

        ref_warped = cv2.warpAffine(ref_bgr, M_align, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

        # Map GT box from raw to canvas
        x_min, y_min, _, _ = t_info["crop_box"]
        scale = t_info["scale"]
        x_off, y_off = t_info["canvas_offset"]

        cx = int(round(x_off + (gx - x_min) * scale))
        cy = int(round(y_off + (gy - y_min) * scale))
        cw = int(round(gw * scale))
        ch = int(round(gh * scale))

        roi_mask = np.zeros((1024, 1024), dtype=np.uint8)
        cx1, cy1 = max(0, cx), max(0, cy)
        cx2, cy2 = min(1024, cx + cw), min(1024, cy + ch)
        roi_mask[cy1:cy2, cx1:cx2] = 255

        feats = extract_detailed_region_features(ret_bgr, ref_warped, roi_mask, [cx1, cy1, cx2 - cx1, cy2 - cy1])
        gt_feature_records.append({
            "id": cid,
            "origin": f"GT_{gt_type.upper()}",
            "category": gt_type,
            "bbox_raw": [gx, gy, gw, gh],
            "bbox_canvas": [cx1, cy1, cx2 - cx1, cy2 - cy1],
            "features": feats
        })

    # Save complete distribution analysis
    out_dist_json = os.path.join(BASE_DIR, "data", "features_distribution_fp_vs_gt.json")
    with open(out_dist_json, "w", encoding="utf-8") as f:
        json.dump({
            "total_fps": len(fp_feature_records),
            "total_gts": len(gt_feature_records),
            "fp_records": fp_feature_records,
            "gt_records": gt_feature_records
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Đã lưu phân bố đặc trưng của 59 FPs và 14 GTs vào: {out_dist_json}")

if __name__ == "__main__":
    analyze_all_distributions()
