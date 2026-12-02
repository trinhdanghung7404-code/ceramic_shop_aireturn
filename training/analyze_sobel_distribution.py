#!/usr/bin/env python3
"""
Step 4 - Phase 1: Sobel Distribution Analysis on 456 GT Defects & 30 Intact Benchmark Images
Independent of pipeline threshold gates.

Extracts:
1. For each of the 456 GT defects in ground_truth_defects.json:
   - max_sobel_gt, p95_sobel_gt, median_sobel_gt, mean_sobel_gt (both delta_sobel and raw mag_ret)
   - max_sobel_local_window (+10px margin)
   - SKU, view, defect_id, defect_class, bbox
2. For 30 intact benchmark images:
   - Sobel distribution on non-defect pixels (inside valid vase mask)
   - Segmented breakdown:
     a) Artwork zone pixels
     b) Specular glare / highlight pixels
     c) Plain ceramic glaze body
   - Pixel count exceeding thresholds: 300, 325, 350, 375, 400, 425, 450
3. Binning of GT defects in 300-450 blind zone (by 25-unit intervals)
4. Dedicated audit of Focal Defect 362 (B6 front crack) and Defect 242 (B20 front crack).
"""

import os
import sys
import json
import time
import cv2
import torch
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id
from core.preprocessor import clean_rembg_image

def compute_canvas_mapping(raw_shape, raw_bbox):
    """Computes exact canvas 1024x1024 mapping matching clean_rembg_image."""
    h_orig, w_orig = raw_shape[:2]
    target_size = 1024
    padding = 48
    scale = min((target_size - 2 * padding) / float(h_orig), (target_size - 2 * padding) / float(w_orig))
    nh, nw = int(h_orig * scale), int(w_orig * scale)
    y_off = (target_size - nh) // 2
    x_off = (target_size - nw) // 2
    
    rx, ry, rw, rh = raw_bbox
    mx = int(round(x_off + rx * scale))
    my = int(round(y_off + ry * scale))
    mw = int(round(rw * scale))
    mh = int(round(rh * scale))
    return [mx, my, mw, mh], scale, (x_off, y_off)

def main():
    print("=" * 80)
    print("=== BƯỚC 4 - GIAI ĐOẠN 1: ĐO ĐẠC PHÂN PHỐI SOBEL TRÊN 456 GT DEFECTS & 30 ẢNH BÌNH LÀNH ===")
    print("=" * 80)
    start_time = time.time()

    pipe = ReferencePipeline()
    gt_json_path = os.path.join(BASE_DIR, "training", "ground_truth_defects.json")
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_defects = json.load(f)
    print(f"[DATASET] Đã nạp {len(gt_defects)} khuyết tật Ground Truth từ ground_truth_defects.json.")

    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    intact_meta_path = os.path.join(intact_dir, "intact_30_metadata.json")
    with open(intact_meta_path, "r", encoding="utf-8") as f:
        intact_metadata = json.load(f)
    print(f"[DATASET] Đã nạp {len(intact_metadata)} ảnh bình lành đối chứng.")

    # Cache profiles to avoid reloading
    profiles_cache = {}
    def get_profile(sku, view):
        key = (sku, view)
        if key not in profiles_cache:
            prof_id = resolve_profile_id(sku, view, pipe.profiles_dir)
            p_path = os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt")
            if os.path.exists(p_path):
                profiles_cache[key] = torch.load(p_path, map_location="cpu", weights_only=False)
            else:
                profiles_cache[key] = None
        return profiles_cache[key]

    # --- PHẦN A: ĐO ĐẠC TRÊN 456 GT DEFECTS ---
    print("\n--- ĐANG ĐO ĐẠC PHÂN PHỐI SOBEL TRÊN 456 KHUYẾT TẬT THẬT ---")
    defect_sobel_records = []

    for idx, item in enumerate(gt_defects):
        did = item["defect_id"]
        sku = item["vase_id"]
        view_raw = item["view_name"]
        # Convert view name e.g. "01_front" -> "front"
        v = view_raw.replace("01_", "").replace("02_", "").replace("03_", "").replace("04_", "")
        cat = item["defect_type"].lower()
        raw_box = item["bbox_xywh"]
        img_p = item["synthetic_image_path"]

        if not os.path.exists(img_p):
            # Try fallback to data/focal_cases or test_cases
            base_name = os.path.basename(img_p)
            cand_p = os.path.join(BASE_DIR, "training", "synthetic_images", base_name)
            if os.path.exists(cand_p):
                img_p = cand_p

        if not os.path.exists(img_p):
            continue

        raw_img = cv2.imread(img_p)
        if raw_img is None:
            continue

        canvas_img = clean_rembg_image(img_p, target_size=1024)
        canvas_box, scale, _ = compute_canvas_mapping(raw_img.shape, raw_box)
        gx, gy, gw, gh = canvas_box
        gx = max(0, min(1023, gx))
        gy = max(0, min(1023, gy))
        gw = max(1, min(1024 - gx, gw))
        gh = max(1, min(1024 - gy, gh))

        # Sobel computation
        ret_gray = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY)
        gx_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_ret = cv2.magnitude(gx_ret, gy_ret)

        prof = get_profile(sku, v)
        if prof is not None and "reference_bgr" in prof:
            ref_bgr = prof["reference_bgr"]
            ref_fg = prof["fg_mask"]
            h_r, w_r = 1024, 1024

            # Fast alignment
            ret_fg = pipe.extract_vase_mask(canvas_img)
            sift = cv2.SIFT_create(nfeatures=1500)
            kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
            kp2, des2 = sift.detectAndCompute(ret_gray, None)
            M_rigid = None
            if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
                bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
                matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
                if len(matches) >= 8:
                    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                    if M is not None and inliers is not None and inliers.sum() >= 10:
                        M_rigid = M

            if M_rigid is not None:
                ref_warped = cv2.warpAffine(ref_bgr, M_rigid, (w_r, h_r), borderValue=(255, 255, 255))
            else:
                ref_warped = cv2.resize(ref_bgr, (w_r, h_r))

            ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
            gx_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
            gy_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
            mag_ref = cv2.magnitude(gx_ref, gy_ref)
            mag_ref_dil = cv2.dilate(mag_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            delta_sobel = np.maximum(0.0, mag_ret - mag_ref_dil)
        else:
            delta_sobel = mag_ret.copy()

        # ROI extractions
        roi_delta = delta_sobel[gy:gy+gh, gx:gx+gw]
        roi_raw_sob = mag_ret[gy:gy+gh, gx:gx+gw]

        # Local window (+10px)
        ly1, ly2 = max(0, gy - 10), min(1024, gy + gh + 10)
        lx1, lx2 = max(0, gx - 10), min(1024, gx + gw + 10)
        win_delta = delta_sobel[ly1:ly2, lx1:lx2]
        win_raw = mag_ret[ly1:ly2, lx1:lx2]

        record = {
            "defect_id": did,
            "sku": sku,
            "view": v,
            "defect_class": cat,
            "raw_bbox": raw_box,
            "canvas_bbox": [gx, gy, gw, gh],
            # Differential Sobel
            "delta_sobel_max": float(round(float(np.max(roi_delta)), 2)),
            "delta_sobel_p95": float(round(float(np.percentile(roi_delta, 95)), 2)),
            "delta_sobel_median": float(round(float(np.median(roi_delta)), 2)),
            "delta_sobel_mean": float(round(float(np.mean(roi_delta)), 2)),
            "delta_sobel_win_max": float(round(float(np.max(win_delta)), 2)),
            # Absolute Return Image Sobel
            "raw_sobel_max": float(round(float(np.max(roi_raw_sob)), 2)),
            "raw_sobel_p95": float(round(float(np.percentile(roi_raw_sob, 95)), 2)),
            "raw_sobel_median": float(round(float(np.median(roi_raw_sob)), 2)),
            "raw_sobel_mean": float(round(float(np.mean(roi_raw_sob)), 2)),
            "raw_sobel_win_max": float(round(float(np.max(win_raw)), 2)),
        }
        defect_sobel_records.append(record)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(gt_defects):
            print(f"  [{idx + 1}/{len(gt_defects)}] Đã xử lý {idx + 1} defects...")

    print(f"[HOÀN TẤT PHẦN A] Đã đo đạc thành công {len(defect_sobel_records)} defects.")

    # --- PHẦN B: ĐO ĐẠC TRÊN 30 ẢNH BÌNH LÀNH ---
    print("\n--- ĐANG ĐO ĐẠC PHÂN PHỐI SOBEL TRÊN 30 ẢNH BÌNH LÀNH ---")
    intact_sobel_records = []
    threshold_list = [300, 325, 350, 375, 400, 425, 450]

    for idx, item in enumerate(intact_metadata):
        fn = item["filename"]
        sku = item["sku"]
        v = item["view"]
        img_p = os.path.join(intact_dir, fn)
        if not os.path.exists(img_p):
            continue

        raw_img = cv2.imread(img_p)
        if raw_img is None:
            continue

        canvas_img = clean_rembg_image(img_p, target_size=1024)
        ret_gray = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY)
        gx_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_ret = cv2.magnitude(gx_ret, gy_ret)

        prof = get_profile(sku, v)
        if prof is not None and "reference_bgr" in prof:
            ref_bgr = prof["reference_bgr"]
            ref_fg = prof["fg_mask"]
            ref_edge_tol = prof.get("edge_tolerance_map")
            h_r, w_r = 1024, 1024

            ret_fg = pipe.extract_vase_mask(canvas_img)
            sift = cv2.SIFT_create(nfeatures=1500)
            kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
            kp2, des2 = sift.detectAndCompute(ret_gray, None)
            M_rigid = None
            if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
                bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
                matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
                if len(matches) >= 8:
                    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                    if M is not None and inliers is not None and inliers.sum() >= 10:
                        M_rigid = M

            if M_rigid is not None:
                ref_warped = cv2.warpAffine(ref_bgr, M_rigid, (w_r, h_r), borderValue=(255, 255, 255))
                ref_fg_warped = cv2.warpAffine(ref_fg, M_rigid, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
                ref_edge_warped = cv2.warpAffine(ref_edge_tol, M_rigid, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
            else:
                ref_warped = cv2.resize(ref_bgr, (w_r, h_r))
                ref_fg_warped = cv2.resize(ref_fg, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
                ref_edge_warped = np.zeros((h_r, w_r), dtype=np.uint8)

            common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
            valid_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0

            ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
            gx_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
            gy_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
            mag_ref = cv2.magnitude(gx_ref, gy_ref)
            mag_ref_dil = cv2.dilate(mag_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            delta_sobel = np.maximum(0.0, mag_ret - mag_ref_dil)

            # Artwork zone
            art_zone = cv2.dilate(ref_edge_warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
            # Specular glare mask (bright specular pixels)
            glare_zone = (canvas_img[..., 0] > 240) & (canvas_img[..., 1] > 240) & (canvas_img[..., 2] > 240) & valid_mask
            # Plain ceramic body
            plain_body = valid_mask & (~art_zone) & (~glare_zone)
        else:
            valid_mask = np.ones(canvas_img.shape[:2], dtype=bool)
            art_zone = np.zeros(canvas_img.shape[:2], dtype=bool)
            glare_zone = np.zeros(canvas_img.shape[:2], dtype=bool)
            plain_body = valid_mask
            delta_sobel = mag_ret.copy()

        # Distribution on all valid ceramic pixels
        vals_all = delta_sobel[valid_mask]
        vals_art = delta_sobel[valid_mask & art_zone]
        vals_glare = delta_sobel[glare_zone]
        vals_body = delta_sobel[plain_body]

        px_over = {f"over_{T}": int(np.count_nonzero(vals_all >= T)) for T in threshold_list}
        px_over_art = {f"art_over_{T}": int(np.count_nonzero(vals_art >= T)) if len(vals_art) > 0 else 0 for T in threshold_list}
        px_over_body = {f"body_over_{T}": int(np.count_nonzero(vals_body >= T)) if len(vals_body) > 0 else 0 for T in threshold_list}

        intact_record = {
            "filename": fn,
            "sku": sku,
            "view": v,
            "delta_sobel_max": float(round(float(np.max(vals_all)), 2)) if len(vals_all) > 0 else 0.0,
            "delta_sobel_p99": float(round(float(np.percentile(vals_all, 99)), 2)) if len(vals_all) > 0 else 0.0,
            "delta_sobel_p95": float(round(float(np.percentile(vals_all, 95)), 2)) if len(vals_all) > 0 else 0.0,
            "delta_sobel_median": float(round(float(np.median(vals_all)), 2)) if len(vals_all) > 0 else 0.0,
            "pixels_over_threshold": px_over,
            "artwork_pixels_over": px_over_art,
            "plain_body_pixels_over": px_over_body
        }
        intact_sobel_records.append(intact_record)

    print(f"[HOÀN TẤT PHẦN B] Đã đo đạc thành công {len(intact_sobel_records)} ảnh bình lành.")

    # --- PHẦN C: TỔNG HỢP PHÂN PHỐI & PHÂN TÍCH VÙNG MÙ 300-450 ---
    print("\n" + "=" * 80)
    print("=== TỔNG HỢP PHÂN PHỐI VÀ VÙNG MÙ SOBEL 300 - 450 ===")
    print("=" * 80)

    # 1. Phân nhóm khuyết tật theo khoảng 25 đơn vị
    bins = [
        ("< 300", lambda s: s < 300),
        ("[300, 325)", lambda s: 300 <= s < 325),
        ("[325, 350)", lambda s: 325 <= s < 350),
        ("[350, 375)", lambda s: 350 <= s < 375),
        ("[375, 400)", lambda s: 375 <= s < 400),
        ("[400, 425)", lambda s: 400 <= s < 425),
        ("[425, 450)", lambda s: 425 <= s < 450),
        (">= 450", lambda s: s >= 450)
    ]

    bin_counts_delta = {b[0]: {"total": 0, "crack": 0, "chip": 0, "stain": 0} for b in bins}
    bin_counts_raw = {b[0]: {"total": 0, "crack": 0, "chip": 0, "stain": 0} for b in bins}

    for r in defect_sobel_records:
        c = r["defect_class"]
        d_sob = r["delta_sobel_max"]
        r_sob = r["raw_sobel_max"]

        for b_name, b_fn in bins:
            if b_fn(d_sob):
                bin_counts_delta[b_name]["total"] += 1
                bin_counts_delta[b_name][c] += 1
            if b_fn(r_sob):
                bin_counts_raw[b_name]["total"] += 1
                bin_counts_raw[b_name][c] += 1

    print("\n--- BẢNG 1: PHÂN BỐ 456 KHUYẾT TẬT THEO CÁC KHOẢNG SOBEL (DIFFERENTIAL DELTA_SOBEL) ---")
    print(f"{'Dải Sobel':12s} | {'Tổng số':10s} | {'Crack':8s} | {'Chip':8s} | {'Stain':8s}")
    print("-" * 55)
    for b_name, _ in bins:
        cnt = bin_counts_delta[b_name]
        print(f"{b_name:12s} | {cnt['total']:10d} | {cnt['crack']:8d} | {cnt['chip']:8d} | {cnt['stain']:8d}")

    print("\n--- BẢNG 2: PHÂN BỐ 456 KHUYẾT TẬT THEO CÁC KHOẢNG SOBEL (RAW MAG_RET TRÊN RETURN IMAGE) ---")
    print(f"{'Dải Sobel':12s} | {'Tổng số':10s} | {'Crack':8s} | {'Chip':8s} | {'Stain':8s}")
    print("-" * 55)
    for b_name, _ in bins:
        cnt = bin_counts_raw[b_name]
        print(f"{b_name:12s} | {cnt['total']:10d} | {cnt['crack']:8d} | {cnt['chip']:8d} | {cnt['stain']:8d}")

    print("\n--- BẢNG 3: MỨC ĐỘ RÒ RỈ PIXEL TRÊN 30 ẢNH BÌNH LÀNH THEO NGƯỠNG SOBEL ---")
    print(f"{'Ngưỡng T':10s} | {'Tổng pixel vượt T':18s} | {'Pixel hoa văn':16s} | {'Pixel men lành':16s} | {'Ảnh có pixel vượt':20s}")
    print("-" * 85)
    for T in threshold_list:
        k_t = f"over_{T}"
        k_art = f"art_over_{T}"
        k_bdy = f"body_over_{T}"
        tot_px = sum(r["pixels_over_threshold"][k_t] for r in intact_sobel_records)
        art_px = sum(r["artwork_pixels_over"][k_art] for r in intact_sobel_records)
        bdy_px = sum(r["plain_body_pixels_over"][k_bdy] for r in intact_sobel_records)
        imgs_flagged = sum(1 for r in intact_sobel_records if r["pixels_over_threshold"][k_t] > 0)
        print(f"T >= {T:<5d} | {tot_px:18d} | {art_px:16d} | {bdy_px:16d} | {imgs_flagged:2d}/30 ({imgs_flagged/30*100:4.1f}%)")

    # 4. Focal Cases Audit
    focal_362 = [r for r in defect_sobel_records if r["defect_id"] == 362]
    focal_242 = [r for r in defect_sobel_records if r["defect_id"] == 242]

    print("\n--- KIỂM TRA ĐẶC TRƯNG 2 CA TRỌNG ĐIỂM ---")
    if focal_362:
        f = focal_362[0]
        print(f"Defect 362 (B6 Front Crack):")
        print(f"  Canvas BBox: {f['canvas_bbox']}")
        print(f"  Raw Sobel: max={f['raw_sobel_max']}, p95={f['raw_sobel_p95']}, median={f['raw_sobel_median']}")
        print(f"  Delta Sobel: max={f['delta_sobel_max']}, p95={f['delta_sobel_p95']}, median={f['delta_sobel_median']}, win_max={f['delta_sobel_win_max']}")
    if focal_242:
        f = focal_242[0]
        print(f"Defect 242 (B20 Front Crack):")
        print(f"  Canvas BBox: {f['canvas_bbox']}")
        print(f"  Raw Sobel: max={f['raw_sobel_max']}, p95={f['raw_sobel_p95']}, median={f['raw_sobel_median']}")
        print(f"  Delta Sobel: max={f['delta_sobel_max']}, p95={f['delta_sobel_p95']}, median={f['delta_sobel_median']}, win_max={f['delta_sobel_win_max']}")

    # Save to JSON
    out_json = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "sobel_distribution_analysis.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    summary_data = {
        "bins_delta_sobel": bin_counts_delta,
        "bins_raw_sobel": bin_counts_raw,
        "threshold_leakage_intact": {
            f"T_{T}": {
                "total_pixels": sum(r["pixels_over_threshold"][f"over_{T}"] for r in intact_sobel_records),
                "artwork_pixels": sum(r["artwork_pixels_over"][f"art_over_{T}"] for r in intact_sobel_records),
                "plain_body_pixels": sum(r["plain_body_pixels_over"][f"body_over_{T}"] for r in intact_sobel_records),
                "images_with_leakage": sum(1 for r in intact_sobel_records if r["pixels_over_threshold"][f"over_{T}"] > 0)
            } for T in threshold_list
        },
        "defect_records": defect_sobel_records,
        "intact_records": intact_sobel_records,
        "focal_cases": {
            "defect_362": focal_362[0] if focal_362 else None,
            "defect_242": focal_242[0] if focal_242 else None
        }
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Đã lưu kết quả phân phối Sobel vào: {out_json}")
    print(f"[TIME] Tổng thời gian thực nghiệm: {round(time.time() - start_time, 1)}s")

if __name__ == "__main__":
    main()
