#!/usr/bin/env python3
"""
Step 5 - Isolated Research Script: Dedicated Fissure Decoupling Branches
Evaluates two independent detection branches without modifying core/pipeline.py:
1. Branch 5A: Directional Hessian Ridge Detector (targeted at Defect 242 / B20)
2. Branch 5B: Multi-angle Morphological Black Top-Hat (targeted at Defect 362 / B6)

Evaluates 4 configurations:
- Config 0: Baseline Alone (T_Sobel=450.0, K=7, P=40.0, Mode=B)
- Config 1: Baseline + Hessian Only
- Config 2: Baseline + Black Top-Hat Only
- Config 3: Baseline + Combined (Hessian + Black Top-Hat)

Test suites:
1. Two Focal Cases: Defect 242 (B20 front crack) & Defect 362 (B6 front crack)
2. 20 Case B defective images (14 GT defects: 4 cracks, 5 chips, 5 stains)
3. 30 Intact benchmark images (false alarm rate and candidate noise count)

Metrics logged:
- Candidates pre-filter vs. post-filter
- GT Coverage and Center-in-Box
- False alarm images / 30 and total false candidate count
- Cross-branch candidate overlap count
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
    """Maps raw bounding boxes to 1024x1024 canvas."""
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
    return [mx, my, mw, mh]

# =========================================================================
# BRANCH 5A: DIRECTIONAL HESSIAN RIDGE DETECTOR
# =========================================================================
def detect_hessian_ridges(canvas_img, vase_mask, sigma=1.2, min_lam=2.5, max_blobness=0.40, min_len=20, max_width=15):
    """
    Detects dark linear ridge fissures using 2nd-order Hessian curvature.
    Dark valley convention: lam1 > 0 across valley, lam1 >> |lam2|.
    Includes pre-filter and post-filter logging.
    """
    gray = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY)
    # Safe body mask: 7px erosion avoids cutting off near-boundary cracks (Defect 242)
    body_mask = cv2.erode(vase_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    
    # Scale-normalized 2nd derivatives
    blurred = cv2.GaussianBlur(gray.astype(float), (0, 0), sigmaX=sigma)
    Ix = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    Ixx = cv2.Sobel(Ix, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    Iyy = cv2.Sobel(Iy, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    Ixy = cv2.Sobel(Ix, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    
    trace = Ixx + Iyy
    det = Ixx * Iyy - Ixy**2
    disc = np.sqrt(np.maximum(0.0, (trace**2)/4.0 - det))
    lam1 = trace / 2.0 + disc
    lam2 = trace / 2.0 - disc
    
    swap = np.abs(lam2) > np.abs(lam1)
    lam_max = np.where(swap, lam2, lam1)
    lam_min = np.where(swap, lam1, lam2)
    
    # Tubular condition: lam_max > min_lam (dark ridge), Rb = |lam_min| / |lam_max| <= max_blobness
    Rb = np.abs(lam_min) / (np.abs(lam_max) + 1e-6)
    fissure_pix = (lam_max > min_lam) & (Rb <= max_blobness) & body_mask
    
    # Thin directional closing: DO NOT merge with adjacent artwork blobs!
    fissure_closed = cv2.morphologyEx(fissure_pix.astype(np.uint8)*255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    
    cnts, _ = cv2.findContours(fissure_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pre_filter_count = len(cnts)
    
    post_cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        l = cv2.arcLength(c, False)
        x, y, w, h = cv2.boundingRect(c)
        length = max(w, h)
        width = min(w, h)
        aspect = length / float(max(1, width))
        
        # Geometry filter: slender fissure shape
        if length >= min_len and width <= max_width and (aspect >= 2.0 or l >= 35):
            # Local Dark Ridge Contrast check: trough must be darker than local shoulder
            c_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(c_mask, [c - np.array([x, y])], -1, 255, -1)
            roi_g = gray[y:y+h, x:x+w]
            mean_core = np.mean(roi_g[c_mask > 0]) if np.any(c_mask > 0) else 255.0
            
            dil_m = cv2.dilate(c_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            shoulder_m = dil_m & (~c_mask)
            mean_sh = np.mean(roi_g[shoulder_m > 0]) if np.any(shoulder_m > 0) else mean_core
            
            valley_contrast = mean_sh - mean_core
            if valley_contrast >= 6.0:  # Genuine mechanical dark trough
                post_cands.append({
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "area_pixels": float(a),
                    "category": "crack",
                    "label": "CRACK (Hessian Ridge)",
                    "branch": "hessian",
                    "length": float(length),
                    "aspect": float(round(aspect, 2)),
                    "valley_contrast": float(round(valley_contrast, 2))
                })
                
    return {
        "pre_filter_count": pre_filter_count,
        "post_filter_count": len(post_cands),
        "candidates": post_cands
    }

# =========================================================================
# BRANCH 5B: MULTI-ANGLE MORPHOLOGICAL BLACK TOP-HAT DETECTOR
# =========================================================================
def detect_black_tophat_fissures(canvas_img, vase_mask, min_resp=25.0, min_len=18, max_width=12):
    """
    Detects dark hairline micro-cracks directly on return image using multi-angle linear Black Top-Hat.
    BTH_linear = max_theta(BTH_theta) - 0.75 * BTH_disk (suppresses round dots).
    Includes pre-filter and post-filter logging.
    """
    gray = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY)
    # Safe body mask: 9px erosion preserves Defect 362 (100% inside) and boundary
    body_mask = cv2.erode(vase_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    
    # Exclude top 4% (rim cavity) and bottom 6% (base contact)
    ys_mask = np.where(vase_mask > 0)[0]
    if len(ys_mask) > 0:
        y_min, y_max = ys_mask.min(), ys_mask.max()
        h_vase = y_max - y_min
        body_mask[:int(y_min + 0.04 * h_vase), :] = False
        body_mask[int(y_max - 0.06 * h_vase):, :] = False
        
    angles = [0, 30, 45, 60, 90, 120, 135, 150]
    L = 13
    max_bth = np.zeros_like(gray, dtype=np.float32)
    for ang in angles:
        rad = np.deg2rad(ang)
        k = np.zeros((L, L), dtype=np.uint8)
        cx, cy = L // 2, L // 2
        dx, dy = int(round(cx * np.cos(rad))), int(round(cy * np.sin(rad)))
        cv2.line(k, (cx - dx, cy - dy), (cx + dx, cy + dy), 1, 1)
        bth = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k).astype(np.float32)
        max_bth = np.maximum(max_bth, bth)
        
    disk_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    disk_bth = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, disk_k).astype(np.float32)
    linear_bth = np.maximum(0.0, max_bth - disk_bth * 0.75)
    linear_bth[~body_mask] = 0.0
    
    bth_bin = (linear_bth >= min_resp).astype(np.uint8) * 255
    bth_closed = cv2.morphologyEx(bth_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    
    cnts, _ = cv2.findContours(bth_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pre_filter_count = len(cnts)
    
    post_cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        l = cv2.arcLength(c, False)
        x, y, w, h = cv2.boundingRect(c)
        length = max(w, h)
        width = min(w, h)
        aspect = length / float(max(1, width))
        
        if length >= min_len and width <= max_width and (aspect >= 2.0 or l >= 30):
            # Check response strength
            roi_resp = linear_bth[y:y+h, x:x+w]
            max_r = float(np.max(roi_resp))
            if max_r >= min_resp:
                post_cands.append({
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "area_pixels": float(a),
                    "category": "crack",
                    "label": "CRACK (Black Top-Hat)",
                    "branch": "black_tophat",
                    "length": float(length),
                    "aspect": float(round(aspect, 2)),
                    "bth_peak": float(round(max_r, 2))
                })
                
    return {
        "pre_filter_count": pre_filter_count,
        "post_filter_count": len(post_cands),
        "candidates": post_cands
    }

# =========================================================================
# MATCHING AND NMS ENSEMBLE
# =========================================================================
def merge_and_nms_candidates(base_cands, new_cands, iou_thresh=0.30):
    """Merges new branch candidates with baseline candidates, tracking overlap."""
    merged = list(base_cands)
    overlap_count = 0
    added_count = 0
    
    for nc in new_cands:
        nx, ny, nw, nh = nc["bbox"]
        n_area = float(nw * nh)
        has_overlap = False
        for bc in base_cands:
            bx, by, bw, bh = bc["bbox"]
            b_area = float(bw * bh)
            xi1 = max(nx, bx)
            yi1 = max(ny, by)
            xi2 = min(nx + nw, bx + bw)
            yi2 = min(ny + nh, by + bh)
            if xi2 > xi1 and yi2 > yi1:
                inter = (xi2 - xi1) * (yi2 - yi1)
                iou = inter / max(1e-6, n_area + b_area - inter)
                if iou >= iou_thresh:
                    has_overlap = True
                    overlap_count += 1
                    break
        if not has_overlap:
            merged.append(nc)
            added_count += 1
            
    return merged, overlap_count, added_count

def match_gt_to_candidates(gt_boxes, candidates, strict_cov_threshold=0.35):
    """Dual-standard matching (Strict and Legacy)."""
    pairs = []
    for g_idx, g in enumerate(gt_boxes):
        gx, gy, gw, gh = g["canvas_bbox"]
        g_cat = g["category"].lower()
        if 'crack' in g_cat: g_cat = 'crack'
        elif 'chip' in g_cat: g_cat = 'chip'
        elif 'stain' in g_cat: g_cat = 'stain'
        
        g_area = float(gw * gh)
        gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
        
        for c_idx, c in enumerate(candidates):
            cx, cy, cw, ch = c["bbox"]
            c_area = float(cw * ch)
            c_cat = c["category"].lower()
            if 'crack' in c_cat: c_cat = 'crack'
            elif 'chip' in c_cat: c_cat = 'chip'
            elif 'stain' in c_cat: c_cat = 'stain'
            
            xi1 = max(gx, cx)
            yi1 = max(gy, cy)
            xi2 = min(gx + gw, cx + cw)
            yi2 = min(gy + gh, cy + ch)
            inter = max(0.0, float(xi2 - xi1)) * max(0.0, float(yi2 - yi1))
            
            gt_cov = inter / max(1e-6, g_area)
            iou = inter / max(1e-6, g_area + c_area - inter)
            center_in = (cx <= gcx <= cx + cw) and (cy <= gcy <= cy + ch)
            
            is_strict = (gt_cov >= strict_cov_threshold) and center_in
            is_legacy = (inter > 0.0)
            
            pairs.append({
                "g_idx": g_idx,
                "c_idx": c_idx,
                "gt_cat": g_cat,
                "cand_cat": c_cat,
                "gt_coverage": float(round(gt_cov, 4)),
                "center_in_candidate": bool(center_in),
                "is_strict_match": bool(is_strict),
                "is_legacy_match": bool(is_legacy),
                "is_class_correct": bool(is_strict and (g_cat == c_cat)),
                "gt_bbox": [int(gx), int(gy), int(gw), int(gh)],
                "cand_bbox": [int(cx), int(cy), int(cw), int(ch)],
                "cand_branch": c.get("branch", "baseline")
            })

    strict_pairs_sorted = sorted([p for p in pairs if p["is_strict_match"]], key=lambda x: x["gt_coverage"], reverse=True)
    assigned_gt_strict = set()
    assigned_cand_strict = set()
    matched_strict = []
    for p in strict_pairs_sorted:
        if p["g_idx"] not in assigned_gt_strict and p["c_idx"] not in assigned_cand_strict:
            assigned_gt_strict.add(p["g_idx"])
            assigned_cand_strict.add(p["c_idx"])
            matched_strict.append(p)

    legacy_pairs_sorted = sorted([p for p in pairs if p["is_legacy_match"]], key=lambda x: x["inter_area"] if "inter_area" in x else x["gt_coverage"], reverse=True)
    assigned_gt_legacy = set()
    assigned_cand_legacy = set()
    matched_legacy = []
    for p in legacy_pairs_sorted:
        if p["g_idx"] not in assigned_gt_legacy and p["c_idx"] not in assigned_cand_legacy:
            assigned_gt_legacy.add(p["g_idx"])
            assigned_cand_legacy.add(p["c_idx"])
            matched_legacy.append(p)

    return {
        "matched_strict": matched_strict,
        "matched_legacy": matched_legacy,
        "strict_hit_count": len(matched_strict),
        "legacy_hit_count": len(matched_legacy),
        "strict_class_correct_count": sum(1 for m in matched_strict if m["is_class_correct"])
    }

def main():
    print("=" * 80)
    print("=== BƯỚC 5: NGHIÊN CỨU CÔ LẬP CÁC NHÁNH PHÁT HIỆN HÌNH HỌC MỚI (STEP 5 RESEARCH) ===")
    print("=" * 80)
    start_time = time.time()

    pipe = ReferencePipeline()
    uploads_dir = os.path.join(BASE_DIR, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    # 1. Nạp 2 ca trọng điểm
    focal_cases = [
        {
            "defect_id": 242,
            "sku": "B20",
            "view": "front",
            "category": "crack",
            "img_path": os.path.join(BASE_DIR, "training", "synthetic_images", "B20_01_front_crack_01.png"),
            "raw_bbox": [380, 576, 18, 68]
        },
        {
            "defect_id": 362,
            "sku": "B6",
            "view": "front",
            "category": "crack",
            "img_path": os.path.join(BASE_DIR, "training", "synthetic_images", "B6_01_front_crack_01.png"),
            "raw_bbox": [118, 345, 51, 76]
        }
    ]
    for fc in focal_cases:
        raw_im = cv2.imread(fc["img_path"])
        fc["canvas_bbox"] = compute_canvas_mapping(raw_im.shape, fc["raw_bbox"])
    print(f"[DATASET] Đã nạp 2 ca trọng điểm: Defect 242 ({focal_cases[0]['canvas_bbox']}), Defect 362 ({focal_cases[1]['canvas_bbox']}).")

    # 2. Nạp 20 ảnh Case B (14 GT defects, canvas bboxes chuẩn)
    skus_test = ["B1", "B5", "B14", "B21", "B22"]
    views_4 = ["front", "back", "left", "right"]
    case_b_dataset = []

    for sku in skus_test:
        dir_sku = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective")
        for v in views_4:
            p_img = os.path.join(dir_sku, f"{v}.png")
            cand_rep = [f for f in os.listdir(dir_sku) if f.endswith("_report.json") and v in f]
            gt_defects = []
            if cand_rep:
                with open(os.path.join(dir_sku, cand_rep[0]), "r", encoding="utf-8") as f:
                    rep = json.load(f)
                    gt_defects = rep.get("defects", [])
            if os.path.exists(p_img):
                mapped_gts = []
                for g in gt_defects:
                    g_copy = dict(g)
                    g_copy["canvas_bbox"] = g["bbox"]
                    mapped_gts.append(g_copy)

                case_b_dataset.append({
                    "sku": sku,
                    "view": v,
                    "img_path": p_img,
                    "gt_defects": mapped_gts
                })
    total_gt_case_b = sum(len(d["gt_defects"]) for d in case_b_dataset)
    print(f"[DATASET] Case B: {len(case_b_dataset)} ảnh, tổng cộng {total_gt_case_b} GT defects.")

    # 3. Nạp 30 ảnh Intact Benchmark
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    with open(os.path.join(intact_dir, "intact_30_metadata.json"), "r", encoding="utf-8") as f:
        intact_metadata = json.load(f)
    intact_dataset = []
    for item in intact_metadata:
        p_img = os.path.join(intact_dir, item["filename"])
        if os.path.exists(p_img):
            intact_dataset.append({
                "sku": item["sku"],
                "view": item["view"],
                "img_path": p_img,
                "filename": item["filename"]
            })
    print(f"[DATASET] Intact Benchmark: {len(intact_dataset)} ảnh đối chứng.")

    # 4. Chạy 4 cấu hình đánh giá độc lập
    configs = [
        {"id": "cfg0_baseline", "name": "Baseline Alone (T=450, K=7, P=40)", "use_hessian": False, "use_tophat": False},
        {"id": "cfg1_hessian", "name": "Baseline + Hessian Only (Branch 5A)", "use_hessian": True, "use_tophat": False},
        {"id": "cfg2_tophat", "name": "Baseline + Black Top-Hat Only (Branch 5B)", "use_hessian": False, "use_tophat": True},
        {"id": "cfg3_combined", "name": "Baseline + Combined (Hessian + Top-Hat)", "use_hessian": True, "use_tophat": True}
    ]

    all_results = {}

    for cfg in configs:
        cfg_id = cfg["id"]
        cfg_name = cfg["name"]
        print(f"\n{'='*75}\n>>> ĐANG CHẠY: {cfg_name} <<<\n{'='*75}")
        t_start_cfg = time.time()

        # A. ĐÁNH GIÁ 2 CA TRỌNG ĐIỂM
        focal_results = {}
        for fc in focal_cases:
            prof_id = resolve_profile_id(fc["sku"], fc["view"], pipe.profiles_dir)
            # Baseline inspect
            res_base = pipe.inspect_return(fc["img_path"], prof_id, output_dir=uploads_dir, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
            base_cands = res_base.get("defects", [])
            for bc in base_cands: bc["branch"] = "baseline"
            
            # New branch extractions directly on canvas image
            canvas_im = clean_rembg_image(fc["img_path"], target_size=1024)
            vase_m = pipe.extract_vase_mask(canvas_im)
            
            new_cands = []
            h_info = {"pre_filter_count": 0, "post_filter_count": 0}
            t_info = {"pre_filter_count": 0, "post_filter_count": 0}
            
            if cfg["use_hessian"]:
                h_res = detect_hessian_ridges(canvas_im, vase_m)
                h_info = {"pre_filter_count": h_res["pre_filter_count"], "post_filter_count": h_res["post_filter_count"]}
                new_cands.extend(h_res["candidates"])
                
            if cfg["use_tophat"]:
                t_res = detect_black_tophat_fissures(canvas_im, vase_m)
                t_info = {"pre_filter_count": t_res["pre_filter_count"], "post_filter_count": t_res["post_filter_count"]}
                new_cands.extend(t_res["candidates"])
                
            merged_cands, overlap_cnt, added_cnt = merge_and_nms_candidates(base_cands, new_cands)
            match_res = match_gt_to_candidates([fc], merged_cands)
            
            is_hit = match_res["strict_hit_count"] > 0
            best_match = match_res["matched_strict"][0] if is_hit else None
            
            focal_results[f"defect_{fc['defect_id']}"] = {
                "defect_id": fc["defect_id"],
                "sku": fc["sku"],
                "view": fc["view"],
                "hit_strict": bool(is_hit),
                "gt_coverage": best_match["gt_coverage"] if best_match else 0.0,
                "center_in_candidate": best_match["center_in_candidate"] if best_match else False,
                "matched_branch": best_match["cand_branch"] if best_match else None,
                "base_candidate_count": len(base_cands),
                "total_candidate_count": len(merged_cands),
                "overlap_with_base": overlap_cnt,
                "added_from_branch": added_cnt,
                "hessian_info": h_info,
                "tophat_info": t_info
            }

        # B. ĐÁNH GIÁ 20 ẢNH CASE B DEFECTIVE
        strict_hits_total = 0
        class_hits_total = 0
        legacy_hits_total = 0
        per_class_stats = {
            "crack": {"gt": 4, "anom": 0, "cls": 0},
            "chip": {"gt": 5, "anom": 0, "cls": 0},
            "stain": {"gt": 5, "anom": 0, "cls": 0}
        }
        case_b_records = []
        total_overlap_case_b = 0
        total_added_case_b = 0

        for item in case_b_dataset:
            prof_id = resolve_profile_id(item["sku"], item["view"], pipe.profiles_dir)
            res_base = pipe.inspect_return(item["img_path"], prof_id, output_dir=uploads_dir, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
            base_cands = res_base.get("defects", [])
            for bc in base_cands: bc["branch"] = "baseline"
            
            canvas_im = clean_rembg_image(item["img_path"], target_size=1024)
            vase_m = pipe.extract_vase_mask(canvas_im)
            
            new_cands = []
            if cfg["use_hessian"]:
                h_res = detect_hessian_ridges(canvas_im, vase_m)
                new_cands.extend(h_res["candidates"])
            if cfg["use_tophat"]:
                t_res = detect_black_tophat_fissures(canvas_im, vase_m)
                new_cands.extend(t_res["candidates"])
                
            merged_cands, overlap_cnt, added_cnt = merge_and_nms_candidates(base_cands, new_cands)
            total_overlap_case_b += overlap_cnt
            total_added_case_b += added_cnt
            
            match_res = match_gt_to_candidates(item["gt_defects"], merged_cands)
            strict_hits_total += match_res["strict_hit_count"]
            class_hits_total += match_res["strict_class_correct_count"]
            legacy_hits_total += match_res["legacy_hit_count"]
            
            for m in match_res["matched_strict"]:
                cat = m["gt_cat"]
                per_class_stats[cat]["anom"] += 1
                if m["is_class_correct"]:
                    per_class_stats[cat]["cls"] += 1

            case_b_records.append({
                "sku": item["sku"],
                "view": item["view"],
                "gt_count": len(item["gt_defects"]),
                "strict_hits": match_res["strict_hit_count"],
                "class_hits": match_res["strict_class_correct_count"],
                "base_cands": len(base_cands),
                "merged_cands": len(merged_cands)
            })

        # C. ĐÁNH GIÁ 30 ẢNH BÌNH LÀNH ĐỐI CHỨNG
        false_alarm_images = 0
        total_false_cands = 0
        intact_branch_noise = {"hessian_noise": 0, "tophat_noise": 0, "base_noise": 0}
        intact_records = []

        for item in intact_dataset:
            prof_id = resolve_profile_id(item["sku"], item["view"], pipe.profiles_dir)
            res_base = pipe.inspect_return(item["img_path"], prof_id, output_dir=uploads_dir, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
            base_cands = res_base.get("defects", [])
            for bc in base_cands: bc["branch"] = "baseline"
            intact_branch_noise["base_noise"] += len(base_cands)
            
            canvas_im = clean_rembg_image(item["img_path"], target_size=1024)
            vase_m = pipe.extract_vase_mask(canvas_im)
            
            new_cands = []
            if cfg["use_hessian"]:
                h_res = detect_hessian_ridges(canvas_im, vase_m)
                new_cands.extend(h_res["candidates"])
                intact_branch_noise["hessian_noise"] += len(h_res["candidates"])
            if cfg["use_tophat"]:
                t_res = detect_black_tophat_fissures(canvas_im, vase_m)
                new_cands.extend(t_res["candidates"])
                intact_branch_noise["tophat_noise"] += len(t_res["candidates"])
                
            merged_cands, _, _ = merge_and_nms_candidates(base_cands, new_cands)
            has_fa = len(merged_cands) > 0
            if has_fa:
                false_alarm_images += 1
                total_false_cands += len(merged_cands)
                
            intact_records.append({
                "filename": item["filename"],
                "sku": item["sku"],
                "view": item["view"],
                "candidates_count": len(merged_cands),
                "has_false_alarm": bool(has_fa)
            })

        elapsed = time.time() - t_start_cfg
        strict_anom_recall = float(strict_hits_total) / float(total_gt_case_b) * 100.0
        strict_cls_recall = float(class_hits_total) / float(total_gt_case_b) * 100.0
        fa_rate = float(false_alarm_images) / float(len(intact_dataset)) * 100.0

        print(f"\n--- KẾT QUẢ TỔNG HỢP {cfg_name} ---")
        print(f"  Focal Defect 242 (B20 front): Hit={focal_results['defect_242']['hit_strict']} (Cov={focal_results['defect_242']['gt_coverage']}, Branch={focal_results['defect_242']['matched_branch']})")
        print(f"  Focal Defect 362 (B6 front):  Hit={focal_results['defect_362']['hit_strict']} (Cov={focal_results['defect_362']['gt_coverage']}, Branch={focal_results['defect_362']['matched_branch']})")
        print(f"  Case B Strict Anomaly Recall:  {strict_hits_total}/14 ({strict_anom_recall:.1f}%)")
        print(f"  Case B Strict Class Recall:    {class_hits_total}/14 ({strict_cls_recall:.1f}%)")
        print(f"  Case B Phân loại theo lớp (Anomaly / Class):")
        for cat, st in per_class_stats.items():
            print(f"    {cat.capitalize():<6}: {st['anom']}/{st['gt']} (Cls {st['cls']})")
        print(f"  Báo động giả 30 ảnh lành:      {false_alarm_images}/30 ({fa_rate:.1f}%) | Tổng cands giả={total_false_cands}")
        print(f"  Chi tiết nhiễu ảnh lành:       Base={intact_branch_noise['base_noise']}, Hessian={intact_branch_noise['hessian_noise']}, Top-Hat={intact_branch_noise['tophat_noise']}")
        print(f"  Thời gian chạy cấu hình:       {elapsed:.1f}s")
        sys.stdout.flush()

        all_results[cfg_id] = {
            "name": cfg_name,
            "use_hessian": cfg["use_hessian"],
            "use_tophat": cfg["use_tophat"],
            "focal_results": focal_results,
            "case_b": {
                "strict_anomaly_recall_pct": float(round(strict_anom_recall, 2)),
                "strict_class_recall_pct": float(round(strict_cls_recall, 2)),
                "strict_hits": int(strict_hits_total),
                "class_hits": int(class_hits_total),
                "legacy_hits": int(legacy_hits_total),
                "total_gt": int(total_gt_case_b),
                "per_class_stats": per_class_stats,
                "total_branch_overlap": int(total_overlap_case_b),
                "total_branch_added": int(total_added_case_b)
            },
            "intact_benchmark": {
                "false_alarm_images": int(false_alarm_images),
                "false_alarm_rate_pct": float(round(fa_rate, 2)),
                "total_false_cands": int(total_false_cands),
                "intact_branch_noise": intact_branch_noise
            },
            "elapsed_seconds": float(round(elapsed, 2))
        }

    out_path = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "step5_focal_branches_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Đã lưu toàn bộ kết quả nghiên cứu độc lập Bước 5 vào: {out_path}")
    print(f"[TOTAL TIME] Tổng thời gian thực nghiệm: {time.time() - start_time:.1f}s")

if __name__ == "__main__":
    main()
