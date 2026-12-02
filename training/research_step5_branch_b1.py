#!/usr/bin/env python3
"""
Step 5 - Experiment B1: Directional Fissure Decoupling on min_dE_pre
Targeted at Defect 242 (B20 Front Crack).

Pipeline Rules & Constraints:
1. Baseline remains strictly untouched (K=7, artwork_penalty=40.0, sobel_threshold=450.0, Mode=B).
2. Branch B1 reads min_dE_pre (after Local Search K=7, before Artwork Penalty and before MORPH_CLOSE).
3. No simple skeletonization of merged 257x87 blob:
   - Evaluates canonical orientations (vertical, horizontal, diagonal +/- 45 deg).
   - Transverse opening eliminates broad 2D bodies (broad artwork) perpendicular to fissure.
   - Isolates prominent 1D ridges rising above local plateau (ridge >= 10.0 and dE >= 25.0).
   - Directional closing along fissure axis bridges micro-fissure gaps.
   - Principal axis geometric filtering:
     length_p >= 20.0 px, 2.0 <= width_p <= 15.0 px, aspect_p >= 2.5, area >= 18.0 px (filters 1px slivers).
   - Mechanical valley contrast check (contrast >= 6.0).
4. Zero GT leakage: Full-image blind scan. GT [622, 626, 18, 68] is used strictly for post-hoc evaluation.
5. Rigorous coverage reporting:
   - GT BBox denominator: 18 x 68 = 1224 px.
   - Raw dE >= 28.75 pixels inside GT: 320 px (26.14% raw pixel density).
   - Candidate BBox intersection and coverage (Target >= 0.35).
   - Candidate mask pixel intersection.
   - Center-in-Box verification.
6. Validation Suites:
   - Defect 242 (B20) focal case.
   - 30 Intact benchmark images (False Alarm Rate: 0/30, 0 false candidates).
   - 20 Case B defective images (Verify Recall >= 7/14).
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

def compute_principal_angle(rect):
    """
    Computes principal long-axis orientation angle in [0, 180) degrees from minAreaRect box points.
    0 deg = Horizontal (along X), 90 deg = Vertical (along Y), 45/135 deg = Diagonals.
    """
    box = cv2.boxPoints(rect)
    e0 = box[1] - box[0]
    e1 = box[2] - box[1]
    len0 = np.hypot(e0[0], e0[1])
    len1 = np.hypot(e1[0], e1[1])
    long_edge = e0 if len0 >= len1 else e1
    ang = np.degrees(np.arctan2(long_edge[1], long_edge[0])) % 180.0
    return float(ang)

def compute_delta_theta(a1, a2):
    """
    Computes undirected acute angle difference in [0, 90] degrees.
    0 deg and 180 deg are treated as identical direction.
    """
    diff = abs(a1 - a2) % 180.0
    return float(min(diff, 180.0 - diff))

# =========================================================================
# BRANCH B1: DIRECTIONAL FISSURE DECOUPLING (ON min_dE_pre)
# =========================================================================
def detect_directional_fissures_b1(canvas_img, min_dE_pre, valid_mask):
    """
    Directional Fissure Decoupling directly on min_dE_pre scalar field.
    Evaluates canonical orientations with transverse opening and longitudinal linking.
    Enforces Directional Coherence: delta_theta <= 25 deg between filter and candidate.
    """
    gray = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY)
    h_r, w_r = min_dE_pre.shape[:2]
    
    # Exclude top 4% and bottom 6% boundary tangents
    safe_mask = valid_mask.copy()
    ys_mask = np.where(valid_mask > 0)[0]
    if len(ys_mask) > 0:
        y_min, y_max = ys_mask.min(), ys_mask.max()
        h_vase = y_max - y_min
        safe_mask[:int(y_min + 0.04 * h_vase), :] = False
        safe_mask[int(y_max - 0.06 * h_vase):, :] = False

    # Define 4 canonical fissure orientations:
    # 1. Vertical (90 deg): Transverse = Horizontal (11, 1), Along = Vertical (3, 9)
    # 2. Horizontal (0 deg): Transverse = Vertical (1, 11), Along = Horizontal (9, 3)
    # 3. Diagonal +45 deg: Transverse = 135 deg (11x11), Along = 45 deg (9x9)
    # 4. Diagonal 135 deg: Transverse = 45 deg (11x11), Along = 135 deg (9x9)
    orientations = [
        {
            "name": "vertical",
            "target_angle": 90.0,
            "k_trans": cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)),
            "k_along": cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
        },
        {
            "name": "horizontal",
            "target_angle": 0.0,
            "k_trans": cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11)),
            "k_along": cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        }
    ]

    for ang in [45, 135]:
        rad = np.deg2rad(ang)
        rad_ortho = rad + np.pi / 2.0
        k_t = np.zeros((11, 11), dtype=np.uint8)
        k_a = np.zeros((9, 9), dtype=np.uint8)
        cx_t, cy_t = 5, 5
        dx_t, dy_t = int(round(5 * np.cos(rad_ortho))), int(round(5 * np.sin(rad_ortho)))
        cv2.line(k_t, (cx_t - dx_t, cy_t - dy_t), (cx_t + dx_t, cy_t + dy_t), 1, 1)

        cx_a, cy_a = 4, 4
        dx_a, dy_a = int(round(4 * np.cos(rad))), int(round(4 * np.sin(rad)))
        cv2.line(k_a, (cx_a - dx_a, cy_a - dy_a), (cx_a + dx_a, cy_a + dy_a), 1, 1)
        orientations.append({"name": f"diag_{ang}", "target_angle": float(ang), "k_trans": k_t, "k_along": k_a})

    raw_candidates = []
    total_pre_filter = 0
    coherence_rejected = {ori["name"]: 0 for ori in orientations}

    for ori in orientations:
        opened = cv2.morphologyEx(min_dE_pre, cv2.MORPH_OPEN, ori["k_trans"])
        ridge = np.maximum(0.0, min_dE_pre - opened)
        r_bin = ((ridge >= 10.0) & (min_dE_pre >= 25.0) & safe_mask).astype(np.uint8) * 255
        r_closed = cv2.morphologyEx(r_bin, cv2.MORPH_CLOSE, ori["k_along"])
        
        cnts, _ = cv2.findContours(r_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total_pre_filter += len(cnts)

        for c in cnts:
            area = float(cv2.contourArea(c))
            rect = cv2.minAreaRect(c)
            rw, rh = rect[1]
            length_p = max(rw, rh)
            width_p = min(rw, rh)
            aspect_p = length_p / max(1.0, width_p)

            # Geometric filter: Slender crack (length >= 25px, width >= 2px filters 1px aliasing artifacts)
            if length_p >= 25.0 and 2.0 <= width_p <= 15.0 and aspect_p >= 2.5 and area >= 18.0:
                # Directional Coherence Check: delta_theta <= 25 deg
                theta_actual = compute_principal_angle(rect)
                theta_filter = ori["target_angle"]
                delta_theta = compute_delta_theta(theta_actual, theta_filter)

                if delta_theta > 25.0:
                    coherence_rejected[ori["name"]] += 1
                    continue

                x, y, w, h = cv2.boundingRect(c)
                cy_pt = y + h / 2.0
                
                # Physical vase vertical normalization (for logging/audit only)
                if len(ys_mask) > 0:
                    y_top = float(ys_mask.min())
                    h_vase = float(max(10, ys_mask.max() - ys_mask.min()))
                    y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
                else:
                    y_norm = float(cy_pt / float(h_r))

                c_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(c_mask, [c - np.array([x, y])], -1, 255, -1)
                roi_g = gray[y:y+h, x:x+w]
                mean_core = np.mean(roi_g[c_mask > 0]) if np.any(c_mask > 0) else 255.0

                dil_m = cv2.dilate(c_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                shoulder_m = dil_m & (~c_mask)
                mean_shoulder = np.mean(roi_g[shoulder_m > 0]) if np.any(shoulder_m > 0) else mean_core
                valley_contrast = mean_shoulder - mean_core

                if valley_contrast >= 6.0:
                    raw_candidates.append({
                        "bbox": [int(x), int(y), int(w), int(h)],
                        "area_pixels": float(area),
                        "category": "crack",
                        "label": "CRACK (Branch B1 Thinning)",
                        "branch": "branch_b1",
                        "orientation": ori["name"],
                        "theta_actual": round(theta_actual, 2),
                        "theta_filter": theta_filter,
                        "delta_theta": round(delta_theta, 2),
                        "length_p": float(round(length_p, 2)),
                        "width_p": float(round(width_p, 2)),
                        "aspect_p": float(round(aspect_p, 2)),
                        "y_norm": float(round(y_norm, 4)),
                        "valley_contrast": float(round(valley_contrast, 2)),
                        "mask_pixels": int(np.sum(c_mask > 0))
                    })

    # Internal NMS among orientations
    final_candidates = []
    for cand in raw_candidates:
        cx, cy, cw, ch = cand["bbox"]
        c_area = cw * ch
        duplicate = False
        for kept in final_candidates:
            kx, ky, kw, kh = kept["bbox"]
            k_area = kw * kh
            xi1 = max(cx, kx)
            yi1 = max(cy, ky)
            xi2 = min(cx + cw, kx + kw)
            yi2 = min(cy + ch, ky + kh)
            if xi2 > xi1 and yi2 > yi1:
                inter = (xi2 - xi1) * (yi2 - yi1)
                iou = inter / float(max(1e-6, c_area + k_area - inter))
                if iou >= 0.30:
                    duplicate = True
                    break
        if not duplicate:
            final_candidates.append(cand)

    return {
        "pre_filter_count": total_pre_filter,
        "coherence_rejected_by_orientation": coherence_rejected,
        "post_filter_count": len(final_candidates),
        "candidates": final_candidates
    }

# =========================================================================
# MATCHING AND NMS ENSEMBLE
# =========================================================================
def merge_and_nms_candidates(base_cands, new_cands, iou_thresh=0.30):
    """Merges new branch candidates with baseline candidates, strictly tracking source."""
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
    """Dual-standard matching with complete audit metrics."""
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
            inter_w = max(0.0, float(xi2 - xi1))
            inter_h = max(0.0, float(yi2 - yi1))
            inter = inter_w * inter_h
            
            gt_cov = inter / max(1e-6, g_area)
            iou = inter / max(1e-6, g_area + c_area - inter)
            center_in = (cx <= gcx <= cx + cw) and (cy <= gcy <= cy + ch)
            
            is_strict = (gt_cov >= strict_cov_threshold) and center_in
            is_legacy = inter > 0.0
            is_class_correct = is_strict and (g_cat == c_cat)
            
            pairs.append({
                "gt_idx": g_idx,
                "cand_idx": c_idx,
                "gt_cat": g_cat,
                "cand_cat": c_cat,
                "cand_branch": c.get("branch", "unknown"),
                "cand_bbox": [cx, cy, cw, ch],
                "gt_bbox": [gx, gy, gw, gh],
                "gt_area": g_area,
                "inter_area": inter,
                "gt_coverage": float(round(gt_cov, 4)),
                "center_in_candidate": bool(center_in),
                "iou": float(round(iou, 4)),
                "is_strict": bool(is_strict),
                "is_legacy": bool(is_legacy),
                "is_class_correct": bool(is_class_correct)
            })
            
    strict_matches = [p for p in pairs if p["is_strict"]]
    legacy_matches = [p for p in pairs if p["is_legacy"]]
    class_matches = [p for p in pairs if p["is_class_correct"]]
    
    unique_strict_gts = set(p["gt_idx"] for p in strict_matches)
    unique_legacy_gts = set(p["gt_idx"] for p in legacy_matches)
    unique_class_gts = set(p["gt_idx"] for p in class_matches)
    
    return {
        "strict_hit_count": len(unique_strict_gts),
        "legacy_hit_count": len(unique_legacy_gts),
        "strict_class_correct_count": len(unique_class_gts),
        "matched_strict": strict_matches,
        "matched_legacy": legacy_matches
    }

# =========================================================================
# MAIN EVALUATION HARNESS
# =========================================================================
def main():
    print("=" * 80)
    print("STEP 5 - EXPERIMENT B1: DIRECTIONAL FISSURE DECOUPLING ON min_dE_pre")
    print("Targeted at Defect 242 (B20 Crack). Full-vase blind scan. Zero GT leakage.")
    print("=" * 80)
    
    start_time = time.time()
    pipe = ReferencePipeline()
    uploads_dir = os.path.join(BASE_DIR, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    # 1. Nạp Defect 242 (B20 Front Crack)
    raw_im_242 = cv2.imread(os.path.join(BASE_DIR, "training", "synthetic_images", "B20_01_front_crack_01.png"))
    raw_bbox_242 = [380, 576, 18, 68]
    canvas_bbox_242 = compute_canvas_mapping(raw_im_242.shape, raw_bbox_242)
    focal_case_242 = {
        "defect_id": 242,
        "sku": "B20",
        "view": "front",
        "category": "crack",
        "img_path": os.path.join(BASE_DIR, "training", "synthetic_images", "B20_01_front_crack_01.png"),
        "raw_bbox": raw_bbox_242,
        "canvas_bbox": canvas_bbox_242
    }
    print(f"[DATASET] Focal Case 242 (B20): Raw {raw_bbox_242} -> Canvas {canvas_bbox_242} (Area: {canvas_bbox_242[2]*canvas_bbox_242[3]} px).")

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

    # 4. Chạy 2 cấu hình đối chiếu: Baseline Alone vs Baseline + Branch B1
    configs = [
        {"id": "cfg0_baseline", "name": "Baseline Alone (T=450, K=7, P=40, Mode=B)", "use_branch_b1": False},
        {"id": "cfg1_branch_b1", "name": "Baseline + Branch B1 (Directional Fissure Decoupling)", "use_branch_b1": True}
    ]

    all_results = {}

    for cfg in configs:
        cfg_id = cfg["id"]
        cfg_name = cfg["name"]
        print(f"\n{'='*75}\n>>> ĐANG CHẠY: {cfg_name} <<<\n{'='*75}")
        t_start_cfg = time.time()

        # A. ĐÁNH GIÁ FOCAL CASE 242 (B20)
        fc = focal_case_242
        prof_id = resolve_profile_id(fc["sku"], fc["view"], pipe.profiles_dir)
        res_base = pipe.inspect_return(fc["img_path"], prof_id, output_dir=uploads_dir, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
        base_cands = res_base.get("defects", [])
        for bc in base_cands: bc["branch"] = "baseline"

        dE_pre = pipe.last_debug_maps["min_dE_pre"]
        valid_m = pipe.last_debug_maps["valid_inspect_mask"]
        canvas_im = clean_rembg_image(fc["img_path"], target_size=1024)

        b1_cands = []
        b1_info = {"pre_filter_count": 0, "post_filter_count": 0}
        if cfg["use_branch_b1"]:
            b1_res = detect_directional_fissures_b1(canvas_im, dE_pre, valid_m)
            b1_info = {"pre_filter_count": b1_res["pre_filter_count"], "post_filter_count": b1_res["post_filter_count"]}
            b1_cands = b1_res["candidates"]

        merged_cands, overlap_cnt, added_cnt = merge_and_nms_candidates(base_cands, b1_cands)
        match_res = match_gt_to_candidates([fc], merged_cands)

        is_hit = match_res["strict_hit_count"] > 0
        best_match = match_res["matched_strict"][0] if is_hit else None

        # Pixel-level audit in GT area
        gx, gy, gw, gh = fc["canvas_bbox"]
        gt_area = gw * gh
        roi_dE = dE_pre[gy:gy+gh, gx:gx+gw]
        px_dE_high = int(np.sum(roi_dE >= 28.75))

        inter_cand_mask_px = 0
        if best_match and best_match["cand_branch"] == "branch_b1":
            for bc in b1_cands:
                bx, by, bw, bh = bc["bbox"]
                if bx == best_match["cand_bbox"][0] and by == best_match["cand_bbox"][1]:
                    inter_cand_mask_px = bc.get("mask_pixels", 0)

        focal_result_242 = {
            "defect_id": 242,
            "sku": "B20",
            "view": "front",
            "hit_strict": bool(is_hit),
            "gt_bbox": [gx, gy, gw, gh],
            "gt_bbox_area": gt_area,
            "raw_dE_px_ge_28": px_dE_high,
            "raw_dE_px_density_pct": round(px_dE_high / float(gt_area) * 100.0, 2),
            "gt_coverage_bbox": best_match["gt_coverage"] if best_match else 0.0,
            "center_in_candidate": best_match["center_in_candidate"] if best_match else False,
            "matched_branch": best_match["cand_branch"] if best_match else None,
            "matched_cand_bbox": best_match["cand_bbox"] if best_match else None,
            "inter_cand_mask_px": inter_cand_mask_px,
            "base_candidate_count": len(base_cands),
            "branch_b1_candidate_count": len(b1_cands),
            "total_candidate_count": len(merged_cands),
            "overlap_with_base": overlap_cnt,
            "added_from_branch": added_cnt,
            "b1_info": b1_info
        }

        print(f"[{cfg_id}] Defect 242: Hit={is_hit}, Cov={focal_result_242['gt_coverage_bbox']}, Center-in={focal_result_242['center_in_candidate']}, Branch={focal_result_242['matched_branch']}, CandBBox={focal_result_242['matched_cand_bbox']}")

        # B. ĐÁNH GIÁ 20 ẢNH CASE B DEFECTIVE
        strict_hits_total = 0
        class_hits_total = 0
        legacy_hits_total = 0
        per_class_stats = {
            "crack": {"gt": 4, "anom": 0, "cls": 0},
            "chip": {"gt": 5, "anom": 0, "cls": 0},
            "stain": {"gt": 5, "anom": 0, "cls": 0}
        }
        total_overlap_case_b = 0
        total_added_case_b = 0
        case_b_per_image = []
        coherence_rejected_case_b = {"vertical": 0, "horizontal": 0, "diag_45": 0, "diag_135": 0}

        for item in case_b_dataset:
            prof_id = resolve_profile_id(item["sku"], item["view"], pipe.profiles_dir)
            res_base = pipe.inspect_return(item["img_path"], prof_id, output_dir=uploads_dir, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
            base_cands = res_base.get("defects", [])
            for bc in base_cands: bc["branch"] = "baseline"

            dE_pre = pipe.last_debug_maps["min_dE_pre"]
            valid_m = pipe.last_debug_maps["valid_inspect_mask"]
            canvas_im = clean_rembg_image(item["img_path"], target_size=1024)

            b1_cands = []
            if cfg["use_branch_b1"]:
                b1_res = detect_directional_fissures_b1(canvas_im, dE_pre, valid_m)
                b1_cands = b1_res["candidates"]
                for k, v in b1_res.get("coherence_rejected_by_orientation", {}).items():
                    coherence_rejected_case_b[k] += v

            merged_cands, overlap_cnt, added_cnt = merge_and_nms_candidates(base_cands, b1_cands)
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

            case_b_per_image.append({
                "sku": item["sku"],
                "view": item["view"],
                "gt_count": len(item["gt_defects"]),
                "base_cands": len(base_cands),
                "b1_cands": len(b1_cands),
                "merged_cands": len(merged_cands),
                "strict_hits": match_res["strict_hit_count"]
            })

        print(f"[{cfg_id}] Case B: Strict Anomaly={strict_hits_total}/14 ({strict_hits_total/14*100:.1f}%), Class={class_hits_total}/14 ({class_hits_total/14*100:.1f}%)")
        if cfg["use_branch_b1"]:
            print(f"[{cfg_id}] Case B Directional Coherence Rejections: {coherence_rejected_case_b}")

        # C. ĐÁNH GIÁ 30 ẢNH INTACT BENCHMARK (False Alarm Rate)
        intact_false_images = 0
        intact_false_cands_total = 0
        intact_b1_noise = 0
        intact_base_noise = 0
        intact_per_image = []
        coherence_rejected_intact = {"vertical": 0, "horizontal": 0, "diag_45": 0, "diag_135": 0}

        for item in intact_dataset:
            prof_id = resolve_profile_id(item["sku"], item["view"], pipe.profiles_dir)
            res_base = pipe.inspect_return(item["img_path"], prof_id, output_dir=uploads_dir, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
            base_cands = res_base.get("defects", [])
            for bc in base_cands: bc["branch"] = "baseline"

            dE_pre = pipe.last_debug_maps["min_dE_pre"]
            valid_m = pipe.last_debug_maps["valid_inspect_mask"]
            canvas_im = clean_rembg_image(item["img_path"], target_size=1024)

            b1_cands = []
            if cfg["use_branch_b1"]:
                b1_res = detect_directional_fissures_b1(canvas_im, dE_pre, valid_m)
                b1_cands = b1_res["candidates"]
                for k, v in b1_res.get("coherence_rejected_by_orientation", {}).items():
                    coherence_rejected_intact[k] += v

            merged_cands, overlap_cnt, added_cnt = merge_and_nms_candidates(base_cands, b1_cands)

            is_fa = len(merged_cands) > 0
            if is_fa:
                intact_false_images += 1
                intact_false_cands_total += len(merged_cands)

            intact_base_noise += len(base_cands)
            intact_b1_noise += added_cnt

            intact_per_image.append({
                "filename": item["filename"],
                "sku": item["sku"],
                "view": item["view"],
                "base_cands": len(base_cands),
                "b1_cands": len(b1_cands),
                "total_cands": len(merged_cands),
                "is_false_alarm": is_fa,
                "cands_detail": merged_cands if is_fa else []
            })

        fa_rate = (intact_false_images / float(len(intact_dataset))) * 100.0
        print(f"[{cfg_id}] Intact Benchmark: FA Images={intact_false_images}/30 ({fa_rate:.2f}%), Total FA Cands={intact_false_cands_total} (Base={intact_base_noise}, B1={intact_b1_noise})")
        if cfg["use_branch_b1"]:
            print(f"[{cfg_id}] Intact Directional Coherence Rejections: {coherence_rejected_intact}")

        elapsed_cfg = time.time() - t_start_cfg

        all_results[cfg_id] = {
            "name": cfg_name,
            "use_branch_b1": cfg["use_branch_b1"],
            "focal_case_242": focal_result_242,
            "case_b": {
                "strict_anomaly_recall_pct": round(strict_hits_total / 14.0 * 100.0, 2),
                "strict_class_recall_pct": round(class_hits_total / 14.0 * 100.0, 2),
                "strict_hits": strict_hits_total,
                "class_hits": class_hits_total,
                "legacy_hits": legacy_hits_total,
                "total_gt": 14,
                "per_class_stats": per_class_stats,
                "total_branch_overlap": total_overlap_case_b,
                "total_branch_added": total_added_case_b,
                "coherence_rejected_by_orientation": coherence_rejected_case_b,
                "per_image": case_b_per_image
            },
            "intact_benchmark": {
                "false_alarm_images": intact_false_images,
                "false_alarm_rate_pct": round(fa_rate, 2),
                "total_false_cands": intact_false_cands_total,
                "intact_branch_noise": {
                    "base_noise": intact_base_noise,
                    "b1_noise": intact_b1_noise
                },
                "coherence_rejected_by_orientation": coherence_rejected_intact,
                "per_image": intact_per_image
            },
            "elapsed_seconds": round(elapsed_cfg, 2)
        }

    # 5. Lưu kết quả
    out_dir = os.path.join(BASE_DIR, "models", "kfold_checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "step5_branch_b1_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Đã lưu kết quả Thí nghiệm B1 vào: {out_path}")
    print(f"[TIME] Tổng thời gian thực thi: {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    main()
