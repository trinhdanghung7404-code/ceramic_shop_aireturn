#!/usr/bin/env python3
"""
Independent Deep Audit Script: Tracing 5 Chip Failures (Case B) Through Every Pipeline Stage.
Strictly Read-Only: Does not modify core/pipeline.py or any system threshold.
"""

import os
import sys
import json
import cv2
import torch
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id
from core.preprocessor import clean_rembg_image

def audit_all_chips():
    pipe = ReferencePipeline()
    
    chip_cases = [
        {"id": "CHIP-1", "sku": "B14", "view": "front", "gt_bbox": [360, 95, 25, 22], "desc": "Mẻ vành miệng trái B14"},
        {"id": "CHIP-2", "sku": "B14", "view": "front", "gt_bbox": [514, 60, 67, 166], "desc": "Mẻ miệng ăn sâu xuống cổ bình B14"},
        {"id": "CHIP-3", "sku": "B21", "view": "front", "gt_bbox": [398, 80, 26, 30], "desc": "Mẻ vành miệng B21"},
        {"id": "CHIP-4", "sku": "B22", "view": "front", "gt_bbox": [375, 91, 21, 22], "desc": "Mẻ vành miệng trái B22"},
        {"id": "CHIP-5", "sku": "B22", "view": "left", "gt_bbox": [631, 95, 29, 20], "desc": "Mẻ vành miệng phải B22"}
    ]
    
    audit_results = []
    
    print("=" * 80)
    print("KIỂM TOÁN CHUYÊN SÂU NGUYÊN NHÂN BỎ SÓT 5 CA CHIP (CASE B)")
    print("=" * 80)
    
    for c in chip_cases:
        cid = c["id"]
        sku = c["sku"]
        v = c["view"]
        gx, gy, gw, gh = c["gt_bbox"]
        gt_area = gw * gh
        
        img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        
        # 1. Run baseline inspection
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
        
        # 2. Extract internal states
        ret_canvas = clean_rembg_image(img_p, target_size=1024)
        ret_lab = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
        ret_gray = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2GRAY)
        
        prof_p = os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt")
        prof = torch.load(prof_p, map_location="cpu", weights_only=False)
        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]
        ref_edge_tol = prof["edge_tolerance_map"]
        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        
        valid_m = pipe.last_debug_maps["valid_inspect_mask"]
        dE_pre = pipe.last_debug_maps["min_dE_pre"]
        dE_post = pipe.last_debug_maps["min_dE_post"]
        art_zone = pipe.last_debug_maps["artwork_zone"]
        
        # A. Stage 2: Mask analysis
        roi_mask = valid_m[gy:gy+gh, gx:gx+gw]
        valid_px = int(np.sum(roi_mask))
        mask_cov = valid_px / float(gt_area)
        
        # B. Stage 4 & 5: Differential signal analysis
        roi_dE_pre = dE_pre[gy:gy+gh, gx:gx+gw]
        roi_dE_post = dE_post[gy:gy+gh, gx:gx+gw]
        roi_art = art_zone[gy:gy+gh, gx:gx+gw]
        
        px_ge_25_pre = int(np.sum(roi_dE_pre >= 25.0))
        px_ge_25_post = int(np.sum(roi_dE_post >= 25.0))
        art_px = int(np.sum(roi_art > 0))
        art_pct = art_px / float(gt_area) * 100.0
        
        # C. Stage 7: Binarization & Morphology Contours
        bin_raw = (dE_post >= 25.0) & valid_m
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        bin_closed = cv2.morphologyEx(bin_raw.astype(np.uint8)*255, cv2.MORPH_CLOSE, kernel_close)
        
        cnts, _ = cv2.findContours(bin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        intersecting_contours = []
        for cnt in cnts:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            xi1 = max(gx, cx); yi1 = max(gy, cy)
            xi2 = min(gx+gw, cx+cw); yi2 = min(gy+gh, cy+ch)
            if xi2 > xi1 and yi2 > yi1:
                inter = (xi2 - xi1) * (yi2 - yi1)
                cov = inter / float(gt_area)
                area = float(cv2.contourArea(cnt))
                
                # Check downstream gates for this contour
                cy_pt = cy + ch / 2.0
                ys_all = np.where(ref_fg > 0)[0]
                y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
                h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else 1024.0
                y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
                
                # roi dL
                c_m = np.zeros((ch, cw), dtype=np.uint8)
                cv2.drawContours(c_m, [cnt - np.array([cx, cy])], -1, 255, -1)
                roi_dL = ret_lab[cy:cy+ch, cx:cx+cw, 0] - ref_lab[cy:cy+ch, cx:cx+cw, 0]
                pts_dL = roi_dL[c_m > 0]
                min_dL = float(np.min(pts_dL)) if len(pts_dL) > 0 else 0.0
                mean_dL = float(np.mean(pts_dL)) if len(pts_dL) > 0 else 0.0
                
                # Sobel
                sob_x = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
                sob_y = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
                sob_mag = cv2.magnitude(sob_x, sob_y)
                roi_sob = sob_mag[cy:cy+ch, cx:cx+cw]
                pts_sob = roi_sob[c_m > 0]
                max_sob = float(np.max(pts_sob)) if len(pts_sob) > 0 else 0.0
                p95_sob = float(np.percentile(pts_sob, 95)) if len(pts_sob) > 0 else 0.0
                
                # Chroma
                roi_da = ret_lab[cy:cy+ch, cx:cx+cw, 1] - ref_lab[cy:cy+ch, cx:cx+cw, 1]
                roi_db = ret_lab[cy:cy+ch, cx:cx+cw, 2] - ref_lab[cy:cy+ch, cx:cx+cw, 2]
                roi_chroma = np.sqrt(roi_da**2 + roi_db**2)
                mean_chroma = float(np.mean(roi_chroma[c_m > 0])) if np.any(c_m > 0) else 0.0
                
                # Artwork overlap
                roi_art_cand = art_zone[cy:cy+ch, cx:cx+cw]
                art_overlap = float(np.sum((c_m > 0) & (roi_art_cand > 0))) / float(max(1, np.sum(c_m > 0)))
                
                # Gates
                solidity = float(area) / float(max(1, cw * ch))
                is_fissure = (min(cw, ch) <= 25) or (max(cw, ch) / max(1, min(cw, ch)) >= 1.8) or (solidity <= 0.22 and max(cw, ch) >= 30)
                is_crack = (area >= 18) and (max_sob >= 450.0 and (p95_sob >= 100.0 or min_dL <= -20.0)) and is_fissure
                
                # Line 703: is_chip definition
                is_chip_line703 = (25 <= area <= 500) and (min_dL <= -20.0 and p95_sob >= 120.0) and (y_norm <= 0.05) and (art_overlap < 0.30)
                
                # Line 706-711: is_extreme_vertical_boundary
                is_extreme_vert = (y_norm <= 0.045) or (y_norm >= 0.93)
                is_ribbon = False
                killed_by_ribbon = False
                if is_extreme_vert:
                    is_ribbon = (ch <= 20 and float(cw)/max(1, ch) >= 2.0) or (ch <= 10 and area <= 300) or area <= 80
                    if is_ribbon and not (is_crack and max_sob >= 450.0 and min_dL <= -35.0):
                        killed_by_ribbon = True
                
                # Line 735: is_stain
                is_solid_stain = (area >= 180) and (min(cw, ch) >= 12) and (solidity >= 0.22) and (mean_chroma >= 12.0)
                is_stain = is_solid_stain or (area >= 80 and mean_chroma >= 11.5 and art_overlap < 0.25 and solidity >= 0.15) or (area >= 35 and mean_chroma >= 15.0 and art_overlap < 0.20 and solidity >= 0.18)
                
                killed_by_no_category = not (is_stain or is_crack or is_chip_line703)
                
                intersecting_contours.append({
                    "bbox": [cx, cy, cw, ch],
                    "area": area,
                    "gt_coverage": round(cov, 4),
                    "y_norm": round(y_norm, 4),
                    "min_dL": round(min_dL, 2),
                    "p95_sob": round(p95_sob, 2),
                    "max_sob": round(max_sob, 2),
                    "art_overlap": round(art_overlap, 4),
                    "is_chip_line703": bool(is_chip_line703),
                    "is_extreme_vert": bool(is_extreme_vert),
                    "is_ribbon": bool(is_ribbon),
                    "killed_by_ribbon_line711": bool(killed_by_ribbon),
                    "is_crack": bool(is_crack),
                    "is_stain": bool(is_stain),
                    "killed_by_no_cat_line738": bool(killed_by_no_category)
                })
        
        # D. Final defects returned by pipeline intersecting GT
        final_intersecting = []
        for d in res.get("defects", []):
            dx, dy, dw, dh = d["bbox"]
            xi1 = max(gx, dx); yi1 = max(gy, dy)
            xi2 = min(gx+gw, dx+dw); yi2 = min(gy+gh, dy+dh)
            if xi2 > xi1 and yi2 > yi1:
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
                final_intersecting.append({
                    "bbox": d["bbox"],
                    "cat": d["category"],
                    "label": d["label"],
                    "cov": round(cov, 4)
                })
                
        case_report = {
            "id": cid,
            "sku": sku,
            "view": v,
            "gt_bbox": [gx, gy, gw, gh],
            "gt_area": gt_area,
            "desc": c["desc"],
            "stage2_mask_cov": round(mask_cov, 4),
            "stage4_dE_pre_max": round(float(roi_dE_pre.max()), 2),
            "stage4_dE_pre_mean": round(float(roi_dE_pre.mean()), 2),
            "stage4_px_ge_25": px_ge_25_pre,
            "stage5_dE_post_max": round(float(roi_dE_post.max()), 2),
            "stage5_dE_post_mean": round(float(roi_dE_post.mean()), 2),
            "stage5_px_ge_25": px_ge_25_post,
            "art_zone_pct": round(art_pct, 2),
            "intersecting_contours": intersecting_contours,
            "final_intersecting_defects": final_intersecting
        }
        audit_results.append(case_report)
        
        print(f"\n[{cid}] {sku} {v} - GT: {c['gt_bbox']} ({c['desc']})")
        print(f"  * Diện tích GT: {gt_area} px | Che phủ của valid_inspect_mask: {mask_cov*100:.1f}%")
        print(f"  * Vi sai thô (pre-penalty): max={roi_dE_pre.max():.2f}, mean={roi_dE_pre.mean():.2f}, px>=25: {px_ge_25_pre}")
        print(f"  * Vi sai sau phạt Artwork: max={roi_dE_post.max():.2f}, mean={roi_dE_post.mean():.2f}, px>=25: {px_ge_25_post} (Artwork phủ {art_pct:.1f}%)")
        print(f"  * Số contour sinh ra trong GT: {len(intersecting_contours)}")
        for idx, cnt_info in enumerate(intersecting_contours):
            print(f"    - Contour #{idx+1} {cnt_info['bbox']}: Area={cnt_info['area']}, Cov={cnt_info['gt_coverage']}, y_norm={cnt_info['y_norm']}")
            print(f"      min_dL={cnt_info['min_dL']}, p95_sob={cnt_info['p95_sob']}, art_overlap={cnt_info['art_overlap']}")
            print(f"      is_chip(Line 703)={cnt_info['is_chip_line703']}, is_ribbon={cnt_info['is_ribbon']}, KILLED_BY_RIBBON_711={cnt_info['killed_by_ribbon_line711']}")
            print(f"      is_crack={cnt_info['is_crack']}, is_stain={cnt_info['is_stain']}, KILLED_NO_CAT_738={cnt_info['killed_by_no_cat_line738']}")
        print(f"  * Final Pipeline Output trong GT: {final_intersecting}")
        
    out_path = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "chip_audit_5cases.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Đã lưu báo cáo kiểm toán 5 ca Chip vào: {out_path}")

if __name__ == "__main__":
    audit_all_chips()
