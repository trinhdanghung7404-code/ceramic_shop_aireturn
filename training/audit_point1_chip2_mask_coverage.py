import os
import sys
import json
import torch
import cv2
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id

pipe = ReferencePipeline()

def audit_chip2_coverage():
    print("=" * 80)
    print("KIỂM TOÁN 1: LÀM RÕ MÂU THUẪN CHIP-2 (COVERAGE vs CONTOUR AREA vs PIXEL INTERSECTION)")
    print("=" * 80)
    
    sku = "B14"
    v = "front"
    gx, gy, gw, gh = [514, 60, 67, 166]
    gt_bbox_area = gw * gh  # 11122 px
    gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
    
    img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
    prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
    res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
    
    dE_pre = pipe.last_debug_maps["min_dE_pre"]
    dE_post = pipe.last_debug_maps["min_dE_post"]
    valid_m = pipe.last_debug_maps["valid_inspect_mask"]
    
    # 1. Trạng thái TRƯỚC PHẠT (P=0)
    score_pre = np.clip((dE_pre - 25.0) / 25.0, 0.0, 1.0)
    score_pre[~valid_m] = 0.0
    bin_pre_raw = (score_pre > 0.15).astype(np.uint8) * 255
    kernel_7x7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bin_pre_closed = cv2.morphologyEx(bin_pre_raw, cv2.MORPH_CLOSE, kernel_7x7)
    cnts_pre, _ = cv2.findContours(bin_pre_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 2. Trạng thái SAU PHẠT (P=40 Baseline)
    score_post = np.clip((dE_post - 25.0) / 25.0, 0.0, 1.0)
    score_post[~valid_m] = 0.0
    bin_post_raw = (score_post > 0.15).astype(np.uint8) * 255
    bin_post_closed = cv2.morphologyEx(bin_post_raw, cv2.MORPH_CLOSE, kernel_7x7)
    cnts_post, _ = cv2.findContours(bin_post_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # GT Box mask
    gt_box_mask = np.zeros((1024, 1024), dtype=bool)
    gt_box_mask[gy:gy+gh, gx:gx+gw] = True
    
    print(f"\n[THÔNG SỐ GROUND TRUTH BBOX]:")
    print(f"  • Tọa độ: x={gx}, y={gy}, w={gw}, h={gh}")
    print(f"  • Diện tích hộp bao chữ nhật (BBox Area): {gw} x {gh} = {gt_bbox_area} px")
    print(f"  • Tâm hộp bao: ({gcx}, {gcy})")
    
    print("\n" + "-"*60)
    print("A. TRƯỚC ARTWORK PENALTY (P = 0):")
    print("-"*60)
    print(f"  • Số pixel nhị phân thô (score > 0.15) trong GT Box: {int(np.sum((bin_pre_raw > 0) & gt_box_mask))} px")
    print(f"  • Số pixel nhị phân sau MORPH_CLOSE (7x7) trong GT Box: {int(np.sum((bin_pre_closed > 0) & gt_box_mask))} px")
    
    cand_pre_gt = []
    for c in cnts_pre:
        bx, by, bw, bh = cv2.boundingRect(c)
        xi1, yi1 = max(gx, bx), max(gy, by)
        xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
        if xi2 > xi1 and yi2 > yi1:
            bbox_inter_area = (xi2 - xi1) * (yi2 - yi1)
            bbox_cov = bbox_inter_area / float(gt_bbox_area)
            c_area = float(cv2.contourArea(c))
            
            # Mask of this contour
            c_mask = np.zeros((1024, 1024), dtype=np.uint8)
            cv2.drawContours(c_mask, [c], -1, 255, -1)
            px_cnt = int(np.sum(c_mask > 0))
            px_inter = int(np.sum((c_mask > 0) & gt_box_mask))
            px_density = px_inter / float(gt_bbox_area)
            center_in = (bx <= gcx <= bx + bw) and (by <= gcy <= by + bh)
            
            cand_pre_gt.append({
                "bbox": [bx, by, bw, bh],
                "c_area": c_area,
                "px_cnt": px_cnt,
                "bbox_inter": bbox_inter_area,
                "bbox_cov": bbox_cov,
                "px_inter": px_inter,
                "px_density": px_density,
                "center_in": center_in
            })
            print(f"  Contour #{len(cand_pre_gt)}:")
            print(f"    - Bounding Box: [{bx}, {by}, {bw}, {bh}] (BBox Area = {bw*bh} px)")
            print(f"    - Diện tích hình học contourArea: {c_area} px | Số pixel thực trong mask contour: {px_cnt} px")
            print(f"    - Giao hộp bao (BBox Intersection): {bbox_inter_area} px")
            print(f"    - **Độ phủ hộp bao (BBox Coverage)**: {bbox_cov:.4f} ({bbox_cov*100:.2f}%)")
            print(f"    - **Số pixel mask contour giao thực tế với GT Box**: {px_inter} px")
            print(f"    - **Mật độ pixel thực tế trên GT Box (Pixel-wise Coverage)**: {px_inter} / {gt_bbox_area} = {px_density:.4f} ({px_density*100:.2f}%)")
            print(f"    - Tâm GT nằm trong BBox (Center-in-Box): {center_in}")

    print("\n" + "-"*60)
    print("B. SAU ARTWORK PENALTY (P = 40.0 - BASELINE HIỆN TẠI):")
    print("-"*60)
    print(f"  • Số pixel nhị phân thô trong GT Box: {int(np.sum((bin_post_raw > 0) & gt_box_mask))} px")
    print(f"  • Số pixel nhị phân sau MORPH_CLOSE trong GT Box: {int(np.sum((bin_post_closed > 0) & gt_box_mask))} px")
    
    cand_post_gt = []
    for c in cnts_post:
        bx, by, bw, bh = cv2.boundingRect(c)
        xi1, yi1 = max(gx, bx), max(gy, by)
        xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
        if xi2 > xi1 and yi2 > yi1:
            bbox_inter_area = (xi2 - xi1) * (yi2 - yi1)
            bbox_cov = bbox_inter_area / float(gt_bbox_area)
            c_area = float(cv2.contourArea(c))
            
            c_mask = np.zeros((1024, 1024), dtype=np.uint8)
            cv2.drawContours(c_mask, [c], -1, 255, -1)
            px_cnt = int(np.sum(c_mask > 0))
            px_inter = int(np.sum((c_mask > 0) & gt_box_mask))
            px_density = px_inter / float(gt_bbox_area)
            center_in = (bx <= gcx <= bx + bw) and (by <= gcy <= by + bh)
            
            cand_post_gt.append({
                "bbox": [bx, by, bw, bh],
                "c_area": c_area,
                "px_cnt": px_cnt,
                "bbox_inter": bbox_inter_area,
                "bbox_cov": bbox_cov,
                "px_inter": px_inter,
                "px_density": px_density,
                "center_in": center_in
            })
            print(f"  Phân mảnh #{len(cand_post_gt)}:")
            print(f"    - Bounding Box: [{bx}, {by}, {bw}, {bh}] (BBox Area = {bw*bh} px)")
            print(f"    - Diện tích contourArea: {c_area} px | Số pixel thực trong mask contour: {px_cnt} px")
            print(f"    - Giao hộp bao: {bbox_inter_area} px | BBox Coverage: {bbox_cov:.4f} ({bbox_cov*100:.2f}%)")
            print(f"    - Số pixel mask contour giao thực tế: {px_inter} px | Pixel-wise Coverage: {px_density:.4f} ({px_density*100:.2f}%)")
            print(f"    - Center-in-Box: {center_in}")

    print("\n" + "="*80)

if __name__ == "__main__":
    audit_chip2_coverage()
