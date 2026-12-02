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

def trace_chip2():
    print("=" * 80)
    print("TRUY VẾT CHI TIẾT CHIP-2 (B14 front, GT: [514, 60, 67, 166])")
    print("=" * 80)
    
    sku = "B14"
    v = "front"
    gx, gy, gw, gh = [514, 60, 67, 166]
    gt_area = gw * gh
    gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
    
    img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
    prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
    
    # Run inspection
    res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
    
    dE_post = pipe.last_debug_maps["min_dE_post"]
    valid_m = pipe.last_debug_maps["valid_inspect_mask"]
    
    # 1. Before MORPH_CLOSE
    confirmed_score = np.clip((dE_post - 25.0) / 25.0, 0.0, 1.0)
    confirmed_score[~valid_m] = 0.0
    binary_raw = (confirmed_score > 0.15).astype(np.uint8) * 255
    cnts_before, _ = cv2.findContours(binary_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 2. After MORPH_CLOSE
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary_closed = cv2.morphologyEx(binary_raw, cv2.MORPH_CLOSE, kernel)
    cnts_after, _ = cv2.findContours(binary_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print("\n--- 1. ĐỐI CHIẾU TRƯỚC VÀ SAU MORPH_CLOSE (7x7) TRONG GT BOX ---")
    roi_raw = binary_raw[gy:gy+gh, gx:gx+gw]
    roi_closed = binary_closed[gy:gy+gh, gx:gx+gw]
    print(f"  • Số pixel nhị phân trong GT trước MORPH_CLOSE: {np.count_nonzero(roi_raw)} px")
    print(f"  • Số pixel nhị phân trong GT sau MORPH_CLOSE:   {np.count_nonzero(roi_closed)} px (+{np.count_nonzero(roi_closed) - np.count_nonzero(roi_raw)} px)")
    
    print("\n  [Contours trước MORPH_CLOSE giao hoặc nằm trong GT]:")
    c_before_gt = []
    for c in cnts_before:
        bx, by, bw, bh = cv2.boundingRect(c)
        xi1, yi1 = max(gx, bx), max(gy, by)
        xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
        if xi2 > xi1 and yi2 > yi1:
            area = cv2.contourArea(c)
            c_before_gt.append((bx, by, bw, bh, area))
            print(f"    - BBox: [{bx}, {by}, {bw}, {bh}], Area: {area:.1f} px, y_range: [{by}, {by+bh}]")
            
    print(f"\n  [Contours sau MORPH_CLOSE giao hoặc nằm trong GT]:")
    c_after_gt = []
    for c in cnts_after:
        bx, by, bw, bh = cv2.boundingRect(c)
        xi1, yi1 = max(gx, bx), max(gy, by)
        xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
        if xi2 > xi1 and yi2 > yi1:
            area = cv2.contourArea(c)
            cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
            c_after_gt.append({"bbox": [bx, by, bw, bh], "area": area, "cov": cov, "cnt": c})
            print(f"    - BBox: [{bx}, {by}, {bw}, {bh}], Area: {area:.1f} px, Coverage: {cov:.4f}, y_range: [{by}, {by+bh}]")

    print("\n--- 2. TỌA ĐỘ VÀ KHOẢNG CÁCH (GAP) GIỮA CÁC PHÂN MẢNH SAU MORPH_CLOSE ---")
    # Sort by y coordinate ascending
    c_after_gt = sorted(c_after_gt, key=lambda x: x["bbox"][1])
    for i in range(len(c_after_gt)):
        b1 = c_after_gt[i]["bbox"]
        print(f"  Mảnh {i+1}: BBox = {b1}, Diện tích = {c_after_gt[i]['area']} px, y trong khoảng [{b1[1]}, {b1[1]+b1[3]}]")
        if i < len(c_after_gt) - 1:
            b2 = c_after_gt[i+1]["bbox"]
            # Gap in Y direction
            gap_y = b2[1] - (b1[1] + b1[3])
            # Min distance between bounding boxes
            dx = max(0, max(b1[0] - (b2[0] + b2[2]), b2[0] - (b1[0] + b1[3])))
            dy = max(0, gap_y)
            print(f"    ==> Khoảng cách dọc (Vertical Gap) tới Mảnh {i+2}: {gap_y} px (Khoảng cách Euclidean tối thiểu BBox: {np.sqrt(dx**2 + dy**2):.1f} px)")

    print("\n--- 3. QUÁ TRÌNH VÀ BẰNG CHỨNG PHÂN LOẠI CRACK / STAIN ---")
    # Check what defects the pipeline produced
    for d in res.get("defects", []):
        dx, dy, dw, dh = d["bbox"]
        xi1, yi1 = max(gx, dx), max(gy, dy)
        xi2, yi2 = min(gx+gw, dx+dw), min(gy+gh, dy+dh)
        if xi2 > xi1 and yi2 > yi1:
            cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
            print(f"\n  • Defect output: BBox={d['bbox']}, Cat='{d['category']}', Label='{d['label']}', Cov={cov:.4f}")
            # Find matching contour in candidate_audit
            for cand in res.get("candidate_audit", []):
                cb = cand["bbox"]
                if abs(cb[0] - dx) <= 2 and abs(cb[1] - dy) <= 2:
                    print(f"    - Bằng chứng trong candidate_audit:")
                    print(f"      + Đặc trưng vật lý: max_sob={cand['max_sob']:.1f}, min_dL={cand['min_dL']:.1f}, mean_chroma={cand['mean_chroma']:.1f}")
                    print(f"      + Cờ hình thái: is_crack={cand['is_crack']}, is_chip={cand['is_chip']}, is_stain={cand['is_stain']}")
                    print(f"      + Xác suất CD-MLP (Normal, Crack, Chip, Stain): {cand['probs']}")
                    print(f"      + Lớp do CD-MLP dự đoán: {cand['pred_class']} (1=Crack, 2=Chip, 3=Stain)")
                    print(f"      + Veto triggered: {cand['veto_triggered']}, Override eligible: {cand['override_eligible']}")

if __name__ == "__main__":
    trace_chip2()
