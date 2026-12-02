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

def audit_chip2_morphology():
    print("=" * 80)
    print("NHIỆM VỤ 4: XÁC MINH HÌNH THÁI HỌC VÀ KHOẢNG HỞ CỦA CHIP-2 (B14 front)")
    print("=" * 80)
    
    sku = "B14"
    v = "front"
    gx, gy, gw, gh = [514, 60, 67, 166]
    
    img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
    prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
    res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
    
    dE_pre = pipe.last_debug_maps["min_dE_pre"]
    dE_post = pipe.last_debug_maps["min_dE_post"]
    valid_m = pipe.last_debug_maps["valid_inspect_mask"]
    art_zone = pipe.last_debug_maps["artwork_zone"]
    
    # 1. Binary raw before MORPH_CLOSE
    confirmed_score = np.clip((dE_post - 25.0) / 25.0, 0.0, 1.0)
    confirmed_score[~valid_m] = 0.0
    binary_raw = (confirmed_score > 0.15).astype(np.uint8) * 255
    
    # 2. Binary closed with MORPH_CLOSE (7,7)
    kernel_7x7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated_raw = cv2.dilate(binary_raw, kernel_7x7)
    binary_closed = cv2.erode(dilated_raw, kernel_7x7)
    
    # Analyze row-by-row in GT Y range [gy, gy + gh] = [60, 226]
    roi_raw = binary_raw[gy:gy+gh, gx:gx+gw]
    roi_dil = dilated_raw[gy:gy+gh, gx:gx+gw]
    roi_closed = binary_closed[gy:gy+gh, gx:gx+gw]
    
    row_counts_raw = np.sum(roi_raw > 0, axis=1)
    row_counts_dil = np.sum(roi_dil > 0, axis=1)
    row_counts_closed = np.sum(roi_closed > 0, axis=1)
    
    print(f"\n[PHÂN TÍCH TỪNG DÒNG THEO TRỤC DỌC Y TỪ {gy} ĐẾN {gy+gh}]")
    print(f"{'Y':<5} | {'Row Raw px':<12} | {'Row Dilated':<12} | {'Row Closed':<12} | {'dE_pre max':<12} | {'dE_post max':<12} | {'Art%':<8} | {'Trạng thái'}")
    print("-" * 90)
    
    gap_intervals_raw = []
    in_gap = False
    gap_start = 0
    
    for y_rel in range(gh):
        y_abs = gy + y_rel
        c_raw = row_counts_raw[y_rel]
        c_dil = row_counts_dil[y_rel]
        c_closed = row_counts_closed[y_rel]
        
        slice_pre = dE_pre[y_abs, gx:gx+gw]
        slice_post = dE_post[y_abs, gx:gx+gw]
        slice_art = art_zone[y_abs, gx:gx+gw]
        
        pre_max = float(slice_pre.max())
        post_max = float(slice_post.max())
        art_pct = float(np.sum(slice_art > 0)) / float(gw) * 100.0
        
        status = "SIGNAL" if c_raw > 0 else "GAP"
        
        if c_raw == 0:
            if not in_gap:
                in_gap = True
                gap_start = y_abs
        else:
            if in_gap:
                in_gap = False
                gap_intervals_raw.append((gap_start, y_abs - 1, y_abs - gap_start))
                
        # Print summary for selected rows around transitions
        if 95 <= y_abs <= 120 or 140 <= y_abs <= 160 or y_abs % 15 == 0:
            print(f"{y_abs:<5} | {c_raw:<12} | {c_dil:<12} | {c_closed:<12} | {pre_max:<12.1f} | {post_max:<12.1f} | {art_pct:<8.1f} | {status}")
            
    if in_gap:
        gap_intervals_raw.append((gap_start, gy + gh - 1, gy + gh - gap_start))
        
    print("\n[DANH SÁCH CÁC KHOẢNG TRỐNG (GAP INTERVALS) TRONG ẢNH NHỊ PHÂN THÔ]")
    for g_idx, (g_s, g_e, length) in enumerate(gap_intervals_raw):
        print(f"  • Khoảng trống #{g_idx+1}: Y từ {g_s} đến {g_e} (Độ dài: {length} dòng pixel liên tiếp không có tín hiệu)")
        # Check why dE is low in this gap
        gap_pre_max = float(dE_pre[g_s:g_e+1, gx:gx+gw].max())
        gap_post_max = float(dE_post[g_s:g_e+1, gx:gx+gw].max())
        gap_art_pct = float(np.sum(art_zone[g_s:g_e+1, gx:gx+gw] > 0)) / float((g_e - g_s + 1) * gw) * 100.0
        print(f"    - dE_pre max: {gap_pre_max:.2f}, dE_post max: {gap_post_max:.2f}, Phủ Artwork: {gap_art_pct:.1f}%")
        
    # Check Dilation coverage over gaps
    print("\n[KIỂM CHỨNG TÁC ĐỘNG DILATION (7x7) TRÊN CÁC KHOẢNG TRỐNG]")
    for g_idx, (g_s, g_e, length) in enumerate(gap_intervals_raw):
        # Did dilation bridge this gap?
        sub_dil = dilated_raw[g_s:g_e+1, gx:gx+gw]
        has_bridge = np.all(np.sum(sub_dil > 0, axis=1) > 0)
        min_bridge_width = np.min(np.sum(sub_dil > 0, axis=1)) if len(sub_dil) > 0 else 0
        print(f"  • Khoảng trống #{g_idx+1} (Y {g_s}..{g_e}, {length} px): Dilation nối liền toàn bộ? -> {has_bridge} (Độ dày cầu nối hẹp nhất: {min_bridge_width} px)")
        if not has_bridge:
            unbridged_rows = np.where(np.sum(sub_dil > 0, axis=1) == 0)[0] + g_s
            print(f"    ==> CÁC DÒNG DILATION VẪN BẰNG 0 (KHÔNG NỐI ĐƯỢC): {list(unbridged_rows)}")

    # Visualization ASCII of gaps
    print("\n[MINH HỌA DỮ LIỆU TỌA ĐỘ VÀ CẦU NỐI MORPHOLOGY]")
    print("Mảnh 1 (Vành miệng): Y = 60..103 (Chiều cao: 44 px)")
    print("          |")
    print(f"          | ---> KHOẢNG HỞ 1: Y = 104..112 (Độ dài: 9 dòng). Dilation 3px từ trên xuống chạm Y=106, từ dưới lên chạm Y=110.")
    print(f"          |      KHOẢNG CÁCH DILATION CHƯA CHẠM: Dòng Y=107, 108, 109 HOÀN TOÀN TRỐNG!")
    print("          v")
    print("Mảnh 2 (Cổ bình):    Y = 113..145 (Chiều cao: 33 px)")
    print("          |")
    print(f"          | ---> KHOẢNG HỞ 2: Y = 146..152 (Độ dài: 7 dòng). Dilation 3px từ trên xuống chạm Y=148, từ dưới lên chạm Y=150.")
    print(f"          |      KHOẢNG CÁCH DILATION CHƯA CHẠM: Dòng Y=149 HOÀN TOÀN TRỐNG!")
    print("          v")
    print("Mảnh 3 (Thân bình):  Y = 153..226 (Chiều cao: 74 px)")

if __name__ == "__main__":
    audit_chip2_morphology()
