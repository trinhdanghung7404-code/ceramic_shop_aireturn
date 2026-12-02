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
from core.preprocessor import clean_rembg_image

pipe = ReferencePipeline()

def verify_artwork_penalty_numbers():
    print("=" * 80)
    print("XÁC MINH CHÍNH XÁC SỐ LIỆU ARTWORK PENALTY CHO CHIP-1 VÀ CHIP-4")
    print("=" * 80)
    
    cases = [
        {"id": "CHIP-1", "sku": "B14", "view": "front", "gt": [360, 95, 25, 22]},
        {"id": "CHIP-4", "sku": "B22", "view": "front", "gt": [375, 91, 21, 22]}
    ]
    
    for c in cases:
        cid = c["id"]
        sku = c["sku"]
        v = c["view"]
        gx, gy, gw, gh = c["gt"]
        gt_area = gw * gh
        
        img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        
        # Run pipeline
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
        
        # Extract maps directly from pipe.last_debug_maps
        dE_pre = pipe.last_debug_maps["min_dE_pre"]
        dE_post = pipe.last_debug_maps["min_dE_post"]
        art_zone = pipe.last_debug_maps["artwork_zone"]
        valid_m = pipe.last_debug_maps["valid_inspect_mask"]
        
        # Extract GT slices
        roi_pre = dE_pre[gy:gy+gh, gx:gx+gw]
        roi_post = dE_post[gy:gy+gh, gx:gx+gw]
        roi_art = art_zone[gy:gy+gh, gx:gx+gw]
        roi_valid = valid_m[gy:gy+gh, gx:gx+gw]
        
        # Masks within GT
        art_mask = roi_art > 0
        non_art_mask = ~art_mask
        
        # Calculate precise pixel statistics
        total_px = gt_area
        valid_px = int(np.sum(roi_valid))
        art_px = int(np.sum(art_mask))
        non_art_px = int(np.sum(non_art_mask))
        
        print(f"\n--- {cid} ({sku} {v}) - GT: {c['gt']} (Diện tích: {gt_area} px) ---")
        print(f"  • Vùng hợp lệ (valid_inspect_mask): {valid_px}/{total_px} ({valid_px/total_px*100:.2f}%)")
        print(f"  • Phủ bởi Artwork Zone: {art_px}/{total_px} ({art_px/total_px*100:.2f}%)")
        print(f"  • Nằm NGOÀI Artwork Zone: {non_art_px}/{total_px} ({non_art_px/total_px*100:.2f}%)")
        
        print("\n  [TRƯỚC PHẠT - min_dE_pre]:")
        print(f"    - Toàn bộ GT: max = {roi_pre.max():.2f}, mean = {roi_pre.mean():.2f}, px >= 25.0: {int(np.sum(roi_pre >= 25.0))}")
        if art_px > 0:
            print(f"    - Trong Artwork Zone ({art_px} px): max = {roi_pre[art_mask].max():.2f}, mean = {roi_pre[art_mask].mean():.2f}, px >= 25.0: {int(np.sum(roi_pre[art_mask] >= 25.0))}")
        if non_art_px > 0:
            print(f"    - Ngoài Artwork Zone ({non_art_px} px): max = {roi_pre[non_art_mask].max():.2f}, mean = {roi_pre[non_art_mask].mean():.2f}, px >= 25.0: {int(np.sum(roi_pre[non_art_mask] >= 25.0))}")
            
        print("\n  [SAU PHẠT P=40 - min_dE_post]:")
        print(f"    - Toàn bộ GT: max = {roi_post.max():.2f}, mean = {roi_post.mean():.2f}, px >= 25.0: {int(np.sum(roi_post >= 25.0))}")
        if art_px > 0:
            print(f"    - Trong Artwork Zone ({art_px} px): max = {roi_post[art_mask].max():.2f}, mean = {roi_post[art_mask].mean():.2f}, px >= 25.0: {int(np.sum(roi_post[art_mask] >= 25.0))}")
        if non_art_px > 0:
            print(f"    - Ngoài Artwork Zone ({non_art_px} px): max = {roi_post[non_art_mask].max():.2f}, mean = {roi_post[non_art_mask].mean():.2f}, px >= 25.0: {int(np.sum(roi_post[non_art_mask] >= 25.0))}")

        # Check binary defects mask
        confirmed_score = np.clip((roi_post - 25.0) / 25.0, 0.0, 1.0)
        confirmed_score[~roi_valid] = 0.0
        bin_raw_gt = confirmed_score > 0.15
        print(f"\n  [PIXEL NHỊ PHÂN THỰC TẾ TRONG GT (score > 0.15, tức dE > 28.75 & valid_mask)]:")
        print(f"    - Số pixel nhị phân thô trong GT: {int(np.sum(bin_raw_gt))}")
        print(f"      + Nằm trong Artwork Zone: {int(np.sum(bin_raw_gt & art_mask))}")
        print(f"      + Nằm ngoài Artwork Zone: {int(np.sum(bin_raw_gt & non_art_mask))}")

if __name__ == "__main__":
    verify_artwork_penalty_numbers()
