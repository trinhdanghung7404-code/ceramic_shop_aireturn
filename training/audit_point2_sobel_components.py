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

def audit_sobel_components():
    print("=" * 80)
    print("KIỂM TOÁN 2: PHÂN TÍCH ĐỘ AN TOÀN VÀ PHÂN BỐ SOBEL CỦA TỪNG THÀNH PHẦN TẠI VÀNH MIỆNG")
    print("=" * 80)
    
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    meta_path = os.path.join(intact_dir, "intact_30_metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    intact_sobel_components = []
    
    for item in metadata:
        fname = item["filename"]
        sku = item["sku"]
        v = item["view"]
        
        img_p = os.path.join(intact_dir, fname)
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        
        prof = torch.load(os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt"), map_location="cpu", weights_only=False)
        ref_fg = prof["fg_mask"]
        
        # Load return image (standardized to 1024x1024)
        ret_raw = cv2.imread(img_p)
        if ret_raw.shape[0] != 1024 or ret_raw.shape[1] != 1024:
            ret_bgr = clean_rembg_image(img_p, target_size=1024)
        else:
            ret_bgr = ret_raw
            
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_mag = cv2.magnitude(gx, gy)
        
        # Rim mask (y_norm between 0.03 and 0.08)
        ys_all = np.where(ref_fg > 0)[0]
        y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
        h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else 1024.0
        
        h_r, w_r = ret_gray.shape[:2]
        y_indices = np.arange(h_r)[:, None]
        y_norm_grid = np.repeat(np.clip((y_indices - y_top) / h_vase, 0.0, 1.0), w_r, axis=1)
        
        ret_fg_curr = pipe.extract_vase_mask(ret_bgr)
        rim_mask = (ret_fg_curr > 0) & (y_norm_grid >= 0.03) & (y_norm_grid <= 0.08)
        
        # Connected components of Sobel in rim zone
        # We find components where Sobel is significant (> 200, > 350, > 500)
        sob_rim = np.where(rim_mask, sob_mag, 0.0)
        
        # Binary mask of high Sobel edges in rim zone
        bin_sob_high = (sob_rim >= 350.0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(bin_sob_high, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for c in cnts:
            area = cv2.contourArea(c)
            bx, by, bw, bh = cv2.boundingRect(c)
            c_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(c_mask, [c - np.array([bx, by])], -1, 255, -1)
            pts_sob = sob_mag[by:by+bh, bx:bx+bw][c_mask > 0]
            if len(pts_sob) > 0:
                s_max = float(np.max(pts_sob))
                s_p95 = float(np.percentile(pts_sob, 95))
                s_mean = float(np.mean(pts_sob))
                aspect = float(bw) / float(max(1, bh))
                intact_sobel_components.append({
                    "file": fname, "sku": sku, "view": v,
                    "bbox": [bx, by, bw, bh], "area": area, "aspect": round(aspect, 2),
                    "sob_max": round(s_max, 1), "sob_p95": round(s_p95, 1), "sob_mean": round(s_mean, 1)
                })

    print(f"Tổng số thành phần cạnh Sobel (>= 350.0) tìm thấy tại vành miệng trên 30 ảnh Intact: {len(intact_sobel_components)}")
    comp_ge_500 = [c for c in intact_sobel_components if c["sob_max"] >= 500.0]
    print(f"  • Số thành phần có Sobel_max >= 500.0: {len(comp_ge_500)}")
    print(f"  • Thống kê hình dạng của các thành phần Sobel >= 500 trên ảnh lành:")
    for c in comp_ge_500[:10]:
        print(f"    - {c['file']}: BBox={c['bbox']}, Area={c['area']} px, Aspect={c['aspect']}, Sobel_max={c['sob_max']}, p95={c['sob_p95']}")
        
    # Check Sobel of 5 Chip cases
    chip_cases = [
        {"id": "CHIP-1", "sku": "B14", "view": "front", "gt": [360, 95, 25, 22]},
        {"id": "CHIP-2", "sku": "B14", "view": "front", "gt": [514, 60, 67, 166]},
        {"id": "CHIP-3", "sku": "B21", "view": "front", "gt": [398, 80, 26, 30]},
        {"id": "CHIP-4", "sku": "B22", "view": "front", "gt": [375, 91, 21, 22]},
        {"id": "CHIP-5", "sku": "B22", "view": "left", "gt": [631, 95, 29, 20]}
    ]
    
    print("\n" + "-"*60)
    print("SO SÁNH VỚI 5 CA CHIP VÀ 4 CA CRACK:")
    print("-"*60)
    for c in chip_cases:
        gx, gy, gw, gh = c["gt"]
        img_p = os.path.join(BASE_DIR, "data", "test_cases", c["sku"], "case_b_defective", f"{c['view']}.png")
        ret_bgr = cv2.imread(img_p)
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        gx_sob = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_sob = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_mag = cv2.magnitude(gx_sob, gy_sob)
        roi_sob = sob_mag[gy:gy+gh, gx:gx+gw]
        print(f"  [{c['id']}] {c['sku']} {c['view']} (GT: {c['gt']}): Sobel_max = {roi_sob.max():.1f}, p95 = {np.percentile(roi_sob, 95):.1f}, mean = {roi_sob.mean():.1f}")
        
    crack_cases = [
        {"sku": "B1", "view": "front", "gt": [513, 59, 124, 199]},
        {"sku": "B5", "view": "front", "gt": [512, 60, 164, 193]},
        {"sku": "B21", "view": "front", "gt": [477, 63, 97, 186]},
        {"sku": "B22", "view": "front", "gt": [509, 60, 184, 187]}
    ]
    for c in crack_cases:
        gx, gy, gw, gh = c["gt"]
        img_p = os.path.join(BASE_DIR, "data", "test_cases", c["sku"], "case_b_defective", f"{c['view']}.png")
        ret_bgr = cv2.imread(img_p)
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        gx_sob = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_sob = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_mag = cv2.magnitude(gx_sob, gy_sob)
        # Check rim section only
        prof_id = resolve_profile_id(c["sku"], c["view"], pipe.profiles_dir)
        prof = torch.load(os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt"), map_location="cpu", weights_only=False)
        ys_all = np.where(prof["fg_mask"] > 0)[0]
        y_top = float(ys_all.min())
        h_vase = float(ys_all.max() - ys_all.min())
        y_norm_grid = np.repeat(np.clip((np.arange(1024)[:, None] - y_top) / h_vase, 0.0, 1.0), 1024, axis=1)
        
        gt_mask = np.zeros((1024, 1024), dtype=bool)
        gt_mask[gy:gy+gh, gx:gx+gw] = True
        rim_crack_mask = gt_mask & (y_norm_grid >= 0.03) & (y_norm_grid <= 0.08)
        roi_sob = sob_mag[rim_crack_mask]
        print(f"  [CRACK {c['sku']} {c['view']}] Tại vành miệng: Sobel_max = {roi_sob.max():.1f}, p95 = {np.percentile(roi_sob, 95):.1f}, mean = {roi_sob.mean():.1f}")

if __name__ == "__main__":
    audit_sobel_components()
