import os
import sys
import cv2
import numpy as np

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
sys.path.insert(0, BASE_DIR)

from core.preprocessor import clean_rembg_image

def get_transform_info(raw_img_or_path, target_size=1024):
    if isinstance(raw_img_or_path, str):
        raw_img = cv2.imread(raw_img_or_path, cv2.IMREAD_UNCHANGED)
    else:
        raw_img = raw_img_or_path
        
    raw_h, raw_w = raw_img.shape[:2]
    
    if len(raw_img.shape) == 3 and raw_img.shape[2] == 4:
        alpha = raw_img[:, :, 3]
        mask = (alpha > 128).astype(np.uint8) * 255
    else:
        # Fallback mask from preprocessor
        _, mask = clean_rembg_image(raw_img_or_path, target_size=target_size, return_mask=True)

    bx, by, bw, bh = cv2.boundingRect(mask)
    if bw > 20 and bh > 20:
        margin = 15
        y_min = max(0, by - margin)
        x_min = max(0, bx - margin)
        y_max = min(raw_h, by + bh + margin)
        x_max = min(raw_w, bx + bw + margin)
    else:
        x_min, y_min, x_max, y_max = 0, 0, raw_w, raw_h
        
    h_crop = y_max - y_min
    w_crop = x_max - x_min
    
    padding = 48
    scale = min((target_size - 2 * padding) / float(h_crop), (target_size - 2 * padding) / float(w_crop))
    nh = int(h_crop * scale)
    nw = int(w_crop * scale)
    
    y_off = (target_size - nh) // 2
    x_off = (target_size - nw) // 2
    
    return {
        "crop_box": (x_min, y_min, x_max, y_max),
        "scale": scale,
        "canvas_offset": (x_off, y_off),
        "raw_size": (raw_w, raw_h)
    }

def canvas_to_raw(x_canv, y_canv, w_canv, h_canv, t_info):
    x_min, y_min, _, _ = t_info["crop_box"]
    scale = t_info["scale"]
    x_off, y_off = t_info["canvas_offset"]
    raw_w, raw_h = t_info["raw_size"]
    
    rx = int(round(x_min + (x_canv - x_off) / scale))
    ry = int(round(y_min + (y_canv - y_off) / scale))
    rw = int(round(w_canv / scale))
    rh = int(round(h_canv / scale))
    
    rx = max(0, min(raw_w - 1, rx))
    ry = max(0, min(raw_h - 1, ry))
    rw = max(1, min(raw_w - rx, rw))
    rh = max(1, min(raw_h - ry, rh))
    return [rx, ry, rw, rh]

def raw_to_canvas(rx, ry, rw, rh, t_info):
    x_min, y_min, _, _ = t_info["crop_box"]
    scale = t_info["scale"]
    x_off, y_off = t_info["canvas_offset"]
    
    cx = x_off + (rx - x_min) * scale
    cy = y_off + (ry - y_min) * scale
    cw = rw * scale
    ch = rh * scale
    return [cx, cy, cw, ch]

test_cases = [
    ("B1 Rim Chip", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png", [358, 5, 44, 34]),
    ("B1 Base Chip", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_02_back_chip_01.png", [58, 784, 33, 40]),
    ("B10 Base Chip", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_01.png", [442, 779, 40, 40]),
    ("B1 Crack", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png", [311, 4, 54, 181]),
    ("B1 Stain", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png", [266, 680, 52, 60]),
]

print("=== CHECKING EXACT FORWARD AND INVERSE ROUNDTRIP ===")
for name, p, gt in test_cases:
    t_info = get_transform_info(p)
    canv_box = raw_to_canvas(gt[0], gt[1], gt[2], gt[3], t_info)
    recon = canvas_to_raw(canv_box[0], canv_box[1], canv_box[2], canv_box[3], t_info)
    err = [abs(recon[i] - gt[i]) for i in range(4)]
    print(f"[{name}] GT: {gt} -> Canvas: {[round(c, 1) for c in canv_box]} -> Recon: {recon} (Max Error: {max(err)}px)")
