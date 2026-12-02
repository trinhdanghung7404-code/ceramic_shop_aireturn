import os
import sys
import cv2
import numpy as np
import json

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.preprocessor import clean_rembg_image

def get_clean_rembg_transform_info(img_path, target_size=1024):
    """
    Runs clean_rembg_image and records the EXACT transformation parameters:
    (x_min, y_min, x_max, y_max, scale, x_off, y_off, target_size).
    """
    raw_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    raw_h, raw_w = raw_img.shape[:2]

    # Replicate clean_rembg_image internal steps to capture exact math
    # 1. Alpha or BGR
    if len(raw_img.shape) == 3 and raw_img.shape[2] == 4:
        alpha = raw_img[:, :, 3]
        mask = (alpha > 128).astype(np.uint8) * 255
    else:
        # Check if clean_rembg_image return_mask gives it
        _, mask = clean_rembg_image(img_path, target_size=target_size, return_mask=True)

    # 2. Bounding rect of mask
    bx, by, bw, bh = cv2.boundingRect(mask)
    margin = 15
    y_min = max(0, by - margin)
    x_min = max(0, bx - margin)
    y_max = min(raw_h, by + bh + margin)
    x_max = min(raw_w, bx + bw + margin)
    
    h_crop = y_max - y_min
    w_crop = x_max - x_min
    
    # 3. Scale and padding
    padding = 48
    scale = min((target_size - 2 * padding) / float(h_crop), (target_size - 2 * padding) / float(w_crop))
    nh = int(h_crop * scale)
    nw = int(w_crop * scale)
    
    y_off = (target_size - nh) // 2
    x_off = (target_size - nw) // 2
    
    return {
        "raw_size": (raw_w, raw_h),
        "crop_box": (x_min, y_min, x_max, y_max),
        "crop_size": (w_crop, h_crop),
        "scale": scale,
        "new_size": (nw, nh),
        "canvas_offset": (x_off, y_off),
        "target_size": target_size
    }

def raw_to_canvas(x_raw, y_raw, t_info):
    x_min, y_min, _, _ = t_info["crop_box"]
    scale = t_info["scale"]
    x_off, y_off = t_info["canvas_offset"]
    
    x_canv = x_off + (x_raw - x_min) * scale
    y_canv = y_off + (y_raw - y_min) * scale
    return x_canv, y_canv

def canvas_to_raw(x_canv, y_canv, t_info):
    x_min, y_min, _, _ = t_info["crop_box"]
    scale = t_info["scale"]
    x_off, y_off = t_info["canvas_offset"]
    
    x_raw = x_min + (x_canv - x_off) / scale
    y_raw = y_min + (y_canv - y_off) / scale
    return x_raw, y_raw

# Test on B1_01_front_chip_00 (Rim)
img_p = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png"
gt_box = [358, 5, 44, 34] # [gx, gy, gw, gh]
info = get_clean_rembg_transform_info(img_p)

print("=== TRANSFORMATION INFO FOR B1_01_front_chip_00 ===")
print(json.dumps(info, indent=2))

gx, gy, gw, gh = gt_box
gcx_raw = gx + gw / 2.0
gcy_raw = gy + gh / 2.0

gcx_canv, gcy_canv = raw_to_canvas(gcx_raw, gcy_raw, info)
print(f"GT Center in RAW: ({gcx_raw}, {gcy_raw})")
print(f"GT Center mapped to CANVAS: ({gcx_canv:.2f}, {gcy_canv:.2f})")

# Invert back
rec_x, rec_y = canvas_to_raw(gcx_canv, gcy_canv, info)
print(f"Inverted back to RAW: ({rec_x:.2f}, {rec_y:.2f}) -> Error = {abs(rec_x - gcx_raw):.4f}, {abs(rec_y - gcy_raw):.4f}")
