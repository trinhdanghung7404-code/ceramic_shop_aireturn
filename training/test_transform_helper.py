import cv2
import numpy as np

def compute_canvas_transform(raw_bgr, target_size=1024):
    raw_h, raw_w = raw_bgr.shape[:2]
    
    # 1. Mask from raw image (corner background or alpha)
    if len(raw_bgr.shape) == 3 and raw_bgr.shape[2] == 4:
        mask = (raw_bgr[:, :, 3] > 128).astype(np.uint8) * 255
    else:
        corner_bgr = np.median(raw_bgr[:25, :25], axis=(0, 1)).astype(np.uint8)
        diff_map = cv2.absdiff(raw_bgr, corner_bgr)
        gray_diff = cv2.cvtColor(diff_map, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_diff, 20, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        mask_clean = np.zeros_like(mask)
        cv2.drawContours(mask_clean, [c], -1, 255, -1)
        mask = mask_clean
        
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
        "x_min": x_min, "y_min": y_min,
        "scale": scale,
        "x_off": x_off, "y_off": y_off,
        "h_crop": h_crop, "w_crop": w_crop
    }

# Test on B1_01_front_chip_00
bgr = cv2.imread(r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png")
t = compute_canvas_transform(bgr)
print("Computed transform:", t)
