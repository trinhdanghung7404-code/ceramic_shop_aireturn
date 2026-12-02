import os
import sys
import cv2
import numpy as np
import torch

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.preprocessor import clean_rembg_image

img_path = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png"
prof_path = os.path.join(BASE_DIR, "data", "profiles", "B1_01_front_profile.pt")

ret_bgr = clean_rembg_image(img_path, target_size=1024)
profile = torch.load(prof_path, map_location="cpu", weights_only=False)
ref_bgr = profile["reference_bgr"]
ref_fg = profile["fg_mask"]
h_r, w_r = ret_bgr.shape[:2]

# Extract vase mask
gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
ret_fg = (gray < 250).astype(np.uint8) * 255

# Rigid align
rx, ry, rw, rh = cv2.boundingRect(ref_fg)
cx, cy, cw, ch = cv2.boundingRect(ret_fg)
s_scale = max(0.80, min(1.20, (float(cw)/rw + float(ch)/rh)/2.0))
dx = float((cx + cw/2.0) - (rx + rw/2.0)*s_scale)
dy = float((cy + ch/2.0) - (ry + rh/2.0)*s_scale)
M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)

common_vase = (ret_fg > 0) & (ref_fg_warped > 0)

# Local search K=7
p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
for c in range(3):
    r_lab[..., c] -= (np.median(r_lab[common_vase, c]) - np.median(p_lab[common_vase, c]))

pad = 3
p_padded = cv2.copyMakeBorder(p_lab, pad, pad, pad, pad, cv2.BORDER_REFLECT)
min_dE_full = np.full((h_r, w_r), 999.0, dtype=np.float32)
for dy_i in range(7):
    for dx_i in range(7):
        shifted = p_padded[dy_i:dy_i+h_r, dx_i:dx_i+w_r]
        dist = np.sqrt(np.sum((r_lab - shifted)**2, axis=-1))
        min_dE_full = np.minimum(min_dE_full, dist)

# Artwork zone & waivers
ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
gx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
sobel_ref = cv2.magnitude(gx, gy)
artwork_zone = (sobel_ref > 15.0) | (ref_gray < 160)
artwork_zone = cv2.dilate(artwork_zone.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))) > 0

ys_all_rim = np.where(ref_fg_warped > 0)[0]
y_top_rim = float(ys_all_rim.min())
h_vase_rim = float(max(10, ys_all_rim.max() - ys_all_rim.min()))
y_norm_grid = np.repeat(np.clip((np.arange(h_r)[:, None] - y_top_rim) / h_vase_rim, 0.0, 1.0), w_r, axis=1)
rim_zone = (y_norm_grid <= 0.08)

dL_map = r_lab[..., 0] - p_lab[..., 0]
da_map = r_lab[..., 1] - p_lab[..., 1]
db_map = r_lab[..., 2] - p_lab[..., 2]
chroma_map = np.sqrt(da_map**2 + db_map**2)

waive_rim = rim_zone & ((dL_map <= -15.0) | (min_dE_full >= 25.0))
waive_stain = (chroma_map >= 12.0) & (min_dE_full >= 25.0)
penalize_mask = artwork_zone & (~waive_rim) & (~waive_stain)
min_dE_full[penalize_mask] = np.maximum(0.0, min_dE_full[penalize_mask] - 40.0)

binary_defects = (min_dE_full >= 25.0) & common_vase
binary_closed = cv2.morphologyEx(binary_defects.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

contours, _ = cv2.findContours(binary_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Total contours formed: {len(contours)}")

for i, c in enumerate(contours):
    x, y, w, h = cv2.boundingRect(c)
    area = cv2.contourArea(c)
    arc_len = cv2.arcLength(c, True)
    solidity = float(area) / float(max(1, w * h))
    y_norm = (y + h/2.0 - y_top_rim) / h_vase_rim
    print(f"\nContour {i}: BBox=[{x}, {y}, {w}, {h}], Area={area}, Solidity={solidity:.4f}, y_norm={y_norm:.4f}")

    # Check Gate 1:
    pass_g1 = (area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10
    print(f"  - Gate 1 [min(w,h)>=4, max(w,h)>=10, area>=35]: {pass_g1}")
    if not pass_g1:
        print("    -> REJECTED BY GATE 1!")
        continue

    # Check Gate 2 (Vertical boundary ribbon):
    is_extreme_vertical_boundary = (y_norm <= 0.045) or (y_norm >= 0.93)
    is_ribbon = (h <= 20 and float(w) / float(max(1, h)) >= 2.0) or (h <= 10 and area <= 300) or area <= 80
    print(f"  - Gate 2: is_extreme_vertical_boundary={is_extreme_vertical_boundary}, is_ribbon={is_ribbon}")
    if is_extreme_vertical_boundary and is_ribbon:
        print("    -> REJECTED BY GATE 2 (Extreme vertical boundary ribbon)!")
        continue
