import os
import sys
import cv2
import numpy as np
import torch

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()
img_path = os.path.join(BASE_DIR, "uploads", "66379f44", "customer_front_processed.png")
prof_path = os.path.join(BASE_DIR, "data", "profiles", "B22_01_front_profile.pt")

ret_bgr = cv2.imread(img_path)
h_r, w_r = ret_bgr.shape[:2]
profile = torch.load(prof_path, map_location="cpu", weights_only=False)
ref_bgr = cv2.resize(profile["reference_bgr"], (w_r, h_r), interpolation=cv2.INTER_AREA)
ref_fg = cv2.resize(profile["fg_mask"], (w_r, h_r), interpolation=cv2.INTER_NEAREST)

ret_fg = pipe.extract_vase_mask(ret_bgr)
rx, ry, rw, rh = cv2.boundingRect(ref_fg)
cx, cy, cw, ch = cv2.boundingRect(ret_fg)
s_scale = max(0.80, min(1.20, (float(cw)/rw + float(ch)/rh)/2.0))
dx = float((cx + cw/2.0) - (rx + rw/2.0)*s_scale)
dy = float((cy + ch/2.0) - (ry + rh/2.0)*s_scale)
M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)

b, g, r = cv2.split(ret_bgr.astype(np.float32))
redness = r - np.maximum(b, g)
red_mask = (redness > 40) & (r > 80)

p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
common_vase = (ret_fg > 0) & (ref_fg_warped > 0)
for c in range(3):
    r_lab[..., c] -= (np.median(r_lab[common_vase, c]) - np.median(p_lab[common_vase, c]))

# Let's check direct dE without local search KxK!
dL_dir = r_lab[..., 0] - p_lab[..., 0]
da_dir = r_lab[..., 1] - p_lab[..., 1]
db_dir = r_lab[..., 2] - p_lab[..., 2]
dE_direct = np.sqrt(dL_dir**2 + da_dir**2 + db_dir**2)

# With local search K=7
pad = 3
p_padded = cv2.copyMakeBorder(p_lab, pad, pad, pad, pad, cv2.BORDER_REFLECT)
min_dE_k7 = np.full((h_r, w_r), 999.0, dtype=np.float32)
for dy in range(7):
    for dx in range(7):
        shifted = p_padded[dy:dy+h_r, dx:dx+w_r]
        dist = np.sqrt(np.sum((r_lab - shifted)**2, axis=-1))
        min_dE_k7 = np.minimum(min_dE_k7, dist)

print("=== Direct dE (no local search) on red thread ===")
print(f"Mean direct dE: {np.mean(dE_direct[red_mask]):.2f}, Min: {np.min(dE_direct[red_mask]):.2f}, Max: {np.max(dE_direct[red_mask]):.2f}")
print(f"Pixels with direct dE >= 25.0: {np.count_nonzero(dE_direct[red_mask] >= 25.0)}/588 ({np.count_nonzero(dE_direct[red_mask] >= 25.0)/588*100:.1f}%)")
print(f"Pixels with direct dE >= 15.0: {np.count_nonzero(dE_direct[red_mask] >= 15.0)}/588 ({np.count_nonzero(dE_direct[red_mask] >= 15.0)/588*100:.1f}%)")

print("\n=== Local search K=7 dE on red thread ===")
print(f"Mean K=7 dE: {np.mean(min_dE_k7[red_mask]):.2f}, Min: {np.min(min_dE_k7[red_mask]):.2f}, Max: {np.max(min_dE_k7[red_mask]):.2f}")
print(f"Pixels with K=7 dE >= 25.0: {np.count_nonzero(min_dE_k7[red_mask] >= 25.0)}/588 ({np.count_nonzero(min_dE_k7[red_mask] >= 25.0)/588*100:.1f}%)")
print(f"Pixels with K=7 dE >= 15.0: {np.count_nonzero(min_dE_k7[red_mask] >= 15.0)}/588 ({np.count_nonzero(min_dE_k7[red_mask] >= 15.0)/588*100:.1f}%)")
