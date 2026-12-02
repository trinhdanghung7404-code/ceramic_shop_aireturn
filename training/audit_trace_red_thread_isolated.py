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
ref_bgr = profile["reference_bgr"]
ref_fg = profile["fg_mask"]

if ref_bgr.shape[:2] != (h_r, w_r):
    ref_bgr = cv2.resize(ref_bgr, (w_r, h_r), interpolation=cv2.INTER_AREA)
if ref_fg.shape[:2] != (h_r, w_r):
    ref_fg = cv2.resize(ref_fg, (w_r, h_r), interpolation=cv2.INTER_NEAREST)

ret_fg = pipe.extract_vase_mask(ret_bgr)

# Matcher fallback
rx, ry, rw, rh = cv2.boundingRect(ref_fg)
cx, cy, cw, ch = cv2.boundingRect(ret_fg)
s_scale_y = float(ch) / float(max(10, rh))
s_scale_x = float(cw) / float(max(10, rw))
s_scale = max(0.80, min(1.20, (s_scale_x + s_scale_y) / 2.0))
dx = float((cx + cw / 2.0) - (rx + rw / 2.0) * s_scale)
dy = float((cy + ch / 2.0) - (ry + rh / 2.0) * s_scale)
M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)

common_vase = (ret_fg > 0) & (ref_fg_warped > 0)

# Red thread ground truth
b, g, r = cv2.split(ret_bgr.astype(np.float32))
redness = r - np.maximum(b, g)
red_mask = (redness > 40) & (r > 80)
n_red = np.count_nonzero(red_mask)

# LAB delta
p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

off_L = np.median(r_lab[common_vase, 0]) - np.median(p_lab[common_vase, 0])
off_a = np.median(r_lab[common_vase, 1]) - np.median(p_lab[common_vase, 1])
off_b = np.median(r_lab[common_vase, 2]) - np.median(p_lab[common_vase, 2])
r_lab[..., 0] -= off_L
r_lab[..., 1] -= off_a
r_lab[..., 2] -= off_b

k_size = 7
pad = k_size // 2
p_padded = cv2.copyMakeBorder(p_lab, pad, pad, pad, pad, cv2.BORDER_REFLECT)
min_dE_full = np.full((h_r, w_r), 999.0, dtype=np.float32)

for dy in range(k_size):
    for dx in range(k_size):
        shifted = p_padded[dy:dy+h_r, dx:dx+w_r]
        dL = r_lab[..., 0] - shifted[..., 0]
        da = r_lab[..., 1] - shifted[..., 1]
        db = r_lab[..., 2] - shifted[..., 2]
        dist = np.sqrt(dL**2 + da**2 + db**2)
        min_dE_full = np.minimum(min_dE_full, dist)

# Artwork zone
ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
gx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
sobel_ref = cv2.magnitude(gx, gy)

artwork_zone = (sobel_ref > 15.0) | (ref_gray < 160)
artwork_zone = cv2.dilate(artwork_zone.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))) > 0

# Check red pixels
in_art = np.count_nonzero(red_mask & artwork_zone)
print(f"Total red pixels: {n_red}")
print(f"Red pixels inside artwork_zone: {in_art} ({in_art/n_red*100:.1f}%)")

# Check chroma of red thread
dL_direct = r_lab[..., 0] - p_lab[..., 0]
da_direct = r_lab[..., 1] - p_lab[..., 1]
db_direct = r_lab[..., 2] - p_lab[..., 2]
chroma_map = np.sqrt(da_direct**2 + db_direct**2)

print(f"Chroma on red thread: mean={np.mean(chroma_map[red_mask]):.2f}, min={np.min(chroma_map[red_mask]):.2f}, max={np.max(chroma_map[red_mask]):.2f}")
print(f"Red pixels with chroma >= 12.0: {np.count_nonzero(chroma_map[red_mask] >= 12.0)}/{n_red}")
print(f"Red pixels with min_dE >= 25.0: {np.count_nonzero(min_dE_full[red_mask] >= 25.0)}/{n_red}")

# Waiver check
waive_stain = (chroma_map >= 12.0) & (min_dE_full >= 25.0)
print(f"Red pixels waived by waive_stain: {np.count_nonzero(red_mask & waive_stain)}/{n_red}")

penalize_mask = artwork_zone & (~waive_stain)
dE_penalized = min_dE_full.copy()
dE_penalized[penalize_mask] = np.maximum(0.0, dE_penalized[penalize_mask] - 40.0)

print(f"Red pixels with dE_penalized >= 25.0: {np.count_nonzero(dE_penalized[red_mask] >= 25.0)}/{n_red}")

binary_defects = (dE_penalized >= 25.0) & common_vase
binary_closed = cv2.morphologyEx(binary_defects.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

print(f"Red pixels in binary_closed: {np.count_nonzero(binary_closed[red_mask])}/{n_red}")

# Inspect contours and gates
contours, _ = cv2.findContours(binary_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"\nEvaluating contours overlapping with red thread:")
for i, c in enumerate(contours):
    c_mask = np.zeros(binary_closed.shape, dtype=np.uint8)
    cv2.drawContours(c_mask, [c], -1, 1, -1)
    overlap = np.count_nonzero(c_mask & red_mask)
    if overlap > 5:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        arc_len = cv2.arcLength(c, True)
        solidity = area / max(1, w * h)
        print(f"\nContour {i}: BBox=[{x}, {y}, {w}, {h}], Area={area}, ArcLen={arc_len:.1f}, Solidity={solidity:.4f}, RedOverlap={overlap}/{n_red}")
        
        # Test each gate sequentially:
        pass_g1 = (area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10
        print(f"  - Gate 1 [min(w,h)>=4, max(w,h)>=10, area>=35]: {pass_g1}")
        if not pass_g1:
            print(f"    -> FAILED GATE 1! min(w,h)={min(w,h)}, area={area}")
            continue
            
        # Check Gate 7 (Monochrome body aliasing)
        roi_chroma = chroma_map[y:y+h, x:x+w][c_mask[y:y+h, x:x+w] > 0]
        mean_c = np.mean(roi_chroma)
        print(f"  - Mean chroma: {mean_c:.2f}")
        
        # Check Gate 8 (Stain conditions)
        is_solid_stain = (area >= 180) and (min(w, h) >= 12) and (solidity >= 0.22) and (mean_c >= 12.0)
        is_chromatic_stain = (mean_c >= 11.5) and (area >= 35) and (solidity >= 0.15)
        print(f"  - is_solid_stain: {is_solid_stain}, is_chromatic_stain: {is_chromatic_stain} (solidity={solidity:.4f})")
        
        # Check Gate 9a/9b
        roi_art = artwork_zone[y:y+h, x:x+w][c_mask[y:y+h, x:x+w] > 0]
        art_overlap = np.count_nonzero(roi_art) / max(1, len(roi_art))
        print(f"  - art_overlap: {art_overlap:.2f}")
        
        if art_overlap > 0.35 and not is_solid_stain and not is_chromatic_stain:
            print(f"    -> REJECTED BY GATE 9b! art_overlap={art_overlap:.2f} > 0.35 and not stain")
