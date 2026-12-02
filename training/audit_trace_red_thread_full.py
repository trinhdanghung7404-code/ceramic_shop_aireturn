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

# SIFT RANSAC
M_rigid = None
sift = cv2.SIFT_create(nfeatures=2500)
kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)

if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
    if len(matches) >= 8:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        num_inliers = int(inliers.sum()) if inliers is not None else 0
        if M is not None and num_inliers >= 12:
            s = np.sqrt(M[0, 0]**2 + M[0, 1]**2)
            theta_deg = abs(np.arctan2(M[1, 0], M[0, 0]) * 180.0 / np.pi)
            if 0.88 <= s <= 1.15 and theta_deg <= 25.0:
                M_rigid = M

if M_rigid is not None:
    ref_warped = cv2.warpAffine(ref_bgr, M_rigid, (w_r, h_r), borderValue=(255, 255, 255))
    ref_fg_warped = cv2.warpAffine(ref_fg, M_rigid, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
else:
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

# Red thread mask
b, g, r = cv2.split(ret_bgr.astype(np.float32))
redness = r - np.maximum(b, g)
red_mask = (redness > 40) & (r > 80)
n_red = np.count_nonzero(red_mask)
print(f"=== AUDIT TRACE ON RED THREAD ({n_red} pixels) ===")

# Local search min_dE
min_dE_full, dL_map, da_map, db_map = pipe.compute_local_search_delta_e(ret_bgr, ref_warped, k=7)
chroma_map = np.sqrt(da_map**2 + db_map**2)

print(f"Mean raw min_dE on red thread: {np.mean(min_dE_full[red_mask]):.2f} (max: {np.max(min_dE_full[red_mask]):.2f})")
print(f"Red pixels with raw min_dE >= 25: {np.count_nonzero(min_dE_full[red_mask] >= 25.0)}/{n_red}")

# Artwork zone
ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
sobel_ref = cv2.magnitude(cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0), cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1))
artwork_zone = (sobel_ref > 15.0) | (ref_gray < 160)
artwork_zone = cv2.dilate(artwork_zone.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))) > 0

in_art = np.count_nonzero(red_mask & artwork_zone)
print(f"Red pixels falling in artwork_zone: {in_art}/{n_red} ({in_art/n_red*100:.1f}%)")

# Waivers
ys_all_rim = np.where(ref_fg_warped > 0)[0]
y_top_rim = float(ys_all_rim.min())
h_vase_rim = float(max(10, ys_all_rim.max() - ys_all_rim.min()))
y_norm_grid = np.repeat(np.clip((np.arange(h_r)[:, None] - y_top_rim) / h_vase_rim, 0.0, 1.0), w_r, axis=1)
rim_zone = (y_norm_grid <= 0.08)

waive_rim = rim_zone & ((dL_map <= -15.0) | (min_dE_full >= 25.0))
waive_stain = (chroma_map >= 12.0) & (min_dE_full >= 25.0)

waived_red = np.count_nonzero(red_mask & (waive_rim | waive_stain))
print(f"Red pixels waived from penalty: {waived_red}/{n_red}")

# Penalized dE
dE_penalized = min_dE_full.copy()
penalize_mask = artwork_zone & (~waive_rim) & (~waive_stain)
dE_penalized[penalize_mask] = np.maximum(0.0, dE_penalized[penalize_mask] - 40.0)

print(f"Red pixels with penalized dE >= 25: {np.count_nonzero(dE_penalized[red_mask] >= 25.0)}/{n_red}")

# Binary defects
common_vase = (ret_fg > 0) & (ref_fg_warped > 0)
binary_defects = (dE_penalized >= 25.0) & common_vase
binary_closed = cv2.morphologyEx(binary_defects.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

print(f"Red pixels surviving in binary_closed: {np.count_nonzero(binary_closed[red_mask])}/{n_red}")

# Contours
contours, _ = cv2.findContours(binary_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"\nTotal contours found in binary_closed: {len(contours)}")
for i, c in enumerate(contours):
    x, y, w, h = cv2.boundingRect(c)
    c_mask = np.zeros(binary_closed.shape, dtype=np.uint8)
    cv2.drawContours(c_mask, [c], -1, 1, -1)
    overlap = np.count_nonzero(c_mask & red_mask)
    if overlap > 0:
        area = cv2.contourArea(c)
        solidity = area / max(1, w * h)
        arc_len = cv2.arcLength(c, True)
        g1 = (area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10
        print(f"  Contour {i}: BBox=[{x}, {y}, {w}, {h}], area={area}, overlap_with_red={overlap}/{n_red}, min(w,h)={min(w,h)}, solidity={solidity:.4f}")
        print(f"    -> Passes Gate 1 [min(w,h)>=4, max(w,h)>=10, area>=35]: {g1}")
