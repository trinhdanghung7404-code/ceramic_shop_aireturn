import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2, numpy as np, torch
from core.pipeline import ReferencePipeline
from config import PROFILES_DIR

pipe = ReferencePipeline(profiles_dir=PROFILES_DIR)
ret_p = r'C:\Users\Admin\Documents\Module4_AIReturn\uploads\d5fb7b1b\customer_right_processed.png'
prof_p = os.path.join(PROFILES_DIR, 'B6_04_right_profile.pt')
profile = torch.load(prof_p, map_location='cpu', weights_only=False)

ret_bgr = cv2.imread(ret_p)
ref_bgr = profile['reference_bgr']
fg_mask = profile['fg_mask']
ref_edge_tol = profile['edge_tolerance_map']

h_r, w_r = ret_bgr.shape[:2]
ret_mask = pipe.extract_vase_mask(ret_bgr)

# Let's see the alignment
# Silhouette alignment
c_ret, _ = cv2.findContours(ret_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
c_ref, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt_ret = max(c_ret, key=cv2.contourArea)
cnt_ref = max(c_ref, key=cv2.contourArea)
xr, yr, wr, hr = cv2.boundingRect(cnt_ret)
xf, yf, wf, hf = cv2.boundingRect(cnt_ref)

s_x = float(wr) / float(max(1, wf))
s_y = float(hr) / float(max(1, hf))
tx = float(xr) - float(xf) * s_x
ty = float(yr) - float(yf) * s_y
M_sil = np.array([[s_x, 0.0, tx], [0.0, s_y, ty]], dtype=np.float32)

ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
ref_fg_warped = cv2.warpAffine(fg_mask, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
ref_edge_tol_warped = cv2.warpAffine(ref_edge_tol, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)

common_vase = cv2.bitwise_and(ret_mask, ref_fg_warped)
valid_inspect_mask = (common_vase > 0)
ys_com, _ = np.where(common_vase > 0)
if len(ys_com) > 0:
    bottom_limit = ys_com.max() - 10
    valid_inspect_mask = valid_inspect_mask & (np.arange(h_r)[:, None] <= bottom_limit)

r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)

off_L = np.median(r_lab[valid_inspect_mask, 0]) - np.median(p_lab[valid_inspect_mask, 0])
off_a = np.median(r_lab[valid_inspect_mask, 1]) - np.median(p_lab[valid_inspect_mask, 1])
off_b = np.median(r_lab[valid_inspect_mask, 2]) - np.median(p_lab[valid_inspect_mask, 2])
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

min_dE_full[~valid_inspect_mask] = 0.0

dL_map = r_lab[..., 0] - p_lab[..., 0]
da_map = r_lab[..., 1] - p_lab[..., 1]
db_map = r_lab[..., 2] - p_lab[..., 2]
chroma_map = np.sqrt(da_map**2 + db_map**2)

artwork_zone = np.zeros((h_r, w_r), dtype=bool)
if ref_edge_tol_warped is not None and ref_edge_tol_warped.max() > 0:
    dilated_edges = cv2.dilate(ref_edge_tol_warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    artwork_zone = dilated_edges > 0
    min_dE_full[artwork_zone] = np.maximum(0.0, min_dE_full[artwork_zone] - 35.0)

confirmed_score = np.clip((min_dE_full - 25.0) / 25.0, 0.0, 1.0)
confirmed_score[~valid_inspect_mask] = 0.0
binary_defects = (confirmed_score > 0.15).astype(np.uint8) * 255
binary_defects = cv2.morphologyEx(binary_defects, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

cnts, _ = cv2.findContours(binary_defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Total contours found: {len(cnts)}")

ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
sobel_ret = np.abs(cv2.Sobel(ret_gray, cv2.CV_32F, 1, 1, ksize=3))
sobel_ref = np.abs(cv2.Sobel(ref_gray, cv2.CV_32F, 1, 1, ksize=3))
delta_sobel = np.maximum(0.0, sobel_ret - sobel_ref)

for c in cnts:
    area = cv2.contourArea(c)
    arc_len = cv2.arcLength(c, False)
    x, y, w, h = cv2.boundingRect(c)
    if (area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10:
        c_mask = np.zeros((h, w), dtype=np.uint8)
        c_shifted = c - np.array([x, y])
        cv2.drawContours(c_mask, [c_shifted], -1, 255, -1)
        roi_dL = dL_map[y:y+h, x:x+w][c_mask > 0]
        roi_chroma = chroma_map[y:y+h, x:x+w][c_mask > 0]
        roi_sob = delta_sobel[y:y+h, x:x+w][c_mask > 0]
        mean_chroma = float(np.mean(roi_chroma))
        p95_sob = float(np.percentile(roi_sob, 95))
        max_sob = float(np.max(roi_sob))
        min_dL = float(np.min(roi_dL))
        mean_dL = float(np.mean(roi_dL))
        solidity = float(area) / float(max(1, w * h))
        roi_art = artwork_zone[y:y+h, x:x+w][c_mask > 0]
        art_overlap = float(np.count_nonzero(roi_art)) / float(max(1, len(roi_art)))
        
        is_fissure_shape = (min(w, h) <= 25) or (max(w, h) / max(1, min(w, h)) >= 1.8) or (solidity <= 0.22 and max(w, h) >= 30) or (arc_len >= 45 and area >= 20)
        is_crack = (area >= 18) and (max_sob >= 110.0 and (p95_sob >= 35.0 or min_dL <= -15.0)) and is_fissure_shape
        is_chip = (25 <= area <= 500) and (min_dL <= -20.0 or p95_sob >= 80.0) and (y <= 160) and (art_overlap < 0.30)
        is_solid_stain = (area >= 200) and (min(w, h) >= 12) and (solidity >= 0.30) and (mean_dL <= -16.0 or mean_chroma >= 20.0)
        
        print(f"\n--- Candidate at bbox=[{x}, {y}, {w}, {h}], area={area:.1f} ---")
        print(f"  art_overlap: {art_overlap:.3f}")
        print(f"  min_dL: {min_dL:.1f}, mean_dL: {mean_dL:.1f}, mean_chroma: {mean_chroma:.1f}")
        print(f"  max_sob: {max_sob:.1f}, p95_sob: {p95_sob:.1f}, solidity: {solidity:.3f}")
        print(f"  is_solid_stain: {is_solid_stain}, is_crack: {is_crack}, is_chip: {is_chip}")
        
        art_suppress = (art_overlap > 0.35 and not is_solid_stain and not (is_crack and max_sob >= 110.0))
        print(f"  art_suppress (continue?): {art_suppress}")
        
        is_stain = is_solid_stain or (area >= 80 and mean_chroma >= 9.5 and art_overlap < 0.30) or (area >= 35 and mean_chroma >= 14.0 and art_overlap < 0.25)
        print(f"  is_stain: {is_stain}")
