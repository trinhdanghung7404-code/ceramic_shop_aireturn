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

def inspect_single_case(sku, view, gt_box, cid, desc):
    print("=" * 80)
    print(f"TRUY VẾT TỪNG GATE: {cid} - {sku} {view} - GT: {gt_box} ({desc})")
    print("=" * 80)
    gx, gy, gw, gh = gt_box
    gt_area = gw * gh
    gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
    
    img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{view}.png")
    prof_id = resolve_profile_id(sku, view, pipe.profiles_dir)
    
    # We will step through inspect_return manually to see exactly which line killed each contour
    profile_path = os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt")
    profile = torch.load(profile_path, map_location=pipe.device, weights_only=False)
    ref_bgr = profile["reference_bgr"]
    ref_fg = profile["fg_mask"]
    ref_edge_tol = profile["edge_tolerance_map"]
    
    ret_bgr = cv2.imread(img_p)
    h_in, w_in = ret_bgr.shape[:2]
    is_clean_white = (h_in == 1024 and w_in == 1024 and 
                      np.all(ret_bgr[:15, :15] > 250) and np.all(ret_bgr[-15:, -15:] > 250))
    if not is_clean_white:
        standardized = clean_rembg_image(img_p, target_size=1024)
        if standardized is not None:
            ret_bgr = standardized
    h_r, w_r = ret_bgr.shape[:2]
    
    # Check ignore mask
    ret_ignore_mask = None
    cand_ign_paths = [img_p.replace(".png", "_ignore_mask.png"), os.path.join(os.path.dirname(img_p), "customer_ignore_mask.png")]
    for p_ign in cand_ign_paths:
        if os.path.exists(p_ign):
            raw_ign = cv2.imread(p_ign, cv2.IMREAD_GRAYSCALE)
            if raw_ign is not None and raw_ign.shape[:2] == (h_r, w_r):
                ret_ignore_mask = raw_ign
                break
                
    ret_fg = pipe.extract_vase_mask(ret_bgr)
    
    # SIFT
    sift = cv2.SIFT_create(nfeatures=2500)
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)
    M_rigid = None
    if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
        if len(matches) >= 8:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            M_partial, inliers = cv2.estimateAffinePartial2D(
                src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=3000, confidence=0.99
            )
            if M_partial is not None and inliers is not None and np.sum(inliers) >= 6:
                M_rigid = M_partial
                
    if M_rigid is not None:
        ref_warped = cv2.warpAffine(ref_bgr, M_rigid, (w_r, h_r), borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_rigid, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
        ref_edge_tol_warped = cv2.warpAffine(ref_edge_tol, M_rigid, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
    else:
        ys_r, xs_r = np.where(ret_fg > 0)
        ys_m, xs_m = np.where(ref_fg > 0)
        ry, rx, rh, rw = ys_m.min(), xs_m.min(), ys_m.max() - ys_m.min(), xs_m.max() - xs_m.min()
        cy, cx, ch, cw = ys_r.min(), xs_r.min(), ys_r.max() - ys_r.min(), xs_r.max() - xs_r.min()
        s_scale_y = float(ch) / float(max(10, rh))
        s_scale_x = float(cw) / float(max(10, rw))
        s_scale = max(0.80, min(1.20, (s_scale_x + s_scale_y) / 2.0))
        dx = float((cx + cw / 2.0) - (rx + rw / 2.0) * s_scale)
        dy = float((cy + ch / 2.0) - (ry + rh / 2.0) * s_scale)
        M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
        ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
        ref_edge_tol_warped = cv2.warpAffine(ref_edge_tol, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
        
    common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
    valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    
    y_coords = np.arange(h_r)[:, None]
    is_stand = (y_coords >= 850) & (r_lab[..., 0] < 150.0) & (p_lab[..., 0] >= 200.0)
    valid_inspect_mask = valid_inspect_mask & (~is_stand)
    ys_com, _ = np.where(common_vase > 0)
    if len(ys_com) > 0:
        valid_inspect_mask = valid_inspect_mask & (y_coords <= (ys_com.max() - 10))
        
    # Local search k=7
    local_search_k = 7
    half_k = local_search_k // 2
    dL_base = r_lab[..., 0] - p_lab[..., 0]
    da_base = r_lab[..., 1] - p_lab[..., 1]
    db_base = r_lab[..., 2] - p_lab[..., 2]
    dE_base = np.sqrt(dL_base**2 + da_base**2 + db_base**2)
    min_dE_full = dE_base.copy()
    
    for dy_s in range(-half_k, half_k + 1):
        for dx_s in range(-half_k, half_k + 1):
            if dy_s == 0 and dx_s == 0:
                continue
            M_shift = np.float32([[1, 0, dx_s], [0, 1, dy_s]])
            p_shifted = cv2.warpAffine(p_lab, M_shift, (w_r, h_r), borderMode=cv2.BORDER_REFLECT)
            cur_dE = np.sqrt(
                (r_lab[..., 0] - p_shifted[..., 0])**2 +
                (r_lab[..., 1] - p_shifted[..., 1])**2 +
                (r_lab[..., 2] - p_shifted[..., 2])**2
            )
            min_dE_full = np.minimum(min_dE_full, cur_dE)
            
    artwork_zone = np.zeros((h_r, w_r), dtype=bool)
    if ref_edge_tol_warped is not None and ref_edge_tol_warped.max() > 0:
        dilated_edges = cv2.dilate(ref_edge_tol_warped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        artwork_zone = dilated_edges > 0
        min_dE_full[artwork_zone] = np.maximum(0.0, min_dE_full[artwork_zone] - 40.0)
        
    confirmed_score = np.clip((min_dE_full - 25.0) / 25.0, 0.0, 1.0)
    confirmed_score[~valid_inspect_mask] = 0.0
    binary_defects = (confirmed_score > 0.15).astype(np.uint8) * 255
    binary_defects = cv2.morphologyEx(binary_defects, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    
    # Sobel
    ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
    gx_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_ret = cv2.magnitude(gx_ret, gy_ret)
    gx_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_ref = cv2.magnitude(gx_ref, gy_ref)
    mag_ref_dil = cv2.dilate(mag_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    delta_sobel = np.maximum(0.0, mag_ret - mag_ref_dil)
    
    dL_map = r_lab[..., 0] - p_lab[..., 0]
    da_map = r_lab[..., 1] - p_lab[..., 1]
    db_map = r_lab[..., 2] - p_lab[..., 2]
    chroma_map = np.sqrt(da_map**2 + db_map**2)
    
    # Check GT ROI in binary_defects
    roi_bin = binary_defects[gy:gy+gh, gx:gx+gw]
    print(f"  * Số pixel nhị phân trong GT [gy:gy+gh, gx:gx+gw]: {np.count_nonzero(roi_bin)} / {gt_area} ({np.count_nonzero(roi_bin)/gt_area*100:.1f}%)")
    
    # Contours in binary_defects
    cnts, _ = cv2.findContours(binary_defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  * Tổng số contour trong binary_defects: {len(cnts)}")
    
    total_vase_pixels = float(np.count_nonzero(ret_fg))
    
    for idx, c in enumerate(cnts):
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        arc_len = cv2.arcLength(c, False)
        
        xi1, yi1 = max(gx, x), max(gy, y)
        xi2, yi2 = min(gx + gw, x + w), min(gy + gh, y + h)
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        # Check if intersecting or near GT
        if inter > 0 or (abs((x+w/2) - gcx) < 40 and abs((y+h/2) - gcy) < 40):
            print(f"\n  --- CONTOUR #{idx+1} tại [{x}, {y}, {w}, {h}]: Area={area}, ArcLen={arc_len:.1f}, Inter={inter} (Cov={inter/gt_area:.3f}) ---")
            
            # Step by step through pipeline conditions:
            # 1. Size speck
            cond_size = (area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10
            print(f"      [Gate 1 Size] (area>=35 or (arc>=35 and max>={20})) and min>=4 and max>=10: {cond_size}")
            if not cond_size:
                print(f"      ==> KILLED BY GATE 1 (Size Speck)!")
                continue
                
            c_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(c_mask, [c - np.array([x, y])], -1, 255, -1)
            pts_dL = dL_map[y:y+h, x:x+w][c_mask > 0]
            pts_chroma = chroma_map[y:y+h, x:x+w][c_mask > 0]
            pts_sob = delta_sobel[y:y+h, x:x+w][c_mask > 0]
            pts_bgr = ret_bgr[y:y+h, x:x+w][c_mask > 0]
            
            mean_chroma = float(np.mean(pts_chroma))
            p95_sob = float(np.percentile(pts_sob, 95))
            max_sob = float(np.max(pts_sob))
            min_dL = float(np.min(pts_dL))
            
            # Glare gate
            n_dark = np.count_nonzero(pts_dL < -15.0)
            n_chroma = np.count_nonzero(pts_chroma > 10.0)
            n_bright = np.count_nonzero(pts_dL > 18.0)
            n_sat = np.count_nonzero((pts_bgr[:, 0] >= 240) & (pts_bgr[:, 1] >= 240) & (pts_bgr[:, 2] >= 240))
            is_glare_artifact = (n_dark == 0) and (n_chroma < len(pts_dL) * 0.05) and (n_bright > len(pts_dL) * 0.35) and (n_sat >= 3)
            print(f"      [Gate 2 Glare] is_glare: {is_glare_artifact}")
            if is_glare_artifact:
                print("      ==> KILLED BY GATE 2 (Glare Artifact)!")
                continue
                
            # Artwork overlap
            roi_art = artwork_zone[y:y+h, x:x+w][c_mask > 0]
            art_overlap = float(np.count_nonzero(roi_art)) / float(max(1, len(roi_art)))
            
            # Normal coords
            cy_pt = int(np.clip(y + h / 2.0, 0, h_r - 1))
            cx_pt = x + w / 2.0
            row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
            w_vase_y = max(10.0, float(row_pts[-1] - row_pts[0])) if len(row_pts) > 5 else 1024.0
            xl = float(row_pts[0]) if len(row_pts) > 5 else 0.0
            x_norm = float(np.clip((cx_pt - xl) / w_vase_y, 0.0, 1.0))
            
            ys_all = np.where(ref_fg_warped > 0)[0]
            y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
            h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else 1024.0
            y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
            
            print(f"      [Coords] x_norm={x_norm:.4f}, y_norm={y_norm:.4f}, art_overlap={art_overlap:.2f}")
            print(f"      [Features] min_dL={min_dL:.1f}, p95_sob={p95_sob:.1f}, max_sob={max_sob:.1f}, mean_chroma={mean_chroma:.1f}")
            
            # Gate 4: Grazing
            if area < 60 and (x_norm <= 0.035 or x_norm >= 0.965):
                print("      ==> KILLED BY GATE 4 (Grazing Tangent Boundary)!")
                continue
                
            # Defect primitives
            solidity = float(area) / float(max(1, w * h))
            is_fissure_shape = (min(w, h) <= 25) or (max(w, h) / max(1, min(w, h)) >= 1.8) or (solidity <= 0.22 and max(w, h) >= 30) or (arc_len >= 45 and area >= 20)
            is_crack = (area >= 18) and (max_sob >= 450.0 and (p95_sob >= 100.0 or min_dL <= -20.0)) and is_fissure_shape
            is_chip = (25 <= area <= 500) and (min_dL <= -20.0 and p95_sob >= 120.0) and (y_norm <= 0.05) and (art_overlap < 0.30)
            
            print(f"      [Primitives] is_crack={is_crack}, is_chip={is_chip} (25<=area<=500:{25<=area<=500}, min_dL<=-20:{min_dL<=-20}, p95_sob>=120:{p95_sob>=120}, y_norm<=0.05:{y_norm<=0.05}, art<0.30:{art_overlap<0.30})")
            
            # Extreme vertical boundary ribbon
            is_extreme_vertical_boundary = (y_norm <= 0.045) or (y_norm >= 0.93)
            if is_extreme_vertical_boundary:
                is_ribbon = (h <= 20 and float(w) / float(max(1, h)) >= 2.0) or (h <= 10 and area <= 300) or area <= 80
                print(f"      [Gate 6 Extreme Vert Ribbon] is_extreme={is_extreme_vertical_boundary}, is_ribbon={is_ribbon}")
                if is_ribbon and not (is_crack and max_sob >= 450.0 and min_dL <= -35.0):
                    print(f"      ==> KILLED BY GATE 6 (Line 710-711: Boundary Ribbon)!")
                    continue
                    
            # Hollow ring
            is_hollow_ring = (solidity < 0.12 and min(w, h) >= 18 and max(w, h) >= 40)
            if is_hollow_ring and not (is_crack and max_sob >= 450.0):
                print("      ==> KILLED BY GATE 7 (Hollow Ring)!")
                continue
                
            # Monochrome aliasing
            is_monochrome_body_aliasing = (y > 160) and (mean_chroma < 8.0) and not (is_crack and max_sob >= 450.0)
            if is_monochrome_body_aliasing:
                print("      ==> KILLED BY GATE 8 (Monochrome Aliasing)!")
                continue
                
            # Artwork aliasing
            is_artwork_aliasing = (art_overlap > 0.25) and (mean_chroma < 10.0) and not (is_crack and max_sob >= 450.0 and min_dL <= -20.0)
            if is_artwork_aliasing:
                print(f"      ==> KILLED BY GATE 9a (Line 728-730: Artwork Aliasing)!")
                continue
                
            is_solid_stain = (area >= 180) and (min(w, h) >= 12) and (solidity >= 0.22) and (mean_chroma >= 12.0)
            if art_overlap > 0.35 and not is_solid_stain and not (is_crack and max_sob >= 450.0 and min_dL <= -20.0):
                print(f"      ==> KILLED BY GATE 9b (Line 732-733: Artwork Overlap > 0.35)!")
                continue
                
            is_stain = is_solid_stain or (area >= 80 and mean_chroma >= 11.5 and art_overlap < 0.25 and solidity >= 0.15) or (area >= 35 and mean_chroma >= 15.0 and art_overlap < 0.20 and solidity >= 0.18)
            print(f"      [Category Check] is_stain={is_stain}, is_crack={is_crack}, is_chip={is_chip}")
            if not (is_stain or is_crack or is_chip):
                print(f"      ==> KILLED BY GATE 10 (Line 737-738: No Category Match)!")
                continue
                
            print(f"      [SURVIVED TO CD-MLP / LINE 746]!")

cases = [
    ("B14", "front", [360, 95, 25, 22], "CHIP-1", "Mẻ vành miệng trái B14"),
    ("B14", "front", [514, 60, 67, 166], "CHIP-2", "Mẻ miệng ăn sâu xuống cổ bình B14"),
    ("B21", "front", [398, 80, 26, 30], "CHIP-3", "Mẻ vành miệng B21"),
    ("B22", "front", [375, 91, 21, 22], "CHIP-4", "Mẻ vành miệng trái B22"),
    ("B22", "left", [631, 95, 29, 20], "CHIP-5", "Mẻ vành miệng phải B22")
]

for c in cases:
    inspect_single_case(*c)
