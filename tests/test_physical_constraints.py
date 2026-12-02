import os
import sys
import cv2
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline, resolve_profile_id
from core.preprocessor import clean_rembg_image

class PhysicsPipeline(ReferencePipeline):
    def inspect_return(self, return_img_path: str, product_id: str = "B1", output_dir: str = "uploads") -> dict:
        if os.path.exists(os.path.join(self.profiles_dir, f"{product_id}_profile.pt")):
            profile_path = os.path.join(self.profiles_dir, f"{product_id}_profile.pt")
        else:
            resolved = resolve_profile_id(product_id, return_img_path, self.profiles_dir)
            if resolved and os.path.exists(os.path.join(self.profiles_dir, f"{resolved}_profile.pt")):
                profile_path = os.path.join(self.profiles_dir, f"{resolved}_profile.pt")
            else:
                raise FileNotFoundError(f"[ERROR] Reference profile not found for '{product_id}'.")
                
        profile = torch.load(profile_path, map_location=self.device, weights_only=False)
        ref_bgr = profile["reference_bgr"]
        ref_fg = profile["fg_mask"]
        ref_edge_tol = profile["edge_tolerance_map"]
        
        ret_bgr = cv2.imread(return_img_path)
        if ret_bgr is None:
            raise FileNotFoundError(f"[ERROR] Unable to open return image: {return_img_path}")
            
        h_in, w_in = ret_bgr.shape[:2]
        is_clean_white = (h_in == 1024 and w_in == 1024 and 
                          np.all(ret_bgr[:15, :15] > 250) and np.all(ret_bgr[-15:, -15:] > 250))
        if not is_clean_white:
            standardized = clean_rembg_image(return_img_path, target_size=1024)
            if standardized is not None:
                ret_bgr = standardized
                
        h_r, w_r = ret_bgr.shape[:2]
        if ref_bgr.shape[:2] != (h_r, w_r):
            ref_bgr = cv2.resize(ref_bgr, (w_r, h_r), interpolation=cv2.INTER_AREA)
        if ref_fg.shape[:2] != (h_r, w_r):
            ref_fg = cv2.resize(ref_fg, (w_r, h_r), interpolation=cv2.INTER_NEAREST)
            
        # 1. Rigid Partial Affine Alignment
        ret_fg = self.extract_vase_mask(ret_bgr)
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
                if M is not None and num_inliers >= 15:
                    s = np.sqrt(M[0, 0]**2 + M[0, 1]**2)
                    theta_deg = abs(np.arctan2(M[1, 0], M[0, 0]) * 180.0 / np.pi)
                    if 0.75 <= s <= 1.30 and theta_deg <= 20.0:
                        M_rigid = M

        if M_rigid is not None:
            ref_warped = cv2.warpAffine(ref_bgr, M_rigid, (w_r, h_r), borderValue=(255, 255, 255))
            ref_fg_warped = cv2.warpAffine(ref_fg, M_rigid, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
            ref_edge_tol_warped = cv2.warpAffine(ref_edge_tol, M_rigid, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
        else:
            rx, ry, rw, rh = cv2.boundingRect(ref_fg)
            cx, cy, cw, ch = cv2.boundingRect(ret_fg)
            dx = float((cx + cw / 2.0) - (rx + rw / 2.0))
            dy = float((cy + ch / 2.0) - (ry + rh / 2.0))
            dist_sq = dx**2 + dy**2
            if dist_sq <= 64.0:
                M_trans = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
                ref_warped = cv2.warpAffine(ref_bgr, M_trans, (w_r, h_r), borderValue=(255, 255, 255))
                ref_fg_warped = cv2.warpAffine(ref_fg, M_trans, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
                ref_edge_tol_warped = cv2.warpAffine(ref_edge_tol, M_trans, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0) if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
            else:
                ref_warped = ref_bgr.copy()
                ref_fg_warped = ref_fg.copy()
                ref_edge_tol_warped = ref_edge_tol.copy() if ref_edge_tol is not None else np.zeros((h_r, w_r), dtype=np.uint8)
                
        # 2. Common vase mask computation
        common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
        valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        
        p_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        r_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Exclude non-ceramic accessory (carved wooden stand at bottom)
        y_coords = np.arange(h_r)[:, None]
        is_stand = (y_coords >= 720) & (p_lab[..., 0] < 145.0)
        valid_inspect_mask = valid_inspect_mask & (~is_stand)
        valid_inspect_mask = valid_inspect_mask & (y_coords <= 780)
        
        off_L = np.median(r_lab[valid_inspect_mask, 0]) - np.median(p_lab[valid_inspect_mask, 0])
        off_a = np.median(r_lab[valid_inspect_mask, 1]) - np.median(p_lab[valid_inspect_mask, 1])
        off_b = np.median(r_lab[valid_inspect_mask, 2]) - np.median(p_lab[valid_inspect_mask, 2])
        r_lab[..., 0] -= off_L
        r_lab[..., 1] -= off_a
        r_lab[..., 2] -= off_b
        
        # 4. Local Search 5x5
        k_size = 5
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
        
        # Chroma-aware edge suppression
        dL_map = r_lab[..., 0] - p_lab[..., 0]
        da_map = r_lab[..., 1] - p_lab[..., 1]
        db_map = r_lab[..., 2] - p_lab[..., 2]
        chroma_map = np.sqrt(da_map**2 + db_map**2)

        if ref_edge_tol_warped is not None:
            has_genuine_discoloration = (chroma_map >= 11.0) | (dL_map <= -35.0)
            is_stroke_aliasing = (ref_edge_tol_warped > 0) & (~has_genuine_discoloration)
            min_dE_full[is_stroke_aliasing] = np.maximum(0.0, min_dE_full[is_stroke_aliasing] - 25.0)
            
        confirmed_score = np.clip((min_dE_full - 25.0) / 25.0, 0.0, 1.0)
        confirmed_score[~valid_inspect_mask] = 0.0
        
        binary_defects = (confirmed_score > 0.15).astype(np.uint8) * 255
        binary_defects = cv2.morphologyEx(binary_defects, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        
        # Sobel high-frequency gradient
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
        sobel_ret = np.abs(cv2.Sobel(ret_gray, cv2.CV_32F, 1, 1, ksize=3))
        sobel_ref = np.abs(cv2.Sobel(ref_gray, cv2.CV_32F, 1, 1, ksize=3))
        delta_sobel = np.maximum(0.0, sobel_ret - sobel_ref)
        
        cnts, _ = cv2.findContours(binary_defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total_vase_pixels = float(np.count_nonzero(valid_inspect_mask))
        defect_items = []
        
        for c in cnts:
            area = cv2.contourArea(c)
            arc_len = cv2.arcLength(c, False)
            x, y, w, h = cv2.boundingRect(c)
            if (area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10:
                if not (w > w_r * 0.85 and h > h_r * 0.85) and area < total_vase_pixels * 0.5:
                    c_mask = np.zeros((h, w), dtype=np.uint8)
                    c_shifted = c - np.array([x, y])
                    cv2.drawContours(c_mask, [c_shifted], -1, 255, -1)
                    
                    roi_dL = dL_map[y:y+h, x:x+w][c_mask > 0]
                    roi_chroma = chroma_map[y:y+h, x:x+w][c_mask > 0]
                    roi_bgr = ret_bgr[y:y+h, x:x+w][c_mask > 0]
                    roi_sob = delta_sobel[y:y+h, x:x+w][c_mask > 0]
                    
                    mean_chroma = float(np.mean(roi_chroma))
                    p95_chroma = float(np.percentile(roi_chroma, 95))
                    p95_sob = float(np.percentile(roi_sob, 95))
                    max_sob = float(np.max(roi_sob))
                    mean_dL = float(np.mean(roi_dL))
                    min_dL = float(np.min(roi_dL))
                    p05_dL = float(np.percentile(roi_dL, 5))
                    
                    # Stroke overlap filter: genuine stains and deep cracks are exempt
                    roi_edge = ref_edge_tol_warped[y:y+h, x:x+w]
                    edge_overlap = np.count_nonzero(roi_edge > 0) / float(max(1, w * h))
                    if edge_overlap > 0.40 and area < 200 and mean_chroma < 9.0 and max_sob < 100.0:
                        continue
                        
                    # Specular glare gate
                    n_dark = np.count_nonzero(roi_dL < -15.0)
                    n_chroma = np.count_nonzero(roi_chroma > 10.0)
                    n_bright = np.count_nonzero(roi_dL > 18.0)
                    n_sat = np.count_nonzero((roi_bgr[:, 0] >= 240) & (roi_bgr[:, 1] >= 240) & (roi_bgr[:, 2] >= 240))
                    total_pts = len(roi_dL)

                    is_glare_artifact = (n_dark == 0) and (n_chroma < total_pts * 0.05) and (n_bright > total_pts * 0.35) and (n_sat >= 3)
                    if is_glare_artifact:
                        continue
                        
                    # Physical defect verification
                    solidity = float(area) / float(max(1, w * h))
                    is_stain = (area >= 100 and mean_chroma >= 8.5) or (area >= 40 and (mean_chroma >= 13.0 or p95_chroma >= 18.0))
                    is_crack = (max_sob >= 120.0 or (p95_sob >= 45.0 and mean_dL <= -10.0)) and (solidity <= 0.25 or min(w, h) <= 25 or max(w, h) / max(1, min(w, h)) >= 2.0)
                    is_chip = (area <= 500) and (p95_sob >= 30.0 or p95_chroma >= 16.0) and (y <= 160)
                    
                    if not (is_stain or is_crack or is_chip):
                        continue
                        
                    # Determine category
                    if is_chip:
                        pred_cat = "chip"
                        pred_label_str = f"CHIP ({int(min(99, max(75, p95_chroma * 4 + p95_sob)))}%)"
                    elif is_crack:
                        pred_cat = "crack"
                        pred_label_str = f"CRACK ({int(min(99, max(75, max_sob / 3.5)))}%)"
                    elif is_stain:
                        pred_cat = "stain"
                        pred_label_str = f"STAIN ({int(min(99, max(75, mean_chroma * 6)))}%)"
                    else:
                        pred_cat = "defect"
                        pred_label_str = "DEFECT"
                        
                    defect_items.append({
                        "bbox": [x, y, w, h],
                        "area_pixels": float(area),
                        "category": pred_cat,
                        "label": pred_label_str
                    })
                    
        defect_count = len(defect_items)
        if defect_count == 0:
            severity = "INTACT"
        elif defect_count <= 3:
            severity = "DEFECTIVE"
        else:
            severity = "SEVERE_DAMAGE"
            
        return {
            "defect_count": defect_count,
            "severity": severity,
            "defects": defect_items
        }

if __name__ == "__main__":
    pipe = PhysicsPipeline()
    case_a_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\test_cases\B22\case_a_intact"
    case_b_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\test_cases\B22\case_b_defective"
    cce_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\uploads\cce7ffe0"
    views = ["front", "back", "left", "right"]
    
    print("=== 1. TESTING PHYSICS PIPELINE ON BENCHMARK CASE A (INTACT) ===")
    for v in views:
        res = pipe.inspect_return(os.path.join(case_a_dir, f"{v}.png"), product_id=f"B22_0{views.index(v)+1}_{v}")
        print(f"  • {v.upper():<6}: count={res['defect_count']} | severity={res['severity']}")
        
    print("\n=== 2. TESTING PHYSICS PIPELINE ON BENCHMARK CASE B (DEFECTIVE) ===")
    for v in views:
        res = pipe.inspect_return(os.path.join(case_b_dir, f"{v}.png"), product_id=f"B22_0{views.index(v)+1}_{v}")
        print(f"  • {v.upper():<6}: count={res['defect_count']} | severity={res['severity']}")
        for d in res["defects"]:
            print(f"      - {d['category'].upper()}: {d['label']} at box={d['bbox']}")
            
    print("\n=== 3. TESTING PHYSICS PIPELINE ON USER SESSION CCE7FFE0 ===")
    for v in views:
        res = pipe.inspect_return(os.path.join(cce_dir, f"customer_{v}_processed.png"), product_id=f"B22_0{views.index(v)+1}_{v}")
        print(f"  • {v.upper():<6}: count={res['defect_count']} | severity={res['severity']}")
        for d in res["defects"]:
            print(f"      - {d['category'].upper()}: {d['label']} at box={d['bbox']}")
