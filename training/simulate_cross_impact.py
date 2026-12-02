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

def simulate_pipeline(
    img_path, prof_id, 
    rim_p_waived=True,         # Direction C: Waive P=40 in rim (y_norm <= 0.08)
    expand_y_norm=True,        # Direction A: Expand is_chip y_norm to 0.08
    relax_art_overlap=True,    # Direction B: Allow art_overlap in rim
    gate9a_chip_bypass=True,   # Direction D: Allow chip to bypass Gate 9a
    prioritize_chip_label=True # Direction E: Assign CHIP if rim chip and not elongated crack
):
    """
    Simulation function: Re-runs pipeline logic in memory with proposed adjustments.
    Does NOT modify core/pipeline.py.
    """
    prof = torch.load(os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt"), map_location="cpu", weights_only=False)
    ref_bgr = prof["reference_bgr"]
    ref_fg = prof["fg_mask"]
    ref_edge_tol = prof["edge_tolerance_map"]
    
    ret_raw = cv2.imread(img_path)
    if ret_raw.shape[0] != 1024 or ret_raw.shape[1] != 1024:
        ret_bgr = clean_rembg_image(img_path, target_size=1024)
    else:
        ret_bgr = ret_raw
    h_r, w_r = ret_bgr.shape[:2]
    
    # Run standard pipeline to get alignment and basic maps
    # Use standard inspect_return with ablation_mode="B"
    res_base = pipe.inspect_return(img_path, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
    
    dE_pre = pipe.last_debug_maps["min_dE_pre"]
    dE_post = pipe.last_debug_maps["min_dE_post"].copy()
    valid_m = pipe.last_debug_maps["valid_inspect_mask"]
    art_zone = pipe.last_debug_maps["artwork_zone"]
    
    # Normalized Y grid
    ys_all = np.where(ref_fg > 0)[0]
    y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
    h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else 1024.0
    y_norm_grid = np.repeat(np.clip((np.arange(h_r)[:, None] - y_top) / h_vase, 0.0, 1.0), w_r, axis=1)
    
    # Simulated differential map:
    sim_dE = dE_post.copy()
    if rim_p_waived:
        # In rim zone (y_norm <= 0.08), restore dE_pre (waive artwork penalty)
        rim_mask = (y_norm_grid <= 0.08) & valid_m
        sim_dE[rim_mask] = dE_pre[rim_mask]
        
    confirmed_score = np.clip((sim_dE - 25.0) / 25.0, 0.0, 1.0)
    confirmed_score[~valid_m] = 0.0
    binary_raw = (confirmed_score > 0.15).astype(np.uint8) * 255
    kernel_7x7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary_closed = cv2.morphologyEx(binary_raw, cv2.MORPH_CLOSE, kernel_7x7)
    
    cnts, _ = cv2.findContours(binary_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Calculate maps needed for gating
    ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
    prof_p = os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt")
    # For Sobel delta
    gx = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
    sob_mag = cv2.magnitude(gx, gy)
    
    ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Warped ref lab from pipeline
    ref_warped = cv2.resize(ref_bgr, (w_r, h_r))
    ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    dL_map = ret_lab[..., 0] - ref_lab[..., 0]
    da_map = ret_lab[..., 1] - ref_lab[..., 1]
    db_map = ret_lab[..., 2] - ref_lab[..., 2]
    chroma_map = np.sqrt(da_map**2 + db_map**2)
    
    sim_defects = []
    
    for c in cnts:
        area = cv2.contourArea(c)
        arc_len = cv2.arcLength(c, False)
        x, y, w, h = cv2.boundingRect(c)
        
        # Gate 1: Size speck
        if not ((area >= 35 or (arc_len >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10):
            continue
            
        c_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(c_mask, [c - np.array([x, y])], -1, 255, -1)
        
        pts_dL = dL_map[y:y+h, x:x+w][c_mask > 0]
        pts_chroma = chroma_map[y:y+h, x:x+w][c_mask > 0]
        pts_sob = sob_mag[y:y+h, x:x+w][c_mask > 0]
        
        mean_chroma = float(np.mean(pts_chroma)) if len(pts_chroma) > 0 else 0.0
        p95_sob = float(np.percentile(pts_sob, 95)) if len(pts_sob) > 0 else 0.0
        max_sob = float(np.max(pts_sob)) if len(pts_sob) > 0 else 0.0
        min_dL = float(np.min(pts_dL)) if len(pts_dL) > 0 else 0.0
        
        cy_pt = int(np.clip(y + h / 2.0, 0, h_r - 1))
        y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
        
        roi_art = art_zone[y:y+h, x:x+w][c_mask > 0]
        art_overlap = float(np.count_nonzero(roi_art)) / float(max(1, len(roi_art)))
        
        # Primitives
        solidity = float(area) / float(max(1, w * h))
        is_fissure_shape = (min(w, h) <= 25) or (max(w, h) / max(1, min(w, h)) >= 1.8) or (solidity <= 0.22 and max(w, h) >= 30) or (arc_len >= 45 and area >= 20)
        is_crack = (area >= 18) and (max_sob >= 450.0 and (p95_sob >= 100.0 or min_dL <= -20.0)) and is_fissure_shape
        
        # is_chip evaluation (standard vs simulated)
        y_norm_limit = 0.08 if expand_y_norm else 0.05
        art_limit = 1.01 if relax_art_overlap else 0.30
        
        # Allow light-core chip (min_dL > -20) if at rim and distinct Sobel or delta
        is_chip = (25 <= area <= 1500) and (y_norm <= y_norm_limit) and (art_overlap <= art_limit) and (max_sob >= 180.0 or min_dL <= -20.0)
        
        # Gate 6: Extreme vertical ribbon
        is_extreme_vertical_boundary = (y_norm <= 0.045) or (y_norm >= 0.93)
        if is_extreme_vertical_boundary:
            is_ribbon = (h <= 20 and float(w)/float(max(1, h)) >= 2.0) or (h <= 10 and area <= 300) or area <= 80
            # Chip bypasses ribbon filter if not a long ribbon (w/h < 2.5)
            if is_ribbon and not (is_crack and max_sob >= 450.0 and min_dL <= -35.0) and not (is_chip and float(w)/float(max(1, h)) < 2.5):
                continue
                
        # Gate 9a: Artwork aliasing
        is_artwork_aliasing = (art_overlap > 0.25) and (mean_chroma < 10.0) and not (is_crack and max_sob >= 450.0 and min_dL <= -20.0)
        if gate9a_chip_bypass and is_chip and y_norm <= 0.08:
            is_artwork_aliasing = False
        if is_artwork_aliasing:
            continue
            
        # Gate 10: Category Gate
        is_solid_stain = (area >= 180) and (min(w, h) >= 12) and (solidity >= 0.22) and (mean_chroma >= 12.0)
        is_stain = is_solid_stain or (area >= 80 and mean_chroma >= 11.5 and art_overlap < 0.25 and solidity >= 0.15) or (area >= 35 and mean_chroma >= 15.0 and art_overlap < 0.20 and solidity >= 0.18)
        
        if not (is_stain or is_crack or is_chip):
            continue
            
        # Classification assignment
        # If elongated fissure with high Sobel extending deep: CRACK
        is_elongated_crack = is_crack and (h >= 50 or max(w, h) / max(1, min(w, h)) >= 2.5) and max_sob >= 450.0
        
        if is_elongated_crack:
            cat = "crack"
        elif is_chip and y_norm <= 0.08 and area <= 1500 and not is_elongated_crack:
            cat = "chip"
        elif is_crack:
            cat = "crack"
        elif is_stain:
            cat = "stain"
        else:
            cat = "defect"
            
        sim_defects.append({
            "bbox": [x, y, w, h],
            "area": area,
            "category": cat,
            "y_norm": round(y_norm, 4),
            "max_sob": round(max_sob, 1),
            "min_dL": round(min_dL, 1)
        })
        
    return sim_defects

def run_cross_simulation():
    print("=" * 80)
    print("KIỂM TOÁN 3: MÔ PHỎNG ĐỘC LẬP TÁC ĐỘNG CHÉO (4 CRACK, 5 CHIP, 5 STAIN, 30 INTACT)")
    print("=" * 80)
    
    # 1. TEST 30 INTACT
    print("\n--- A. KIỂM THỬ TRÊN 30 ẢNH INTACT BENCHMARK ---")
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    with open(os.path.join(intact_dir, "intact_30_metadata.json"), "r", encoding="utf-8") as f:
        meta_intact = json.load(f)
        
    intact_false_positives = 0
    intact_details = []
    for item in meta_intact:
        fn = item["filename"]
        sku = item["sku"]
        v = item["view"]
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        p_img = os.path.join(intact_dir, fn)
        sim_d = simulate_pipeline(p_img, prof_id)
        if len(sim_d) > 0:
            intact_false_positives += 1
            intact_details.append((fn, sim_d))
            print(f"  [CẢNH BÁO FALSE ALARM] {fn}: {len(sim_d)} defect(s) -> {sim_d}")
            
    print(f"  ==> TỔNG SỐ BÁO ĐỘNG GIẢ TRÊN 30 ẢNH INTACT: {intact_false_positives} / 30 ({intact_false_positives/30*100:.1f}%)")
    
    # 2. TEST 4 CRACKS
    print("\n--- B. KIỂM THỬ TRÊN 4 CA CRACK ---")
    cracks = [
        ("B1", "front", [513, 59, 124, 199]),
        ("B5", "front", [512, 60, 164, 193]),
        ("B21", "front", [477, 63, 97, 186]),
        ("B22", "front", [509, 60, 184, 187])
    ]
    for sku, v, gt in cracks:
        gx, gy, gw, gh = gt
        gt_area = gw * gh
        p_img = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        sim_d = simulate_pipeline(p_img, prof_id)
        # Check hits
        hits = []
        for d in sim_d:
            bx, by, bw, bh = d["bbox"]
            xi1, yi1 = max(gx, bx), max(gy, by)
            xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
            if xi2 > xi1 and yi2 > yi1:
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
                hits.append({"bbox": d["bbox"], "cat": d["category"], "cov": round(cov, 4)})
        print(f"  [CRACK {sku} {v}] GT: {gt} -> Kết quả mô phỏng: {hits}")

    # 3. TEST 5 CHIPS
    print("\n--- C. KIỂM THỬ TRÊN 5 CA CHIP ---")
    chips = [
        ("CHIP-1", "B14", "front", [360, 95, 25, 22]),
        ("CHIP-2", "B14", "front", [514, 60, 67, 166]),
        ("CHIP-3", "B21", "front", [398, 80, 26, 30]),
        ("CHIP-4", "B22", "front", [375, 91, 21, 22]),
        ("CHIP-5", "B22", "left", [631, 95, 29, 20])
    ]
    for cid, sku, v, gt in chips:
        gx, gy, gw, gh = gt
        gt_area = gw * gh
        p_img = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        sim_d = simulate_pipeline(p_img, prof_id)
        hits = []
        for d in sim_d:
            bx, by, bw, bh = d["bbox"]
            xi1, yi1 = max(gx, bx), max(gy, by)
            xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
            if xi2 > xi1 and yi2 > yi1:
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
                hits.append({"bbox": d["bbox"], "cat": d["category"], "cov": round(cov, 4)})
        print(f"  [{cid} {sku} {v}] GT: {gt} -> Kết quả mô phỏng: {hits}")

    # 4. TEST 5 STAINS
    print("\n--- D. KIỂM THỬ TRÊN 5 CA STAIN ---")
    stains = [
        ("STAIN-1", "B1", "left", [556, 656, 51, 46]),
        ("STAIN-2", "B5", "left", [397, 719, 59, 62]),
        ("STAIN-3", "B14", "left", [454, 634, 57, 48]),
        ("STAIN-4", "B21", "left", [493, 681, 64, 64]),
        ("STAIN-5", "B22", "left", [547, 701, 51, 44])
    ]
    for sid, sku, v, gt in stains:
        gx, gy, gw, gh = gt
        gt_area = gw * gh
        p_img = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        sim_d = simulate_pipeline(p_img, prof_id)
        hits = []
        for d in sim_d:
            bx, by, bw, bh = d["bbox"]
            xi1, yi1 = max(gx, bx), max(gy, by)
            xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
            if xi2 > xi1 and yi2 > yi1:
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
                hits.append({"bbox": d["bbox"], "cat": d["category"], "cov": round(cov, 4)})
        print(f"  [{sid} {sku} {v}] GT: {gt} -> Kết quả mô phỏng: {hits}")

if __name__ == "__main__":
    run_cross_simulation()
