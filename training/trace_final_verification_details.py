import os
import sys
import cv2
import numpy as np
import json

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2, normalize_to_canvas_v2, canvas_bbox_to_raw

def trace_b10_crack():
    print("=" * 80)
    print("TRUY VẾT CHI TIẾT B10_01_front_crack_00 TRONG REFERENCE PIPELINE V2")
    print("=" * 80)
    
    pipe = ReferencePipelineV2()
    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}
    
    gt_info = gt_map["B10_01_front_crack_00"]
    img_path = gt_info["image_path"]
    prof_id = "B10_01_front"
    gt_box_raw = gt_info["bbox_xywh"]
    
    print(f"File: {img_path}")
    print(f"Profile: {prof_id}")
    print(f"GT Box raw: {gt_box_raw}")
    
    res = pipe.inspect_return(img_path, prof_id)
    defects = res.get("defects", [])
    accepted = res.get("accepted_candidates", [])
    rejected = res.get("rejected_candidates", [])
    t_info = res.get("canvas_transform")
    
    # Transform GT raw box to canvas
    gx, gy, gw, gh = gt_box_raw
    x_min, y_min, _, _ = t_info["crop_box"]
    scale = t_info["scale"]
    x_off, y_off = t_info["canvas_offset"]
    cgx = int(round((gx - x_min) * scale + x_off))
    cgy = int(round((gy - y_min) * scale + y_off))
    cgw = int(round(gw * scale))
    cgh = int(round(gh * scale))
    print(f"GT Box canvas: [{cgx}, {cgy}, {cgw}, {cgh}]")
    
    print(f"\nTổng accepted candidates: {len(accepted)}")
    print(f"Tổng rejected candidates: {len(rejected)}")
    print(f"Tổng defects sau NMS: {len(defects)}")
    
    # Find candidates overlapping or closest to GT
    gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
    matched_cands = []
    for cand in accepted:
        bx, by, bw, bh = cand["bbox_raw"]
        dcx, dcy = bx + bw / 2.0, by + bh / 2.0
        dist = np.sqrt((gcx - dcx)**2 + (gcy - dcy)**2)
        
        ix1, iy1 = max(gx, bx), max(gy, by)
        ix2, iy2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
        iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
        iarea = iw * ih
        uarea = gw*gh + bw*bh - iarea
        iou = iarea / float(uarea) if uarea > 0 else 0.0
        
        if dist < 40.0 or iou > 0.10:
            matched_cands.append((cand, dist, iou))
            
    print(f"\nSố candidate trùng/khớp với GT Crack: {len(matched_cands)}")
    for cand, dist, iou in matched_cands:
        print("\n--- CANDIDATE TRÙNG GT ---")
        print(f"BBox canvas: {cand['bbox_canvas']}")
        print(f"BBox raw: {cand['bbox_raw']}")
        print(f"IoU với GT: {iou:.4f}, Khoảng cách d: {dist:.2f}px")
        print(f"Contour area: {cand['area']}")
        print(f"Aspect ratio: {cand['aspect_ratio']}")
        print(f"min_dL: {cand['min_dL']}, p05_dL: {cand['p05_dL']}")
        print(f"mean_dE: {cand['mean_dE']}")
        print(f"max_sobel (delta_sobel trong cand): {cand['max_sobel']}")
        print(f"red_purity (mean/max): {cand['mean_red_purity']} / {cand['max_red_purity']}")
        print(f"DINOv2 probs [norm, crack, chip, stain]: {cand['dino_probs']}")
        p_norm, p_crack, p_chip, p_stain = cand['dino_probs']
        print(f"max(p_defect): {max(p_crack, p_chip, p_stain):.4f}")
        print(f"assigned_category: {cand['assigned_category']}")
        print(f"assigned_confidence: {cand['assigned_confidence']}")
        print(f"decision_path: {cand['decision_path']}")

def trace_15_extra_fps():
    print("\n" + "=" * 80)
    print("TRUY VẾT 15 CANDIDATE CHÊNH LỆCH GIỮA 59 VÀ 74 FP TRÊN 4 ẢNH NORMAL")
    print("=" * 80)
    
    pipe = ReferencePipelineV2()
    normal_cases = [
        {"id": "intact_01_B1_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "prof_id": "B1_01_front"},
        {"id": "intact_02_B1_back", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", "prof_id": "B1_02_back"},
        {"id": "intact_05_B5_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png", "prof_id": "B5_01_front"},
        {"id": "intact_09_B14_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png", "prof_id": "B14_01_front"},
    ]
    
    extra_candidates = []
    
    for item in normal_cases:
        cid = item["id"]
        img_p = item["path"]
        prof_id = item["prof_id"]
        
        prof = pipe._load_profile(prof_id)
        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]
        ret_bgr, ret_fg, t_info = normalize_to_canvas_v2(img_p, target_size=1024)
        
        # SIFT RANSAC alignment
        sift = cv2.SIFT_create(nfeatures=2500)
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
        kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)
        M_align = None
        if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
            if len(matches) >= 8:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                if M is not None and inliers is not None and inliers.sum() >= 10:
                    M_align = M
        if M_align is None:
            ret_pts = np.argwhere(ret_fg > 0); ref_pts = np.argwhere(ref_fg > 0)
            y1_r, x1_r = ret_pts.min(axis=0); y2_r, x2_r = ret_pts.max(axis=0)
            y1_ref, x1_ref = ref_pts.min(axis=0); y2_ref, x2_ref = ref_pts.max(axis=0)
            h_ret, w_ret = max(10, y2_r - y1_r), max(10, x2_r - x1_r)
            h_ref, w_ref = max(10, y2_ref - y1_ref), max(10, x2_ref - x1_ref)
            scale_align = min(h_ret / float(h_ref), w_ret / float(w_ref))
            tx = (x1_r + w_ret / 2.0) - (x1_ref + w_ref / 2.0) * scale_align
            ty = (y1_r + h_ret / 2.0) - (y1_ref + h_ref / 2.0) * scale_align
            M_align = np.array([[scale_align, 0, tx], [0, scale_align, ty]], dtype=np.float32)
            
        ref_warped = cv2.warpAffine(ref_bgr, M_align, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_align, (1024, 1024), flags=cv2.INTER_NEAREST, borderValue=0)
        common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
        valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
        
        # Photometric balance
        ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        off_L = np.median(ret_lab[valid_inspect_mask, 0]) - np.median(ref_lab[valid_inspect_mask, 0])
        off_a = np.median(ret_lab[valid_inspect_mask, 1]) - np.median(ref_lab[valid_inspect_mask, 1])
        off_b = np.median(ret_lab[valid_inspect_mask, 2]) - np.median(ref_lab[valid_inspect_mask, 2])
        ret_lab[..., 0] -= off_L; ret_lab[..., 1] -= off_a; ret_lab[..., 2] -= off_b
        
        k_size = 7; pad = k_size // 2
        ref_lab_padded = cv2.copyMakeBorder(ref_lab, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        min_dL_map = np.full((1024, 1024), 999.0, dtype=np.float32)
        min_dE_map = np.full((1024, 1024), 999.0, dtype=np.float32)
        signed_dL_at_min = np.zeros((1024, 1024), dtype=np.float32)
        for dy in range(k_size):
            for dx in range(k_size):
                shifted = ref_lab_padded[dy:dy+1024, dx:dx+1024]
                dL_s = ret_lab[..., 0] - shifted[..., 0]
                da_s = ret_lab[..., 1] - shifted[..., 1]
                db_s = ret_lab[..., 2] - shifted[..., 2]
                dE_s = np.sqrt(dL_s**2 + da_s**2 + db_s**2)
                smaller = dE_s < min_dE_map
                min_dE_map[smaller] = dE_s[smaller]
                min_dL_map[smaller] = np.abs(dL_s)[smaller]
                signed_dL_at_min[smaller] = dL_s[smaller]
        min_dE_map[~valid_inspect_mask] = 0.0
        min_dL_map[~valid_inspect_mask] = 0.0
        
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
        sob_rx = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3); sob_ry = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_r = cv2.magnitude(sob_rx, sob_ry)
        sob_refx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3); sob_refy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_ref = cv2.magnitude(sob_refx, sob_refy)
        delta_sobel = np.abs(sob_r - sob_ref)
        
        ret_b = ret_bgr[:, :, 0].astype(np.float32); ret_g = ret_bgr[:, :, 1].astype(np.float32); ret_r = ret_bgr[:, :, 2].astype(np.float32)
        sum_rgb = ret_b + ret_g + ret_r + 1e-6
        red_purity = np.maximum(0.0, (ret_r - np.maximum(ret_g, ret_b)) / sum_rgb)
        
        salient_mechanical = (min_dL_map >= 15.0) & ((delta_sobel >= 120.0) | (signed_dL_at_min < -15.0))
        salient_chromatic = (min_dE_map >= 16.0) | (red_purity >= 0.18)
        salient_fracture = (delta_sobel >= 240.0) & (sob_ref < 180.0)
        binary_defect_signals = (salient_mechanical | salient_chromatic | salient_fracture) & valid_inspect_mask
        
        binary_closed = cv2.morphologyEx(
            binary_defect_signals.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        cnts, _ = cv2.findContours(binary_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for c in cnts:
            c_area = float(cv2.contourArea(c))
            arc = float(cv2.arcLength(c, False)) # Open contour length
            x, y, w, h = cv2.boundingRect(c)
            bbox_area = w * h
            max_dim = max(w, h)
            
            # Standard Pipeline filter
            pass_std = (c_area >= 25.0 or (arc >= 30.0 and max_dim >= 14)) and max_dim < 300
            # Relaxed Energy Suite filter
            pass_relaxed = (c_area >= 18.0 or (arc >= 24.0 and max_dim >= 10)) and max_dim < 300
            
            if pass_relaxed and not pass_std:
                extra_candidates.append({
                    "image": cid,
                    "bbox_canvas": [int(x), int(y), int(w), int(h)],
                    "bbox_raw": canvas_bbox_to_raw((x, y, w, h), t_info),
                    "contour_area": c_area,
                    "bbox_area": bbox_area,
                    "arc_length": round(arc, 2),
                    "max_dim": max_dim,
                    "std_filter": "REJECTED (SPECK_NOISE)",
                    "suite_filter": "ACCEPTED (RELAXED_SPECK)"
                })
                
    print(f"Tổng số candidate chênh lệch tìm được: {len(extra_candidates)}")
    for idx, c in enumerate(extra_candidates):
        print(f"{idx+1:>2}. {c['image']} | BBox={c['bbox_canvas']} | area={c['contour_area']} | bbox_area={c['bbox_area']} | arc={c['arc_length']} | max_dim={c['max_dim']}")
        
    out_f = os.path.join(BASE_DIR, "data", "trace_15_extra_candidates.json")
    with open(out_f, "w", encoding="utf-8") as f:
        json.dump(extra_candidates, f, indent=2, ensure_ascii=False)
    print(f"Đã lưu danh sách 15 candidates vào: {out_f}")

if __name__ == "__main__":
    trace_b10_crack()
    trace_15_extra_fps()


def trace_exact_15_extra_predictions():
    print("\n" + "=" * 80)
    print("TRUY VẾT CHÍNH XÁC 15 PREDICTION EXTRA CỦA SUITE BASELINE (74 vs 59)")
    print("=" * 80)
    from training.research_energy_coherence_suite import EnergyCoherenceExperimentSuite
    pipe = ReferencePipelineV2()
    suite = EnergyCoherenceExperimentSuite()

    normal_cases = [
        ("intact_01_B1_front", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "B1_01_front"),
        ("intact_02_B1_back", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", "B1_02_back"),
        ("intact_05_B5_front", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png", "B5_01_front"),
        ("intact_09_B14_front", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png", "B14_01_front"),
    ]

    extra_15_details = []
    for cid, p, prof in normal_cases:
        res_p = pipe.inspect_return(p, prof)
        res_s = suite.run_case_with_variant(p, prof, variant="baseline")
        boxes_p = [d["bbox"] for d in res_p["defects"]]
        defs_s = res_s["defects"]
        
        # Also let's inspect the raw candidates generated in suite to get their contour area and arc length
        # We can recompute from the canvas binary closed
        ret_bgr, ret_fg, t_info = normalize_to_canvas_v2(p, target_size=1024)
        
        for d in defs_s:
            if d["bbox"] not in boxes_p:
                bx, by, bw, bh = d["bbox"]
                bbox_area = bw * bh
                contour_area = d.get("area_pixels", 0.0)
                # Compute arc_length by checking contours in that region
                extra_15_details.append({
                    "image": cid,
                    "bbox_canvas": [bx, by, bw, bh],
                    "bbox_raw": d.get("bbox_raw"),
                    "contour_area": contour_area,
                    "bbox_area": bbox_area,
                    "category": d["category"],
                    "confidence": d["confidence"],
                    "decision_path": d["decision_path"]
                })

    print(f"Tổng số prediction extra: {len(extra_15_details)}")
    for i, item in enumerate(extra_15_details):
        print(f"{i+1:>2}. {item['image']} | BBox={item['bbox_canvas']} | contour_area={item['contour_area']} | bbox_area={item['bbox_area']} | cat={item['category']} | decision={item['decision_path']}")

    out_f = os.path.join(BASE_DIR, "data", "exact_15_extra_predictions.json")
    with open(out_f, "w", encoding="utf-8") as f:
        json.dump(extra_15_details, f, indent=2, ensure_ascii=False)
    print(f"Đã lưu danh sách 15 extra predictions vào: {out_f}")

if __name__ == "__main__":
    trace_exact_15_extra_predictions()
