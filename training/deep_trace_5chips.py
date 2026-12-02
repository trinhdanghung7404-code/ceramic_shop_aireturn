#!/usr/bin/env python3
"""
Deep Trace Audit for 5 Chip Cases in Case B.
Traces every intermediate variable and every decision gate in core/pipeline.py.
Strictly Read-Only: No changes to core/pipeline.py.
"""

import os
import sys
import json
import torch
import cv2
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id
from core.preprocessor import clean_rembg_image

def deep_trace():
    pipe = ReferencePipeline()
    
    chip_cases = [
        {"id": "CHIP-1", "sku": "B14", "view": "front", "gt_bbox": [360, 95, 25, 22], "desc": "Mẻ vành miệng trái B14"},
        {"id": "CHIP-2", "sku": "B14", "view": "front", "gt_bbox": [514, 60, 67, 166], "desc": "Mẻ miệng ăn sâu xuống cổ bình B14"},
        {"id": "CHIP-3", "sku": "B21", "view": "front", "gt_bbox": [398, 80, 26, 30], "desc": "Mẻ vành miệng B21"},
        {"id": "CHIP-4", "sku": "B22", "view": "front", "gt_bbox": [375, 91, 21, 22], "desc": "Mẻ vành miệng trái B22"},
        {"id": "CHIP-5", "sku": "B22", "view": "left", "gt_bbox": [631, 95, 29, 20], "desc": "Mẻ vành miệng phải B22"}
    ]
    
    detailed_audit = []
    
    print("=" * 100)
    print("CHI TIẾT TRUY VẾT TỪNG GATE CỦA 5 CA CHIP TRONG PIPELINE HIỆN TẠI")
    print("=" * 100)
    
    for case in chip_cases:
        cid = case["id"]
        sku = case["sku"]
        v = case["view"]
        gx, gy, gw, gh = case["gt_bbox"]
        gt_area = gw * gh
        gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
        
        img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        
        # Run inspection
        rep = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0, sobel_threshold=450.0)
        
        # Intermediate maps
        valid_m = pipe.last_debug_maps["valid_inspect_mask"]
        dE_pre = pipe.last_debug_maps["min_dE_pre"]
        dE_post = pipe.last_debug_maps["min_dE_post"]
        art_zone = pipe.last_debug_maps["artwork_zone"]
        
        # Extract inputs for feature calculations
        ret_canvas = clean_rembg_image(img_p, target_size=1024)
        ret_lab = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
        ret_gray = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2GRAY)
        
        prof_p = os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt")
        prof = torch.load(prof_p, map_location="cpu", weights_only=False)
        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]
        ref_edge_tol = prof["edge_tolerance_map"]
        
        # Compute exact warped reference & fg
        ret_bgr, ret_fg, ret_ignore_mask = pipe._extract_foreground_and_glare_mask(ret_canvas)
        M, n_matches = pipe._align_features(ret_bgr, ret_fg, ref_bgr, ref_fg)
        h_r, w_r = ret_bgr.shape[:2]
        if M is not None:
            ref_warped = cv2.warpAffine(ref_bgr, M, (w_r, h_r), borderValue=(255, 255, 255))
            ref_fg_warped = cv2.warpAffine(ref_fg, M, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
        else:
            # Silhouette fallback
            ys_r, xs_r = np.where(ret_fg > 0)
            ys_m, xs_m = np.where(ref_fg > 0)
            ry, rx, rh, rw = ys_m.min(), xs_m.min(), ys_m.max() - ys_m.min(), xs_m.max() - xs_m.min()
            cy, cx, ch, cw = ys_r.min(), xs_r.min(), ys_r.max() - ys_r.min(), xs_r.max() - xs_r.min()
            s_scale = ((float(cw) / float(max(10, rw))) + (float(ch) / float(max(10, rh)))) / 2.0
            dx = float((cx + cw / 2.0) - (rx + rw / 2.0) * s_scale)
            dy = float((cy + ch / 2.0) - (ry + rh / 2.0) * s_scale)
            M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
            ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
            ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)
            
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
        
        dL_map = ret_lab[..., 0] - ref_lab[..., 0]
        da_map = ret_lab[..., 1] - ref_lab[..., 1]
        db_map = ret_lab[..., 2] - ref_lab[..., 2]
        chroma_map = np.sqrt(da_map**2 + db_map**2)
        
        gx_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_ret = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_ret = cv2.magnitude(gx_ret, gy_ret)

        gx_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_ref = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_ref = cv2.magnitude(gx_ref, gy_ref)
        mag_ref_dil = cv2.dilate(mag_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        delta_sobel = np.maximum(0.0, mag_ret - mag_ref_dil)
        
        # DINOv2 delta_f
        rgb_ret = cv2.cvtColor(cv2.resize(ret_bgr, (448, 448), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        rgb_ref = cv2.cvtColor(cv2.resize(ref_warped, (448, 448), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t_ret = pipe.transform(rgb_ret).unsqueeze(0).to(pipe.device)
        t_ref = pipe.transform(rgb_ref).unsqueeze(0).to(pipe.device)
        with torch.no_grad():
            f_ret = pipe.backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0)
            f_ref = pipe.backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
            f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True)
            f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
            delta_f = torch.abs(f_ret - f_ref)
            
        # Re-create binary defects exactly as in pipeline line 440-444
        confirmed_score = dE_post / 100.0
        confirmed_score[~valid_m] = 0.0
        binary_raw = (confirmed_score > 0.15).astype(np.uint8) * 255
        binary_defects = cv2.morphologyEx(binary_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        
        cnts, _ = cv2.findContours(binary_defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        ys_all = np.where(ref_fg_warped > 0)[0]
        y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
        h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else 1024.0
        
        print(f"\n[{cid}] SKU: {sku} - View: {v} - Mô tả: {case['desc']}")
        print(f"  * GT BBox: [{gx}, {gy}, {gw}, {gh}] (Area: {gt_area} px)")
        print(f"  * Vùng kiểm tra hợp lệ (Stage 2 mask): Phủ {float(np.sum(valid_m[gy:gy+gh, gx:gx+gw]))/gt_area*100:.1f}% diện tích GT")
        print(f"  * Tín hiệu vi sai thô Stage 4: max ΔE={dE_pre[gy:gy+gh, gx:gx+gw].max():.2f}, mean={dE_pre[gy:gy+gh, gx:gx+gw].mean():.2f}, px>=25: {int(np.sum(dE_pre[gy:gy+gh, gx:gx+gw] >= 25))}")
        print(f"  * Tín hiệu sau phạt Artwork Stage 5: max ΔE={dE_post[gy:gy+gh, gx:gx+gw].max():.2f}, mean={dE_post[gy:gy+gh, gx:gx+gw].mean():.2f}, px>=25: {int(np.sum(dE_post[gy:gy+gh, gx:gx+gw] >= 25))} (Artwork phủ {float(np.sum(art_zone[gy:gy+gh, gx:gx+gw] > 0))/gt_area*100:.1f}%)")
        
        # Check all contours intersecting or near GT
        cand_list = []
        for c_idx, c in enumerate(cnts):
            cx, cy, cw, ch = cv2.boundingRect(c)
            xi1, yi1 = max(gx, cx), max(gy, cy)
            xi2, yi2 = min(gx + gw, cx + cw), min(gy + gh, cy + ch)
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            
            # If intersecting or close (within 15px)
            dist = np.sqrt(max(0, gx - (cx + cw), cx - (gx + gw))**2 + max(0, gy - (cy + ch), cy - (gy + gh))**2)
            if inter > 0 or dist <= 15.0:
                area = cv2.contourArea(c)
                arc_len = cv2.arcLength(c, False)
                gt_cov = inter / float(gt_area)
                center_in = (cx <= gcx <= cx + cw) and (cy <= gcy <= cy + ch)
                
                c_mask = np.zeros((ch, cw), dtype=np.uint8)
                cv2.drawContours(c_mask, [c - np.array([cx, cy])], -1, 255, -1)
                
                pts_dL = dL_map[cy:cy+ch, cx:cx+cw][c_mask > 0]
                pts_chroma = chroma_map[cy:cy+ch, cx:cx+cw][c_mask > 0]
                pts_sob = delta_sobel[cy:cy+ch, cx:cx+cw][c_mask > 0]
                
                min_dL = float(np.min(pts_dL)) if len(pts_dL) > 0 else 0.0
                mean_dL = float(np.mean(pts_dL)) if len(pts_dL) > 0 else 0.0
                mean_chroma = float(np.mean(pts_chroma)) if len(pts_chroma) > 0 else 0.0
                p95_chroma = float(np.percentile(pts_chroma, 95)) if len(pts_chroma) > 0 else 0.0
                max_sob = float(np.max(pts_sob)) if len(pts_sob) > 0 else 0.0
                p95_sob = float(np.percentile(pts_sob, 95)) if len(pts_sob) > 0 else 0.0
                
                cy_pt = int(np.clip(cy + ch / 2.0, 0, h_r - 1))
                cx_pt = cx + cw / 2.0
                row_pts = np.where(ref_fg_warped[cy_pt] > 0)[0]
                w_vase_y = max(10.0, float(row_pts[-1] - row_pts[0])) if len(row_pts) > 5 else 1024.0
                xl = float(row_pts[0]) if len(row_pts) > 5 else 0.0
                x_norm = float(np.clip((cx_pt - xl) / w_vase_y, 0.0, 1.0))
                y_norm = float(np.clip((cy_pt - y_top) / h_vase, 0.0, 1.0))
                
                roi_art = art_zone[cy:cy+ch, cx:cx+cw][c_mask > 0]
                art_overlap = float(np.count_nonzero(roi_art)) / float(max(1, len(roi_art)))
                
                # Evaluation of each gate in pipeline.py
                # Gate 1: Candidate size
                g1_size_pass = (area >= 35 or (arc_len >= 35 and max(cw, ch) >= 20)) and min(cw, ch) >= 4 and max(cw, ch) >= 10
                
                # Gate 4: Extreme grazing tangent
                g4_grazing_fail = area < 60 and (x_norm <= 0.035 or x_norm >= 0.965)
                
                # Physical primitives
                solidity = float(area) / float(max(1, cw * ch))
                is_fissure_shape = (min(cw, ch) <= 25) or (max(cw, ch) / max(1, min(cw, ch)) >= 1.8) or (solidity <= 0.22 and max(cw, ch) >= 30) or (arc_len >= 45 and area >= 20)
                is_crack = (area >= 18) and (max_sob >= 450.0 and (p95_sob >= 100.0 or min_dL <= -20.0)) and is_fissure_shape
                
                # Line 703: is_chip
                c_area_ok = (25 <= area <= 500)
                c_dark_sob_ok = (min_dL <= -20.0 and p95_sob >= 120.0)
                c_ynorm_ok = (y_norm <= 0.05)
                c_art_ok = (art_overlap < 0.30)
                is_chip_line703 = c_area_ok and c_dark_sob_ok and c_ynorm_ok and c_art_ok
                
                # Gate 6: Extreme vertical rim & table contact boundary ribbons (Lines 706-711)
                is_extreme_vert = (y_norm <= 0.045) or (y_norm >= 0.93)
                is_ribbon = False
                g6_ribbon_killed = False
                if is_extreme_vert:
                    is_ribbon = (ch <= 20 and float(cw)/max(1, ch) >= 2.0) or (ch <= 10 and area <= 300) or area <= 80
                    if is_ribbon and not (is_crack and max_sob >= 450.0 and min_dL <= -35.0):
                        g6_ribbon_killed = True
                
                # Gate 9: Artwork gates
                g9_art_aliasing_fail = (art_overlap > 0.25) and (mean_chroma < 10.0) and not (is_crack and max_sob >= 450.0 and min_dL <= -20.0)
                
                is_solid_stain = (area >= 180) and (min(cw, ch) >= 12) and (solidity >= 0.22) and (mean_chroma >= 12.0)
                is_stain = is_solid_stain or (area >= 80 and mean_chroma >= 11.5 and art_overlap < 0.25 and solidity >= 0.15) or (area >= 35 and mean_chroma >= 15.0 and art_overlap < 0.20 and solidity >= 0.18)
                
                g9_art_suppress_fail = (art_overlap > 0.35) and not is_solid_stain and not (is_crack and max_sob >= 450.0 and min_dL <= -20.0)
                
                # Gate 10: Category gate
                g10_no_cat_killed = not (is_stain or is_crack or is_chip_line703)
                
                # Gate 11: CD-MLP
                scale_x = 448.0 / max(1, w_r)
                scale_y = 448.0 / max(1, h_r)
                cx_dino = int((cx + cw / 2.0) * scale_x)
                cy_dino = int((cy + ch / 2.0) * scale_y)
                c_idx_d = max(0, min(31, cx_dino // 14))
                r_idx_d = max(0, min(31, cy_dino // 14))
                p_idx = r_idx_d * 32 + c_idx_d
                
                with torch.no_grad():
                    p_vec = delta_f[p_idx].unsqueeze(0).to(pipe.device)
                    logits = pipe.defect_head(p_vec)
                    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
                    pred_class = int(np.argmax(probs))
                    
                veto_triggered = (pred_class == 0 or probs[0] > 0.35)
                is_severe_crack = (is_crack and max_sob >= 500.0 and min_dL <= -40.0)
                is_severe_stain = (is_stain and mean_chroma >= 12.0 and min_dL <= -20.0)
                override_eligible = (is_severe_crack or is_severe_stain)
                veto_rejected = veto_triggered and not override_eligible
                
                # Final class assignment
                defect_probs = probs[1:]
                pred_c_def = int(np.argmax(defect_probs)) + 1
                final_cat = "none"
                if is_crack and max_sob >= 450.0 and mean_chroma < 10.0:
                    final_cat = "crack"
                elif is_chip_line703 and cy <= 160 and area <= 500 and not is_crack:
                    final_cat = "chip"
                elif is_stain and mean_chroma >= 10.0:
                    final_cat = "stain"
                else:
                    cat_map = {1: "crack", 2: "chip", 3: "stain"}
                    final_cat = cat_map.get(pred_c_def, "defect")
                    
                cand_info = {
                    "bbox": [cx, cy, cw, ch],
                    "area": area,
                    "arc_len": round(arc_len, 2),
                    "inter_area": inter,
                    "gt_coverage": round(gt_cov, 4),
                    "center_in": center_in,
                    "x_norm": round(x_norm, 4),
                    "y_norm": round(y_norm, 4),
                    "min_dL": round(min_dL, 2),
                    "p95_sob": round(p95_sob, 2),
                    "max_sob": round(max_sob, 2),
                    "mean_chroma": round(mean_chroma, 2),
                    "art_overlap": round(art_overlap, 4),
                    "gates": {
                        "g1_size_pass": bool(g1_size_pass),
                        "g4_grazing_fail": bool(g4_grazing_fail),
                        "c_area_ok": bool(c_area_ok),
                        "c_dark_sob_ok": bool(c_dark_sob_ok),
                        "c_ynorm_ok": bool(c_ynorm_ok),
                        "c_art_ok": bool(c_art_ok),
                        "is_chip_line703": bool(is_chip_line703),
                        "is_crack": bool(is_crack),
                        "is_stain": bool(is_stain),
                        "g6_ribbon_killed": bool(g6_ribbon_killed),
                        "g9_art_aliasing_fail": bool(g9_art_aliasing_fail),
                        "g9_art_suppress_fail": bool(g9_art_suppress_fail),
                        "g10_no_cat_killed": bool(g10_no_cat_killed),
                        "probs": [round(float(p), 4) for p in probs],
                        "pred_class": pred_class,
                        "veto_triggered": bool(veto_triggered),
                        "override_eligible": bool(override_eligible),
                        "veto_rejected": bool(veto_rejected),
                        "final_cat": final_cat
                    }
                }
                cand_list.append(cand_info)
                print(f"  --> Candidate [{cx}, {cy}, {cw}, {ch}]: Area={area}, Cov={gt_cov:.4f}, CenterIn={center_in}, y_norm={y_norm:.4f}")
                print(f"      min_dL={min_dL:.1f}, p95_sob={p95_sob:.1f}, max_sob={max_sob:.1f}, art_overlap={art_overlap:.2f}")
                print(f"      Gate 1 Size: {g1_size_pass} | Line 703 is_chip: {is_chip_line703} (area_ok={c_area_ok}, dark_sob_ok={c_dark_sob_ok}, y_norm_ok={c_ynorm_ok}, art_ok={c_art_ok})")
                print(f"      Gate 6 Ribbon Killed: {g6_ribbon_killed} | Gate 9 Art Fail: {g9_art_aliasing_fail or g9_art_suppress_fail} | Gate 10 No-Cat Killed: {g10_no_cat_killed}")
                print(f"      CD-MLP Probs [Norm, Crack, Chip, Stain]: {[round(float(p), 3) for p in probs]} | Veto Rejected: {veto_rejected} | Final Cat: {final_cat}")
                
        # Also print what final pipeline defects are in the image
        print(f"  * Tổng số defect do pipeline trả về: {len(rep.get('defects', []))}")
        for d in rep.get("defects", []):
            dx, dy, dw, dh = d["bbox"]
            xi1, yi1 = max(gx, dx), max(gy, dy)
            xi2, yi2 = min(gx + gw, dx + dw), min(gy + gh, dy + dh)
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            if inter > 0:
                print(f"    [MATCHED OUTPUT] Box: {d['bbox']}, Cat: {d['category']}, Label: {d['label']}, Cov: {inter/gt_area:.4f}")

    print("\n[AUDIT COMPLETE]")

if __name__ == "__main__":
    deep_trace()
