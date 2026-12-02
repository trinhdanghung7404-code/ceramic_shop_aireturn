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

pipe = ReferencePipeline()

def audit_cracks_and_stains():
    print("=" * 80)
    print("NHIỆM VỤ 2 & 3: KIỂM TOÁN 4 CA CRACK VÀ 5 CA STAIN (CASE B)")
    print("=" * 80)
    
    # 1. NHIỆM VỤ 2: 4 CA CRACK
    crack_cases = [
        {"sku": "B1", "view": "front", "gt": [513, 59, 124, 199], "desc": "Nứt cổ/thân B1"},
        {"sku": "B5", "view": "front", "gt": [512, 60, 164, 193], "desc": "Nứt cổ/thân B5"},
        {"sku": "B21", "view": "front", "gt": [477, 63, 97, 186], "desc": "Nứt cổ/thân B21"},
        {"sku": "B22", "view": "front", "gt": [509, 60, 184, 187], "desc": "Nứt cổ/thân B22"}
    ]
    
    crack_audit = []
    print("\n" + "="*50)
    print("--- PHÂN TÍCH 4 CA CRACK (GIAO THOA VÀNH MIỆNG) ---")
    print("="*50)
    
    for c in crack_cases:
        sku = c["sku"]
        v = c["view"]
        gx, gy, gw, gh = c["gt"]
        gt_area = gw * gh
        
        img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
        
        dE_pre = pipe.last_debug_maps["min_dE_pre"]
        dE_post = pipe.last_debug_maps["min_dE_post"]
        art_zone = pipe.last_debug_maps["artwork_zone"]
        valid_m = pipe.last_debug_maps["valid_inspect_mask"]
        
        # Profile & Warped Reference
        prof = torch.load(os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt"), map_location="cpu", weights_only=False)
        ref_fg = prof["fg_mask"]
        ref_bgr = prof["reference_bgr"]
        
        # Coordinates normalization
        ys_all = np.where(ref_fg > 0)[0]
        y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
        h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else 1024.0
        
        h_r, w_r = dE_pre.shape[:2]
        y_indices = np.arange(h_r)[:, None]
        y_norm_grid = np.repeat(np.clip((y_indices - y_top) / h_vase, 0.0, 1.0), w_r, axis=1)
        
        # Sobel & Lab
        ret_bgr = cv2.imread(img_p)
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        gx_sob = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_sob = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_mag = cv2.magnitude(gx_sob, gy_sob)
        
        ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        dL_map = ret_lab[..., 0] - ref_lab[..., 0]
        
        # GT mask & Rim segment of GT
        gt_mask = np.zeros((h_r, w_r), dtype=bool)
        gt_mask[gy:gy+gh, gx:gx+gw] = True
        
        rim_sub_mask = gt_mask & (y_norm_grid >= 0.03) & (y_norm_grid <= 0.08) & valid_m
        body_sub_mask = gt_mask & (y_norm_grid > 0.08) & valid_m
        
        rim_px = int(np.sum(rim_sub_mask))
        body_px = int(np.sum(body_sub_mask))
        
        # Features in rim portion vs body portion
        dE_rim_max = float(dE_pre[rim_sub_mask].max()) if rim_px > 0 else 0.0
        sob_rim_max = float(sob_mag[rim_sub_mask].max()) if rim_px > 0 else 0.0
        dL_rim_min = float(dL_map[rim_sub_mask].min()) if rim_px > 0 else 0.0
        art_rim_pct = float(np.sum(art_zone[rim_sub_mask] > 0)) / float(max(1, rim_px)) * 100.0
        
        dE_body_max = float(dE_pre[body_sub_mask].max()) if body_px > 0 else 0.0
        sob_body_max = float(sob_mag[body_sub_mask].max()) if body_px > 0 else 0.0
        dL_body_min = float(dL_map[body_sub_mask].min()) if body_px > 0 else 0.0
        art_body_pct = float(np.sum(art_zone[body_sub_mask] > 0)) / float(max(1, body_px)) * 100.0
        
        print(f"\n[{sku} {v}] Crack GT: {c['gt']} ({gt_area} px)")
        print(f"  • Phần tại vành miệng (y_norm 0.03-0.08): {rim_px} px ({rim_px/gt_area*100:.1f}%) | Art phủ: {art_rim_pct:.1f}%")
        print(f"    - dE_max={dE_rim_max:.1f}, sob_max={sob_rim_max:.1f}, min_dL={dL_rim_min:.1f}")
        print(f"  • Phần tại thân bình (y_norm > 0.08): {body_px} px ({body_px/gt_area*100:.1f}%) | Art phủ: {art_body_pct:.1f}%")
        print(f"    - dE_max={dE_body_max:.1f}, sob_max={sob_body_max:.1f}, min_dL={dL_body_min:.1f}")
        print(f"  • Kết quả pipeline hiện tại: {len(res.get('defects', []))} defect(s)")
        for d in res.get("defects", []):
            print(f"    - Box: {d['bbox']}, Cat: {d['category']}, Label: {d['label']}")
            
        crack_audit.append({
            "sku": sku, "view": v, "gt": c["gt"],
            "rim_px": rim_px, "body_px": body_px,
            "rim_dE_max": dE_rim_max, "rim_sob_max": sob_rim_max, "rim_min_dL": dL_rim_min, "rim_art_pct": art_rim_pct,
            "body_dE_max": dE_body_max, "body_sob_max": sob_body_max, "body_min_dL": dL_body_min, "body_art_pct": art_body_pct
        })
        
    # 2. NHIỆM VỤ 3: 5 CA STAIN
    stain_cases = [
        {"sku": "B1", "view": "left", "gt": [556, 656, 51, 46], "status": "MISSED", "desc": "Ố loang B1 left"},
        {"sku": "B5", "view": "left", "gt": [397, 719, 59, 62], "status": "DETECTED", "desc": "Ố loang B5 left"},
        {"sku": "B14", "view": "left", "gt": [454, 634, 57, 48], "status": "DETECTED", "desc": "Ố loang B14 left"},
        {"sku": "B21", "view": "left", "gt": [493, 681, 64, 64], "status": "DETECTED", "desc": "Ố loang B21 left"},
        {"sku": "B22", "view": "left", "gt": [547, 701, 51, 44], "status": "MISSED", "desc": "Ố loang B22 left"}
    ]
    
    stain_audit = []
    print("\n" + "="*50)
    print("--- PHÂN TÍCH 5 CA STAIN (ĐẶC BIỆT 2 CA BỊ SÓT B1 VÀ B22) ---")
    print("="*50)
    
    for s in stain_cases:
        sku = s["sku"]
        v = s["view"]
        gx, gy, gw, gh = s["gt"]
        gt_area = gw * gh
        
        img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
        
        dE_pre = pipe.last_debug_maps["min_dE_pre"]
        dE_post = pipe.last_debug_maps["min_dE_post"]
        art_zone = pipe.last_debug_maps["artwork_zone"]
        valid_m = pipe.last_debug_maps["valid_inspect_mask"]
        
        roi_pre = dE_pre[gy:gy+gh, gx:gx+gw]
        roi_post = dE_post[gy:gy+gh, gx:gx+gw]
        roi_art = art_zone[gy:gy+gh, gx:gx+gw]
        roi_valid = valid_m[gy:gy+gh, gx:gx+gw]
        
        # Lab & Chroma
        ret_bgr = cv2.imread(img_p)
        prof = torch.load(os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt"), map_location="cpu", weights_only=False)
        ref_bgr = prof["reference_bgr"]
        
        ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        da = ret_lab[gy:gy+gh, gx:gx+gw, 1] - ref_lab[gy:gy+gh, gx:gx+gw, 1]
        db = ret_lab[gy:gy+gh, gx:gx+gw, 2] - ref_lab[gy:gy+gh, gx:gx+gw, 2]
        chroma = np.sqrt(da**2 + db**2)
        
        # Check binary defects
        confirmed_score = np.clip((dE_post - 25.0) / 25.0, 0.0, 1.0)
        confirmed_score[~valid_m] = 0.0
        bin_raw = (confirmed_score > 0.15).astype(np.uint8) * 255
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        bin_closed = cv2.morphologyEx(bin_raw, cv2.MORPH_CLOSE, kernel_close)
        
        cnts, _ = cv2.findContours(bin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands_gt = []
        for c in cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            xi1, yi1 = max(gx, bx), max(gy, by)
            xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
            if xi2 > xi1 and yi2 > yi1:
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
                area = cv2.contourArea(c)
                cands_gt.append({"bbox": [bx, by, bw, bh], "area": area, "cov": cov})
                
        # Check pipeline output intersecting GT
        final_hits = []
        for d in res.get("defects", []):
            dx, dy, dw, dh = d["bbox"]
            xi1, yi1 = max(gx, dx), max(gy, dy)
            xi2, yi2 = min(gx+gw, dx+dw), min(gy+gh, dy+dh)
            if xi2 > xi1 and yi2 > yi1:
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
                final_hits.append({"bbox": d["bbox"], "cat": d["category"], "cov": round(cov, 4)})
                
        print(f"\n[{sku} {v}] Stain GT: {s['gt']} (Trạng thái: {s['status']}) - {s['desc']}")
        print(f"  • Mask hợp lệ: {int(np.sum(roi_valid))}/{gt_area} ({float(np.sum(roi_valid))/gt_area*100:.1f}%) | Art phủ: {float(np.sum(roi_art>0))/gt_area*100:.1f}%")
        print(f"  • Tín hiệu thô dE_pre: max={roi_pre.max():.2f}, mean={roi_pre.mean():.2f}, px>=25: {int(np.sum(roi_pre>=25.0))}")
        print(f"  • Tín hiệu sau phạt dE_post: max={roi_post.max():.2f}, mean={roi_post.mean():.2f}, px>=25: {int(np.sum(roi_post>=25.0))}")
        print(f"  • Chroma vi sai: max={chroma.max():.2f}, mean={chroma.mean():.2f}")
        print(f"  • Số contour sinh ra trong GT: {len(cands_gt)} -> {cands_gt}")
        print(f"  • Pipeline output: {final_hits}")
        
        stain_audit.append({
            "sku": sku, "view": v, "gt": s["gt"], "status": s["status"],
            "valid_pct": float(np.sum(roi_valid))/gt_area*100,
            "art_pct": float(np.sum(roi_art>0))/gt_area*100,
            "dE_pre_max": float(roi_pre.max()), "dE_pre_ge25": int(np.sum(roi_pre>=25.0)),
            "dE_post_max": float(roi_post.max()), "dE_post_ge25": int(np.sum(roi_post>=25.0)),
            "chroma_max": float(chroma.max()), "chroma_mean": float(chroma.mean()),
            "cands_in_gt": cands_gt, "final_hits": final_hits
        })
        
    out_json = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "crack_stain_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"cracks": crack_audit, "stains": stain_audit}, f, indent=2, ensure_ascii=False)
    print(f"\n[XONG] Đã lưu kết quả Crack & Stain vào: {out_json}")

if __name__ == "__main__":
    audit_cracks_and_stains()
