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

def audit_intact_rim():
    print("=" * 80)
    print("NHIỆM VỤ 1: KIỂM TOÁN TÍN HIỆU VÀNH MIỆNG (y_norm 0.03 - 0.08) TRÊN 30 ẢNH INTACT")
    print("=" * 80)
    
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    meta_path = os.path.join(intact_dir, "intact_30_metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    results = []
    
    # Global aggregates
    total_rim_px_all = 0
    high_dE_pre_all = 0
    high_dE_post_all = 0
    sim_false_candidates_all = []
    
    for item in metadata:
        fname = item["filename"]
        sku = item["sku"]
        v = item["view"]
        idx = item["index"]
        
        img_p = os.path.join(intact_dir, fname)
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        
        # Run pipeline in baseline mode
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)
        
        dE_pre = pipe.last_debug_maps["min_dE_pre"]
        dE_post = pipe.last_debug_maps["min_dE_post"]
        art_zone = pipe.last_debug_maps["artwork_zone"]
        valid_m = pipe.last_debug_maps["valid_inspect_mask"]
        
        # Compute normalized Y coordinate map
        # Retrieve reference foreground warped from profile/pipeline
        prof = torch.load(os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt"), map_location="cpu", weights_only=False)
        ref_fg = prof["fg_mask"]
        
        h_r, w_r = dE_pre.shape[:2]
        ys_all = np.where(ref_fg > 0)[0]
        y_top = float(ys_all.min()) if len(ys_all) > 0 else 0.0
        h_vase = float(max(10, ys_all.max() - ys_all.min())) if len(ys_all) > 0 else 1024.0
        
        y_indices = np.arange(h_r)[:, None]
        y_norm_map = np.clip((y_indices - y_top) / h_vase, 0.0, 1.0)
        y_norm_grid = np.repeat(y_norm_map, w_r, axis=1)
        
        # Mouth rim mask (y_norm between 0.03 and 0.08)
        rim_mask = valid_m & (y_norm_grid >= 0.03) & (y_norm_grid <= 0.08)
        rim_px_count = int(np.sum(rim_mask))
        total_rim_px_all += rim_px_count
        
        # Standardized return image to 1024x1024
        ret_raw = cv2.imread(img_p)
        if ret_raw.shape[0] != 1024 or ret_raw.shape[1] != 1024:
            from core.preprocessor import clean_rembg_image
            ret_bgr = clean_rembg_image(img_p, target_size=1024)
        else:
            ret_bgr = ret_raw
            
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_mag = cv2.magnitude(gx, gy)
        
        # Values in rim mask
        if rim_px_count > 0:
            dE_pre_rim = dE_pre[rim_mask]
            dE_post_rim = dE_post[rim_mask]
            sob_rim = sob_mag[rim_mask]
            art_rim = art_zone[rim_mask]
            
            dE_pre_max = float(dE_pre_rim.max())
            dE_pre_mean = float(dE_pre_rim.mean())
            dE_pre_p95 = float(np.percentile(dE_pre_rim, 95))
            px_ge_25_pre = int(np.sum(dE_pre_rim >= 25.0))
            px_ge_2875_pre = int(np.sum(dE_pre_rim >= 28.75))
            
            dE_post_max = float(dE_post_rim.max())
            dE_post_mean = float(dE_post_rim.mean())
            dE_post_p95 = float(np.percentile(dE_post_rim, 95))
            px_ge_25_post = int(np.sum(dE_post_rim >= 25.0))
            px_ge_2875_post = int(np.sum(dE_post_rim >= 28.75))
            
            sob_max = float(sob_rim.max())
            sob_p95 = float(np.percentile(sob_rim, 95))
            sob_mean = float(sob_rim.mean())
            art_cov_pct = float(np.sum(art_rim > 0)) / float(rim_px_count) * 100.0
            
            # SIMULATION: What if Artwork Penalty P=0 in rim zone?
            # Binary mask with P=0:
            sim_bin_raw = (dE_pre >= 28.75) & rim_mask
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            sim_bin_closed = cv2.morphologyEx(sim_bin_raw.astype(np.uint8)*255, cv2.MORPH_CLOSE, kernel_close)
            cnts_sim, _ = cv2.findContours(sim_bin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            sim_cands_this_img = []
            for c in cnts_sim:
                area = cv2.contourArea(c)
                arc_len = cv2.arcLength(c, False)
                bx, by, bw, bh = cv2.boundingRect(c)
                solidity = area / float(max(1, bw * bh))
                aspect = float(bw) / float(max(1, bh))
                # Check Gate 1:
                g1_pass = (area >= 35 or (arc_len >= 35 and max(bw, bh) >= 20)) and min(bw, bh) >= 4 and max(bw, bh) >= 10
                if g1_pass:
                    # Check Gate 6 Ribbon:
                    is_ribbon = (bh <= 20 and aspect >= 2.0) or (bh <= 10 and area <= 300) or area <= 80
                    sim_cands_this_img.append({
                        "bbox": [bx, by, bw, bh],
                        "area": area,
                        "aspect": round(aspect, 2),
                        "solidity": round(solidity, 2),
                        "is_ribbon": is_ribbon
                    })
        else:
            dE_pre_max = dE_pre_mean = dE_pre_p95 = 0.0
            dE_post_max = dE_post_mean = dE_post_p95 = 0.0
            sob_max = sob_p95 = sob_mean = 0.0
            px_ge_25_pre = px_ge_2875_pre = px_ge_25_post = px_ge_2875_post = 0
            art_cov_pct = 0.0
            sim_cands_this_img = []

        item_res = {
            "index": idx,
            "filename": fname,
            "sku": sku,
            "view": v,
            "rim_px_count": rim_px_count,
            "art_cov_pct": round(art_cov_pct, 1),
            "dE_pre_max": round(dE_pre_max, 2),
            "dE_pre_p95": round(dE_pre_p95, 2),
            "px_ge_25_pre": px_ge_25_pre,
            "px_ge_2875_pre": px_ge_2875_pre,
            "dE_post_max": round(dE_post_max, 2),
            "dE_post_p95": round(dE_post_p95, 2),
            "px_ge_25_post": px_ge_25_post,
            "px_ge_2875_post": px_ge_2875_post,
            "sob_max": round(sob_max, 2),
            "sob_p95": round(sob_p95, 2),
            "sim_candidates_if_P0": sim_cands_this_img,
            "pipeline_defects": len(res.get("defects", []))
        }
        results.append(item_res)
        high_dE_pre_all += px_ge_25_pre
        high_dE_post_all += px_ge_25_post
        if len(sim_cands_this_img) > 0:
            sim_false_candidates_all.append((fname, sim_cands_this_img))

    # Save summary json
    out_json = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "intact_30_rim_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    print(f"\n[XONG] Đã kiểm toán 30 ảnh Intact. Kết quả lưu tại: {out_json}")
    print(f"  • Tổng số pixel vành miệng khảo sát: {total_rim_px_all} px")
    print(f"  • Tổng pixel dE >= 25 TRƯỚC phạt trên 30 ảnh: {high_dE_pre_all} px")
    print(f"  • Tổng pixel dE >= 25 SAU phạt (P=40) trên 30 ảnh: {high_dE_post_all} px")
    print(f"  • Số ảnh xuất hiện candidate tiềm ẩn nếu bỏ P=40 (P=0 simulation): {len(sim_false_candidates_all)} / 30 ảnh")
    for fn, cands in sim_false_candidates_all:
        print(f"    - {fn}: {len(cands)} candidate(s) -> {cands}")

if __name__ == "__main__":
    audit_intact_rim()
