#!/usr/bin/env python3
"""
Factorial Experiment 4x3: Local Search Window (K in {1, 3, 5, 7}) vs. Artwork Penalty (in {0.0, 20.0, 40.0})
Evaluates:
- Case B Defective Dataset (20 images across B1, B5, B14, B21, B22 with 14 GT defects)
- Focal Defect 242 (B20 front crack, Canvas GT: [622, 626, 18, 68])
- Focal Defect 362 (B6 front crack, Canvas GT: [307, 396, 51, 77])
- 30 Intact Negative Control Benchmark Images
- Artwork Pixel Leakage Analysis on Intact Artwork Vases

Includes strict spatial matching (Coverage >= 0.35 AND Center-in-Box) and legacy (inter > 0) matching.
"""

import os
import sys
import json
import time
import numpy as np
import cv2
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id
from core.preprocessor import clean_rembg_image

def match_gt_candidates(gt_defects, detected_candidates, strict_cov_threshold=0.35):
    """
    Computes bipartite / greedy matching between GT defects and detected candidates.
    Conditions for strict match:
      1. Coverage_GT = Area(Candidate \cap GT) / Area(GT) >= strict_cov_threshold (0.35)
      2. Center(GT) in Candidate BBox
    
    Also computes legacy match:
      Area(Candidate \cap GT) > 0
    """
    pairs = []
    for g_idx, gt in enumerate(gt_defects):
        gx, gy, gw, gh = gt['bbox']
        g_area = float(gw * gh)
        gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
        g_cat = gt.get('category', '').lower()
        
        for c_idx, cand in enumerate(detected_candidates):
            cx, cy, cw, ch = cand['bbox']
            c_area = float(cw * ch)
            c_cat = cand.get('category', cand.get('label', '')).lower()
            if 'crack' in c_cat: c_cat = 'crack'
            elif 'chip' in c_cat: c_cat = 'chip'
            elif 'stain' in c_cat: c_cat = 'stain'
            
            xi1 = max(gx, cx)
            yi1 = max(gy, cy)
            xi2 = min(gx + gw, cx + cw)
            yi2 = min(gy + gh, cy + ch)
            inter = max(0.0, float(xi2 - xi1)) * max(0.0, float(yi2 - yi1))
            
            gt_cov = inter / max(1e-6, g_area)
            iou = inter / max(1e-6, g_area + c_area - inter)
            center_in = (cx <= gcx <= cx + cw) and (cy <= gcy <= cy + ch)
            
            is_strict = (gt_cov >= strict_cov_threshold) and center_in
            is_legacy = (inter > 0.0)
            
            if is_strict:
                status = "MATCHED_STRICT"
            elif center_in and gt_cov < strict_cov_threshold:
                status = "REJECTED_COVERAGE_LOW"
            elif not center_in and gt_cov >= strict_cov_threshold:
                status = "REJECTED_CENTER_OUTSIDE"
            elif is_legacy:
                status = "REJECTED_LOOSE_OVERLAP_ONLY"
            else:
                status = "NO_INTERSECTION"
                
            pairs.append({
                "g_idx": g_idx,
                "c_idx": c_idx,
                "gt_cat": g_cat,
                "cand_cat": c_cat,
                "inter_area": inter,
                "gt_coverage": float(round(gt_cov, 4)),
                "iou": float(round(iou, 4)),
                "center_in_candidate": bool(center_in),
                "is_strict_match": bool(is_strict),
                "is_legacy_match": bool(is_legacy),
                "match_status": status,
                "gt_bbox": [int(gx), int(gy), int(gw), int(gh)],
                "cand_bbox": [int(cx), int(cy), int(cw), int(ch)]
            })

    # Greedy assignment for strict matches (sorted by gt_coverage descending)
    strict_pairs_sorted = sorted([p for p in pairs if p["is_strict_match"]], key=lambda x: x["gt_coverage"], reverse=True)
    assigned_gt_strict = set()
    assigned_cand_strict = set()
    matched_strict = []
    for p in strict_pairs_sorted:
        if p["g_idx"] not in assigned_gt_strict and p["c_idx"] not in assigned_cand_strict:
            assigned_gt_strict.add(p["g_idx"])
            assigned_cand_strict.add(p["c_idx"])
            matched_strict.append(p)

    # Greedy assignment for legacy matches (sorted by inter_area descending)
    legacy_pairs_sorted = sorted([p for p in pairs if p["is_legacy_match"]], key=lambda x: x["inter_area"], reverse=True)
    assigned_gt_legacy = set()
    assigned_cand_legacy = set()
    matched_legacy = []
    for p in legacy_pairs_sorted:
        if p["g_idx"] not in assigned_gt_legacy and p["c_idx"] not in assigned_cand_legacy:
            assigned_gt_legacy.add(p["g_idx"])
            assigned_cand_legacy.add(p["c_idx"])
            matched_legacy.append(p)

    return {
        "matched_strict": matched_strict,
        "matched_legacy": matched_legacy,
        "all_pairs": pairs,
        "strict_hit_count": len(matched_strict),
        "legacy_hit_count": len(matched_legacy)
    }

def main():
    print("=" * 80)
    print("=== THÍ NGHIỆM 2: FACTORIAL EXPERIMENT 4x3 LOCAL SEARCH vs. ARTWORK PENALTY ===")
    print("=" * 80)
    start_time = time.time()

    pipe = ReferencePipeline()
    uploads_dir = os.path.join(BASE_DIR, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    # 1. Nạp danh mục 20 ảnh Case B Defective
    skus_test = ["B1", "B5", "B14", "B21", "B22"]
    views_4 = ["front", "back", "left", "right"]
    case_b_dataset = []

    for sku in skus_test:
        dir_sku = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective")
        for v in views_4:
            p_img = os.path.join(dir_sku, f"{v}.png")
            cand_rep = [f for f in os.listdir(dir_sku) if f.endswith("_report.json") and v in f]
            gt_defects = []
            if cand_rep:
                with open(os.path.join(dir_sku, cand_rep[0]), "r", encoding="utf-8") as f:
                    rep = json.load(f)
                    gt_defects = rep.get("defects", [])
            if os.path.exists(p_img):
                case_b_dataset.append({
                    "sku": sku,
                    "view": v,
                    "img_path": p_img,
                    "gt_defects": gt_defects
                })

    total_gt_case_b = sum(len(d["gt_defects"]) for d in case_b_dataset)
    print(f"[DATASET] Case B: {len(case_b_dataset)} ảnh, tổng cộng {total_gt_case_b} GT defects.")

    # 2. Nạp danh mục 30 ảnh Intact Benchmark
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    intact_meta_path = os.path.join(intact_dir, "intact_30_metadata.json")
    with open(intact_meta_path, "r", encoding="utf-8") as f:
        intact_metadata = json.load(f)

    intact_dataset = []
    for item in intact_metadata:
        p_img = os.path.join(intact_dir, item["filename"])
        if os.path.exists(p_img):
            intact_dataset.append({
                "sku": item["sku"],
                "view": item["view"],
                "img_path": p_img,
                "filename": item["filename"]
            })
    print(f"[DATASET] Intact Benchmark: {len(intact_dataset)} ảnh đối chứng.")

    # 3. Định nghĩa 2 ca kiểm tra trọng điểm
    focal_cases = [
        {
            "id": "defect_242_B20",
            "name": "Defect 242 (B20 Front Crack)",
            "sku": "B20",
            "view": "front",
            "img_path": os.path.join(BASE_DIR, "data", "focal_cases", "defect_242_B20_01_front_crack_01.png"),
            "canvas_gt_bbox": [622, 626, 18, 68],
            "raw_gt_bbox": [380, 576, 18, 68],
            "category": "crack"
        },
        {
            "id": "defect_362_B6",
            "name": "Defect 362 (B6 Front Crack)",
            "sku": "B6",
            "view": "front",
            "img_path": os.path.join(BASE_DIR, "data", "focal_cases", "defect_362_B6_01_front_crack_01.png"),
            "canvas_gt_bbox": [307, 396, 51, 77],
            "raw_gt_bbox": [118, 345, 51, 76],
            "category": "crack"
        }
    ]

    # Grid 4x3: Chạy Baseline K7_P40 trước tiên để kiểm chứng đối chiếu khoa học (Condition 5)
    k_values = [1, 3, 5, 7]
    penalty_values = [0.0, 20.0, 40.0]

    all_configs = [{"k": 7, "penalty": 40.0, "name": "K7_P40_Baseline"}]
    for k in k_values:
        for p in penalty_values:
            if k == 7 and p == 40.0:
                continue
            all_configs.append({"k": k, "penalty": p, "name": f"K{k}_P{int(p)}"})

    results = {}

    for cfg_idx, cfg in enumerate(all_configs):
        k = cfg["k"]
        penalty = cfg["penalty"]
        cfg_name = cfg["name"]
        print("\n" + "=" * 60)
        print(f"[{cfg_idx + 1}/12] CHẠY CẤU HÌNH: {cfg_name} (Local Search K={k}x{k}, Artwork Penalty={penalty})")
        print("=" * 60)

        cfg_res = {
            "config": {"k": k, "penalty": penalty, "name": cfg_name},
            "case_b": {
                "strict": {
                    "total_detected": 0,
                    "anomaly_recall": 0.0,
                    "classification_recall": 0.0,
                    "per_class_gt": {"crack": 0, "chip": 0, "stain": 0},
                    "per_class_anomaly_hit": {"crack": 0, "chip": 0, "stain": 0},
                    "per_class_class_hit": {"crack": 0, "chip": 0, "stain": 0}
                },
                "legacy": {
                    "total_detected": 0,
                    "defect_recall": 0.0,
                    "per_class_gt": {"crack": 0, "chip": 0, "stain": 0},
                    "per_class_hit": {"crack": 0, "chip": 0, "stain": 0}
                },
                "per_image_results": []
            },
            "intact_benchmark": {
                "total_images": len(intact_dataset),
                "false_alarm_images": 0,
                "false_alarm_image_rate": 0.0,
                "total_false_candidates": 0,
                "artwork_pixels_over_threshold": 0,
                "per_image_results": []
            },
            "focal_cases": {}
        }

        # --- A. ĐÁNH GIÁ TRÊN CASE B (20 ảnh) ---
        for item in case_b_dataset:
            sku = item["sku"]
            v = item["view"]
            img_p = item["img_path"]
            gts = item["gt_defects"]
            prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)

            res = pipe.inspect_return(
                img_p, prof_id,
                output_dir=uploads_dir,
                ablation_mode="B",
                local_search_k=k,
                artwork_penalty=penalty
            )
            cands = res.get("defects", [])
            match_res = match_gt_candidates(gts, cands, strict_cov_threshold=0.35)

            for gt in gts:
                cat = gt["category"].lower()
                cfg_res["case_b"]["strict"]["per_class_gt"][cat] += 1
                cfg_res["case_b"]["legacy"]["per_class_gt"][cat] += 1

            for m in match_res["matched_strict"]:
                cat = m["gt_cat"]
                cfg_res["case_b"]["strict"]["per_class_anomaly_hit"][cat] += 1
                if m["cand_cat"] == cat:
                    cfg_res["case_b"]["strict"]["per_class_class_hit"][cat] += 1

            for m in match_res["matched_legacy"]:
                cat = m["gt_cat"]
                cfg_res["case_b"]["legacy"]["per_class_hit"][cat] += 1

            cfg_res["case_b"]["strict"]["total_detected"] += len(match_res["matched_strict"])
            cfg_res["case_b"]["legacy"]["total_detected"] += len(match_res["matched_legacy"])

            cfg_res["case_b"]["per_image_results"].append({
                "sku": sku,
                "view": v,
                "gt_count": len(gts),
                "candidate_count": len(cands),
                "strict_hits": len(match_res["matched_strict"]),
                "legacy_hits": len(match_res["matched_legacy"]),
                "matches_strict": match_res["matched_strict"],
                "all_pairs": match_res["all_pairs"]
            })

        # Calculate Recall
        cfg_res["case_b"]["strict"]["anomaly_recall"] = round(
            cfg_res["case_b"]["strict"]["total_detected"] / float(max(1, total_gt_case_b)) * 100.0, 2
        )
        total_class_hits = sum(cfg_res["case_b"]["strict"]["per_class_class_hit"].values())
        cfg_res["case_b"]["strict"]["classification_recall"] = round(
            total_class_hits / float(max(1, total_gt_case_b)) * 100.0, 2
        )
        cfg_res["case_b"]["legacy"]["defect_recall"] = round(
            cfg_res["case_b"]["legacy"]["total_detected"] / float(max(1, total_gt_case_b)) * 100.0, 2
        )

        # --- B. ĐÁNH GIÁ 2 CA TRỌNG ĐIỂM (242 & 362) ---
        for focal in focal_cases:
            fid = focal["id"]
            sku = focal["sku"]
            v = focal["view"]
            img_p = focal["img_path"]
            prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
            gt_box = focal["canvas_gt_bbox"]

            res = pipe.inspect_return(
                img_p, prof_id,
                output_dir=uploads_dir,
                ablation_mode="B",
                local_search_k=k,
                artwork_penalty=penalty
            )
            cands = res.get("defects", [])
            audit = res.get("candidate_audit", [])
            debug_maps = getattr(pipe, "last_debug_maps", {})

            # Spatial match with strict criteria
            gt_item = [{"bbox": gt_box, "category": focal["category"]}]
            match_res = match_gt_candidates(gt_item, cands, strict_cov_threshold=0.35)

            # Signal analysis inside GT bounding box
            dE_pre_stats = {}
            dE_post_stats = {}
            artwork_overlap_ratio = 0.0

            if "min_dE_pre" in debug_maps and "min_dE_post" in debug_maps:
                min_dE_pre = debug_maps["min_dE_pre"]
                min_dE_post = debug_maps["min_dE_post"]
                art_zone = debug_maps.get("artwork_zone", np.zeros_like(min_dE_pre, dtype=bool))

                gx, gy, gw, gh = gt_box
                patch_pre = min_dE_pre[gy:gy+gh, gx:gx+gw]
                patch_post = min_dE_post[gy:gy+gh, gx:gx+gw]
                patch_art = art_zone[gy:gy+gh, gx:gx+gw]

                cx, cy = gx + gw // 2, gy + gh // 2
                center_pre = float(min_dE_pre[cy, cx])
                center_post = float(min_dE_post[cy, cx])

                dE_pre_stats = {
                    "median": float(round(float(np.median(patch_pre)), 2)),
                    "max": float(round(float(np.max(patch_pre)), 2)),
                    "p95": float(round(float(np.percentile(patch_pre, 95)), 2)),
                    "center": float(round(center_pre, 2))
                }
                dE_post_stats = {
                    "median": float(round(float(np.median(patch_post)), 2)),
                    "max": float(round(float(np.max(patch_post)), 2)),
                    "p95": float(round(float(np.percentile(patch_post, 95)), 2)),
                    "center": float(round(center_post, 2))
                }
                artwork_overlap_ratio = float(round(float(np.count_nonzero(patch_art)) / float(max(1, gw * gh)), 4))

            cfg_res["focal_cases"][fid] = {
                "detected_strict": len(match_res["matched_strict"]) > 0,
                "detected_legacy": len(match_res["matched_legacy"]) > 0,
                "candidate_count": len(cands),
                "matched_strict_pairs": match_res["matched_strict"],
                "matched_legacy_pairs": match_res["matched_legacy"],
                "gt_box_canvas": gt_box,
                "dE_pre_stats": dE_pre_stats,
                "dE_post_stats": dE_post_stats,
                "artwork_overlap_ratio": artwork_overlap_ratio
            }

        # --- C. ĐÁNH GIÁ 30 ẢNH BÌNH LÀNH ---
        for item in intact_dataset:
            sku = item["sku"]
            v = item["view"]
            img_p = item["img_path"]
            prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)

            res = pipe.inspect_return(
                img_p, prof_id,
                output_dir=uploads_dir,
                ablation_mode="B",
                local_search_k=k,
                artwork_penalty=penalty
            )
            cands = res.get("defects", [])
            debug_maps = getattr(pipe, "last_debug_maps", {})
            num_cand = len(cands)
            is_flagged = (num_cand > 0 or res.get("severity") in ("DEFECTIVE", "SEVERE_DAMAGE"))

            if is_flagged:
                cfg_res["intact_benchmark"]["false_alarm_images"] += 1
            cfg_res["intact_benchmark"]["total_false_candidates"] += num_cand

            art_pixels_over_28_75 = 0
            if "min_dE_post" in debug_maps and "artwork_zone" in debug_maps:
                dE_post = debug_maps["min_dE_post"]
                art_zone = debug_maps["artwork_zone"]
                mask_over = (dE_post > 28.75) & art_zone
                art_pixels_over_28_75 = int(np.count_nonzero(mask_over))
                cfg_res["intact_benchmark"]["artwork_pixels_over_threshold"] += art_pixels_over_28_75

            cfg_res["intact_benchmark"]["per_image_results"].append({
                "filename": item["filename"],
                "sku": sku,
                "view": v,
                "defect_count": num_cand,
                "is_flagged": is_flagged,
                "artwork_pixels_over_threshold": art_pixels_over_28_75
            })

        far = cfg_res["intact_benchmark"]["false_alarm_images"] / float(max(1, len(intact_dataset))) * 100.0
        cfg_res["intact_benchmark"]["false_alarm_image_rate"] = round(far, 2)

        print(f"[{cfg_name}] KẾT QUẢ:")
        print(f"  Strict Recall: {cfg_res['case_b']['strict']['anomaly_recall']}% ({cfg_res['case_b']['strict']['total_detected']}/{total_gt_case_b})")
        print(f"  Legacy Recall: {cfg_res['case_b']['legacy']['defect_recall']}% ({cfg_res['case_b']['legacy']['total_detected']}/{total_gt_case_b})")
        print(f"  Intact False Alarm Images: {cfg_res['intact_benchmark']['false_alarm_images']}/30 ({cfg_res['intact_benchmark']['false_alarm_image_rate']}%)")
        print(f"  Intact False Candidates: {cfg_res['intact_benchmark']['total_false_candidates']}")
        print(f"  Intact Artwork Pixels > 28.75: {cfg_res['intact_benchmark']['artwork_pixels_over_threshold']}")
        f242 = cfg_res["focal_cases"]["defect_242_B20"]
        print(f"  Defect 242: Strict={f242['detected_strict']}, dE_pre(max={f242['dE_pre_stats'].get('max')}), dE_post(max={f242['dE_post_stats'].get('max')})")
        f362 = cfg_res["focal_cases"]["defect_362_B6"]
        print(f"  Defect 362: Strict={f362['detected_strict']}, Candidates={f362['candidate_count']}")

        results[cfg_name] = cfg_res

    # Lưu kết quả hoàn chỉnh vào models/kfold_checkpoints/local_search_ablation_results.json
    out_json = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "local_search_ablation_results.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Đã lưu toàn bộ kết quả vào: {out_json}")
    print(f"[TIME] Tổng thời gian thực nghiệm: {round(time.time() - start_time, 1)}s")

if __name__ == "__main__":
    main()
