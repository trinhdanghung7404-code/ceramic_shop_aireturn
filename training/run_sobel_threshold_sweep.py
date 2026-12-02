#!/usr/bin/env python3
"""
Step 4 - Phase 2: Sobel Threshold Sweep Experiment
Evaluates 7 thresholds: T_Sobel in {300, 325, 350, 375, 400, 425, 450}
Downstream pipeline fixed at:
- local_search_k = 7
- artwork_penalty = 40.0
- ablation_mode = "B" (Veto ON, Override ON)

Datasets evaluated:
1. 20 Case B defective images (14 GT defects: 4 cracks, 5 chips, 5 stains)
2. 30 Intact benchmark images (false alarm rate & false candidate count)
3. 2 Focal Cases: Defect 362 (B6 front crack) & Defect 242 (B20 front crack)

Evaluation criteria:
- GT Anomaly Localization Recall (Strict GT Coverage >= 0.35 and Center-in-Box)
- GT Classification Recall (Strict Match and pred_class == gt_class)
- Legacy Recall (inter > 0)
- False Alarm Rate on Intact Images (images with candidates / 30)
- Total False Candidates count on Intact Images
- Focal Defect tracking (status, candidate audit details)
"""

import os
import sys
import json
import time
import cv2
import torch
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id
from core.preprocessor import clean_rembg_image

def compute_canvas_mapping(raw_shape, raw_bbox):
    """Computes exact canvas 1024x1024 mapping matching clean_rembg_image."""
    h_orig, w_orig = raw_shape[:2]
    target_size = 1024
    padding = 48
    scale = min((target_size - 2 * padding) / float(h_orig), (target_size - 2 * padding) / float(w_orig))
    nh, nw = int(h_orig * scale), int(w_orig * scale)
    y_off = (target_size - nh) // 2
    x_off = (target_size - nw) // 2
    
    rx, ry, rw, rh = raw_bbox
    mx = int(round(x_off + rx * scale))
    my = int(round(y_off + ry * scale))
    mw = int(round(rw * scale))
    mh = int(round(rh * scale))
    return [mx, my, mw, mh], scale

def match_gt_to_candidates(gt_boxes, candidates, strict_cov_threshold=0.35):
    """
    Dual-standard matching:
    1. Strict: GT Coverage >= 0.35 AND GT Center is inside candidate box
    2. Legacy: Intersection Area > 0
    Returns matched strict, matched legacy, and all candidate-gt pairs.
    """
    pairs = []
    for g_idx, g in enumerate(gt_boxes):
        gx, gy, gw, gh = g["canvas_bbox"]
        g_cat = g["category"].lower()
        if 'crack' in g_cat: g_cat = 'crack'
        elif 'chip' in g_cat: g_cat = 'chip'
        elif 'stain' in g_cat: g_cat = 'stain'
        
        g_area = float(gw * gh)
        gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
        
        for c_idx, c in enumerate(candidates):
            cx, cy, cw, ch = c["bbox"]
            c_area = float(cw * ch)
            c_cat = c["category"].lower()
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
            
            pairs.append({
                "g_idx": g_idx,
                "c_idx": c_idx,
                "gt_defect_id": g.get("defect_id"),
                "gt_cat": g_cat,
                "cand_cat": c_cat,
                "inter_area": inter,
                "gt_coverage": float(round(gt_cov, 4)),
                "iou": float(round(iou, 4)),
                "center_in_candidate": bool(center_in),
                "is_strict_match": bool(is_strict),
                "is_legacy_match": bool(is_legacy),
                "is_class_correct": bool(is_strict and (g_cat == c_cat)),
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
        "legacy_hit_count": len(matched_legacy),
        "strict_class_correct_count": sum(1 for m in matched_strict if m["is_class_correct"])
    }

def main():
    print("=" * 80)
    print("=== BƯỚC 4 - GIAI ĐOẠN 2: THỰC NGHIỆM QUÉT 7 NGƯỠNG SOBEL (THRESHOLD SWEEP) ===")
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
                # Bounding boxes trong case_b_defective đã là tọa độ canvas 1024x1024 chuẩn
                mapped_gts = []
                for g in gt_defects:
                    g_copy = dict(g)
                    g_copy["canvas_bbox"] = g["bbox"]
                    mapped_gts.append(g_copy)

                case_b_dataset.append({
                    "sku": sku,
                    "view": v,
                    "img_path": p_img,
                    "gt_defects": mapped_gts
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

    # 3. Nạp 2 Ca trọng điểm: Defect 362 và Defect 242
    focal_cases = [
        {
            "defect_id": 362,
            "sku": "B6",
            "view": "front",
            "category": "crack",
            "img_path": os.path.join(BASE_DIR, "training", "synthetic_images", "B6_01_front_crack_01.png"),
            "raw_bbox": [118, 345, 51, 76]
        },
        {
            "defect_id": 242,
            "sku": "B20",
            "view": "front",
            "category": "crack",
            "img_path": os.path.join(BASE_DIR, "training", "synthetic_images", "B20_01_front_crack_01.png"),
            "raw_bbox": [380, 576, 18, 68]
        }
    ]
    for fc in focal_cases:
        raw_im = cv2.imread(fc["img_path"])
        c_box, _ = compute_canvas_mapping(raw_im.shape, fc["raw_bbox"])
        fc["canvas_bbox"] = c_box
    print(f"[DATASET] Đã nạp 2 ca trọng điểm: Defect 362 ({focal_cases[0]['canvas_bbox']}), Defect 242 ({focal_cases[1]['canvas_bbox']}).")

    # 4. Danh sách 7 ngưỡng Sobel cần quét
    thresholds = [300.0, 325.0, 350.0, 375.0, 400.0, 425.0, 450.0]
    sweep_results = {}

    for t_idx, T_sob in enumerate(thresholds):
        cfg_name = f"T_{int(T_sob)}"
        print(f"\n[{t_idx+1}/{len(thresholds)}] >>> ĐANG CHẠY CẤU HÌNH: Sobel Threshold = {T_sob} (K=7, Penalty=40.0, Mode B) <<<")
        t_start_cfg = time.time()

        # A. Đánh giá trên 20 ảnh Case B Defective
        strict_hits_total = 0
        legacy_hits_total = 0
        class_hits_total = 0
        class_breakdown = {
            "crack": {"total": 4, "anomaly_hit": 0, "class_hit": 0},
            "chip": {"total": 5, "anomaly_hit": 0, "class_hit": 0},
            "stain": {"total": 5, "anomaly_hit": 0, "class_hit": 0}
        }
        case_b_img_records = []

        for item in case_b_dataset:
            prof_id = resolve_profile_id(item["sku"], item["view"], pipe.profiles_dir)
            res = pipe.inspect_return(
                return_img_path=item["img_path"],
                product_id=prof_id,
                output_dir=uploads_dir,
                ablation_mode="B",
                local_search_k=7,
                artwork_penalty=40.0,
                sobel_threshold=T_sob
            )
            detected_cands = res.get("defects", [])
            match_res = match_gt_to_candidates(item["gt_defects"], detected_cands, strict_cov_threshold=0.35)
            
            strict_hits_total += match_res["strict_hit_count"]
            legacy_hits_total += match_res["legacy_hit_count"]
            class_hits_total += match_res["strict_class_correct_count"]

            for m in match_res["matched_strict"]:
                cat = m["gt_cat"]
                if cat in class_breakdown:
                    class_breakdown[cat]["anomaly_hit"] += 1
                    if m["is_class_correct"]:
                        class_breakdown[cat]["class_hit"] += 1

            case_b_img_records.append({
                "sku": item["sku"],
                "view": item["view"],
                "gt_count": len(item["gt_defects"]),
                "candidate_count": len(detected_cands),
                "strict_hit_count": match_res["strict_hit_count"],
                "class_correct_count": match_res["strict_class_correct_count"],
                "matched_strict": match_res["matched_strict"]
            })

        # B. Đánh giá trên 30 ảnh Intact Benchmark
        false_alarm_images = 0
        false_candidates_total = 0
        intact_img_records = []

        for item in intact_dataset:
            prof_id = resolve_profile_id(item["sku"], item["view"], pipe.profiles_dir)
            res = pipe.inspect_return(
                return_img_path=item["img_path"],
                product_id=prof_id,
                output_dir=uploads_dir,
                ablation_mode="B",
                local_search_k=7,
                artwork_penalty=40.0,
                sobel_threshold=T_sob
            )
            cands = res.get("defects", [])
            has_fa = len(cands) > 0
            if has_fa:
                false_alarm_images += 1
                false_candidates_total += len(cands)

            intact_img_records.append({
                "filename": item["filename"],
                "sku": item["sku"],
                "view": item["view"],
                "candidate_count": len(cands),
                "has_false_alarm": bool(has_fa)
            })

        # C. Đánh giá trên 2 ca trọng điểm
        focal_records = {}
        for fc in focal_cases:
            prof_id = resolve_profile_id(fc["sku"], fc["view"], pipe.profiles_dir)
            res_fc = pipe.inspect_return(
                return_img_path=fc["img_path"],
                product_id=prof_id,
                output_dir=uploads_dir,
                ablation_mode="B",
                local_search_k=7,
                artwork_penalty=40.0,
                sobel_threshold=T_sob
            )
            cands_fc = res_fc.get("defects", [])
            match_fc = match_gt_to_candidates([fc], cands_fc, strict_cov_threshold=0.35)
            is_hit = match_fc["strict_hit_count"] > 0
            is_class_ok = match_fc["strict_class_correct_count"] > 0
            focal_records[f"defect_{fc['defect_id']}"] = {
                "defect_id": fc["defect_id"],
                "sku": fc["sku"],
                "view": fc["view"],
                "anomaly_hit": bool(is_hit),
                "class_hit": bool(is_class_ok),
                "matched_candidate": match_fc["matched_strict"][0] if is_hit else None,
                "all_candidates_count": len(cands_fc)
            }

        elapsed_cfg = time.time() - t_start_cfg

        strict_recall = float(strict_hits_total) / float(total_gt_case_b) * 100.0
        class_recall = float(class_hits_total) / float(total_gt_case_b) * 100.0
        legacy_recall = float(legacy_hits_total) / float(total_gt_case_b) * 100.0
        fa_rate = float(false_alarm_images) / float(len(intact_dataset)) * 100.0

        print(f"  --> Kết quả {cfg_name} (T={T_sob}):")
        print(f"      GT Anomaly Recall (Strict): {strict_hits_total}/{total_gt_case_b} ({strict_recall:.1f}%)")
        print(f"      GT Classification Recall:   {class_hits_total}/{total_gt_case_b} ({class_recall:.1f}%)")
        print(f"      Legacy Recall (Inter > 0):  {legacy_hits_total}/{total_gt_case_b} ({legacy_recall:.1f}%)")
        print(f"      Chi tiết lớp (Anomaly / Class):")
        for cat, st in class_breakdown.items():
            print(f"        {cat.capitalize():<6}: Anomaly {st['anomaly_hit']}/{st['total']} | Class {st['class_hit']}/{st['total']}")
        print(f"      Báo động giả 30 ảnh lành:    {false_alarm_images}/30 ({fa_rate:.1f}%) | {false_candidates_total} candidates")
        print(f"      Focal Defect 362 (B6 front): Anomaly Hit={focal_records['defect_362']['anomaly_hit']}, Class Hit={focal_records['defect_362']['class_hit']}")
        print(f"      Focal Defect 242 (B20 front): Anomaly Hit={focal_records['defect_242']['anomaly_hit']}, Class Hit={focal_records['defect_242']['class_hit']}")
        print(f"      Thời gian chạy: {elapsed_cfg:.2f}s")
        sys.stdout.flush()

        sweep_results[cfg_name] = {
            "sobel_threshold": float(T_sob),
            "strict_hits": int(strict_hits_total),
            "class_hits": int(class_hits_total),
            "legacy_hits": int(legacy_hits_total),
            "total_gt": int(total_gt_case_b),
            "strict_anomaly_recall_pct": float(round(strict_recall, 2)),
            "strict_class_recall_pct": float(round(class_recall, 2)),
            "legacy_recall_pct": float(round(legacy_recall, 2)),
            "class_breakdown": class_breakdown,
            "false_alarm_images": int(false_alarm_images),
            "total_intact_images": int(len(intact_dataset)),
            "false_alarm_rate_pct": float(round(fa_rate, 2)),
            "false_candidates_total": int(false_candidates_total),
            "focal_records": focal_records,
            "elapsed_seconds": float(round(elapsed_cfg, 2))
        }

    out_json_path = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "sobel_threshold_sweep_results.json")
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Đã lưu toàn bộ kết quả quét 7 ngưỡng vào: {out_json_path}")
    print(f"[TOTAL TIME] Tổng thời gian thực nghiệm: {time.time() - start_time:.1f}s")

if __name__ == "__main__":
    main()
