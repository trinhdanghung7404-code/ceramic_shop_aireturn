"""
training/run_ab_ablation.py
===========================
BƯỚC 2: THỰC THI A/B ABLATION 4 CẤU HÌNH (CD-MLP VETO vs SOBEL OVERRIDE)
Thiết kế thực nghiệm theo chuẩn khoa học độc lập:
  - Cấu hình A: CD-MLP Veto BẬT, Sobel Override TẮT
  - Cấu hình B: CD-MLP Veto BẬT, Sobel Override BẬT (Baseline hiện tại)
  - Cấu hình C: CD-MLP Veto TẮT, Sobel Override BẬT
  - Cấu hình D: CD-MLP Veto TẮT, Sobel Override TẮT

Tập dữ liệu kiểm định:
  1. 2 Ca trọng điểm: Defect ID 242 (B20 crack) và Defect ID 362 (B6 crack).
  2. 30 Ảnh bình lành (Intact vases):
     - 20 ảnh Case A Intact (B1, B5, B14, B21, B22 qua 4 góc chụp)
     - 10 ảnh Chụp thực tế âm tính (B2, B3, B4, B6, B7, B8, B9, B10, B11, B12 - 01_front)
  3. 20 Ảnh khuyết tật thực tế (Case B Defective: B1, B5, B14, B21, B22 qua 4 góc chụp)
"""

import os
import sys
import cv2
import json
import torch
import numpy as np
from typing import Dict, List, Any, Tuple

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id

pipe = ReferencePipeline()

def evaluate_ablation():
    print("=" * 70)
    print("=== BẮT ĐẦU THÍ NGHIỆM A/B ABLATION 4 CẤU HÌNH ===")
    print("=" * 70)
    
    # 1. Định nghĩa tập 30 ảnh bình lành
    intact_dataset = []
    # 20 ảnh từ Case A
    skus_test = ["B1", "B5", "B14", "B21", "B22"]
    views_4 = ["front", "back", "left", "right"]
    for sku in skus_test:
        for v in views_4:
            p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_a_intact", f"{v}.png")
            if os.path.exists(p):
                intact_dataset.append({
                    "id": f"intact_case_a_{sku}_{v}",
                    "sku": sku,
                    "view": v,
                    "img_path": p,
                    "source": "benchmark_case_a"
                })
                
    # 10 ảnh từ 02_raw_am_tinh_khong_loi
    raw_am_tinh_dir = r"C:\Users\Admin\Documents\Module4-main\Module4-main\dataset_pipeline\00_raw_inputs\02_raw_am_tinh_khong_loi"
    skus_10 = ["B2", "B3", "B4", "B6", "B7", "B8", "B9", "B10", "B11", "B12"]
    for sku in skus_10:
        p = os.path.join(raw_am_tinh_dir, sku, "01_front", "01_front_01_nghieng_tren.jpg")
        if os.path.exists(p):
            intact_dataset.append({
                "id": f"intact_raw_{sku}_front",
                "sku": sku,
                "view": "front",
                "img_path": p,
                "source": "raw_negative_capture"
            })
            
    print(f"[DATASET] Đã nạp {len(intact_dataset)} ảnh bình lành đối chứng (Target: 30 ảnh).")
    
    # 2. Định nghĩa tập 20 ảnh khuyết tật thực tế (Case B)
    defective_dataset = []
    for sku in skus_test:
        for v in views_4:
            p_img = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
            p_gt = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{sku}_{resolve_profile_id(sku, v, pipe.profiles_dir)}_{v}_report.json")
            # Fallback path if report naming differs
            if not os.path.exists(p_gt):
                cand = [f for f in os.listdir(os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective")) if f.endswith("_report.json") and v in f]
                if cand:
                    p_gt = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", cand[0])
            gt_defects = []
            if os.path.exists(p_gt):
                with open(p_gt, "r", encoding="utf-8") as f:
                    rep = json.load(f)
                    gt_defects = rep.get("defects", [])
            if os.path.exists(p_img):
                defective_dataset.append({
                    "id": f"defective_case_b_{sku}_{v}",
                    "sku": sku,
                    "view": v,
                    "img_path": p_img,
                    "gt_defects": gt_defects
                })
    print(f"[DATASET] Đã nạp {len(defective_dataset)} ảnh khuyết tật kiểm thử Case B.")
    
    # 3. Định nghĩa 2 ca trọng điểm
    focal_cases = [
        {
            "id": "defect_242",
            "name": "Defect 242 (B20 Crack)",
            "sku": "B20",
            "view": "front",
            "img_path": r"C:\Users\Admin\Documents\Module4_AIReturn\training\synthetic_images\B20_01_front_crack_01.png",
            "gt_bbox": [380, 576, 18, 68],
            "defect_type": "crack"
        },
        {
            "id": "defect_362",
            "name": "Defect 362 (B6 Crack)",
            "sku": "B6",
            "view": "front",
            "img_path": r"C:\Users\Admin\Documents\Module4_AIReturn\training\synthetic_images\B6_01_front_crack_01.png",
            "gt_bbox": [118, 345, 51, 76],
            "defect_type": "crack"
        }
    ]
    
    configs = ["A", "B", "C", "D"]
    eval_results = {cfg: {
        "false_alarm_images": 0,
        "false_candidate_count": 0,
        "intact_images_total": len(intact_dataset),
        "defective_detected_count": 0,
        "defective_total_gt": sum(len(d["gt_defects"]) for d in defective_dataset),
        "focal_results": {},
        "per_class": {"crack": {"gt": 0, "detected": 0}, "chip": {"gt": 0, "detected": 0}, "stain": {"gt": 0, "detected": 0}},
        "candidate_survival": {
            "stream1_candidates": 0,
            "stream2_raw_contours": 0,
            "stream2_survived_physical": 0,
            "stream2_survived_veto": 0,
            "stream2_rescued_override": 0,
            "final_defects": 0
        },
        "details_intact": [],
        "details_defective": []
    } for cfg in configs}
    
    # --- PHẦN 1: ĐÁNH GIÁ TRÊN 30 ẢNH BÌNH LÀNH ---
    print("\n--- ĐANG ĐÁNH GIÁ TRÊN 30 ẢNH BÌNH LÀNH ---")
    for idx, item in enumerate(intact_dataset):
        sku = item["sku"]
        v = item["view"]
        p_img = item["img_path"]
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        print(f"[{idx+1}/30] Đánh giá bình lành: {sku} ({v})...")
        
        for cfg in configs:
            res = pipe.inspect_return(p_img, prof_id, output_dir=r"C:\Users\Admin\Documents\Module4_AIReturn\uploads", ablation_mode=cfg)
            defects = res.get("defects", [])
            audit = res.get("candidate_audit", [])
            num_cand = len(defects)
            is_flagged = (num_cand > 0 or res.get("severity") in ("DEFECTIVE", "SEVERE_DAMAGE"))
            
            if is_flagged:
                eval_results[cfg]["false_alarm_images"] += 1
            eval_results[cfg]["false_candidate_count"] += num_cand
            eval_results[cfg]["details_intact"].append({
                "item_id": item["id"],
                "sku": sku,
                "view": v,
                "defect_count": num_cand,
                "severity": res.get("severity"),
                "is_flagged": is_flagged,
                "audit": audit
            })

    # --- PHẦN 2: ĐÁNH GIÁ TRÊN 20 ẢNH KHUYẾT TẬT CASE B ---
    print("\n--- ĐANG ĐÁNH GIÁ TRÊN 20 ẢNH KHUYẾT TẬT CASE B ---")
    for idx, item in enumerate(defective_dataset):
        sku = item["sku"]
        v = item["view"]
        p_img = item["img_path"]
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        gts = item["gt_defects"]
        print(f"[{idx+1}/20] Đánh giá khuyết tật: {sku} ({v}), GT={len(gts)} defect(s)...")
        
        for cfg in configs:
            res = pipe.inspect_return(p_img, prof_id, output_dir=r"C:\Users\Admin\Documents\Module4_AIReturn\uploads", ablation_mode=cfg)
            detected_defects = res.get("defects", [])
            audit = res.get("candidate_audit", [])
            
            # Match each GT defect
            gt_hit_count = 0
            for gt in gts:
                g_cat = gt.get("category", "crack").lower()
                gx, gy, gw, gh = gt.get("bbox", [0, 0, 0, 0])
                if cfg == "A": # only tally GT once
                    eval_results["A"]["per_class"].setdefault(g_cat, {"gt": 0, "detected": 0})
                # Check overlap
                hit = False
                for d in detected_defects:
                    bx, by, bw, bh = d.get("bbox", [0, 0, 0, 0])
                    xi1, yi1 = max(gx, bx), max(gy, by)
                    xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
                    inter = max(0, xi2-xi1) * max(0, yi2-yi1)
                    if inter > 0:
                        hit = True
                        break
                if hit:
                    gt_hit_count += 1
                    eval_results[cfg]["per_class"].setdefault(g_cat, {"gt": 0, "detected": 0})
                    eval_results[cfg]["per_class"][g_cat]["detected"] += 1
            
            eval_results[cfg]["defective_detected_count"] += gt_hit_count
            eval_results[cfg]["details_defective"].append({
                "item_id": item["id"],
                "sku": sku,
                "view": v,
                "gt_count": len(gts),
                "hit_count": gt_hit_count,
                "detected_count": len(detected_defects),
                "audit": audit
            })

    # Record GT counts across per_class
    total_gts_class = {}
    for item in defective_dataset:
        for gt in item["gt_defects"]:
            c = gt.get("category", "crack").lower()
            total_gts_class[c] = total_gts_class.get(c, 0) + 1
    for cfg in configs:
        for c, cnt in total_gts_class.items():
            eval_results[cfg]["per_class"].setdefault(c, {"gt": 0, "detected": 0})
            eval_results[cfg]["per_class"][c]["gt"] = cnt

    # --- PHẦN 3: ĐÁNH GIÁ 2 CA TRỌNG ĐIỂM (242 & 362) ---
    print("\n--- ĐANG ĐÁNH GIÁ 2 CA TRỌNG ĐIỂM (DEFECT 242 & 362) ---")
    for focal in focal_cases:
        fid = focal["id"]
        sku = focal["sku"]
        v = focal["view"]
        p_img = focal["img_path"]
        gx, gy, gw, gh = focal["gt_bbox"]
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        print(f"Ca trọng điểm: {focal['name']} (GT: [{gx}, {gy}, {gw}, {gh}])...")
        
        for cfg in configs:
            res = pipe.inspect_return(p_img, prof_id, output_dir=r"C:\Users\Admin\Documents\Module4_AIReturn\uploads", ablation_mode=cfg)
            defects = res.get("defects", [])
            audit = res.get("candidate_audit", [])
            
            matched = []
            for d in defects:
                bx, by, bw, bh = d.get("bbox", [0, 0, 0, 0])
                xi1, yi1 = max(gx, bx), max(gy, by)
                xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
                inter = max(0, xi2-xi1) * max(0, yi2-yi1)
                iou = inter / float(gw*gh + bw*bh - inter) if (gw*gh + bw*bh - inter) > 0 else 0
                if inter > 0:
                    matched.append({"label": d.get("label"), "bbox": d.get("bbox"), "inter": inter, "iou": round(iou, 4)})
                    
            eval_results[cfg]["focal_results"][fid] = {
                "detected": len(matched) > 0,
                "total_defects_in_img": len(defects),
                "matched_defects": matched,
                "audit": audit
            }

    # --- TÍNH TOÁN CÁC CHỈ SỐ BẮT BUỘC ---
    # 1. Defect-level Recall (trên test set)
    tot_gt = eval_results["A"]["defective_total_gt"]
    for cfg in configs:
        rec = eval_results[cfg]["defective_detected_count"] / float(max(1, tot_gt))
        eval_results[cfg]["defect_level_recall"] = round(rec * 100.0, 2)
        far_img = eval_results[cfg]["false_alarm_images"] / float(max(1, eval_results[cfg]["intact_images_total"]))
        eval_results[cfg]["false_alarm_image_rate"] = round(far_img * 100.0, 2)
        
    # 2. Rescue count (B so với A)
    # Số defect bị loại ở A nhưng được giữ lại ở B
    rescued_count = eval_results["B"]["defective_detected_count"] - eval_results["A"]["defective_detected_count"]
    # 3. Override cost (B so với A)
    # Số false alarm candidates tăng thêm ở B so với A
    override_cost_cand = eval_results["B"]["false_candidate_count"] - eval_results["A"]["false_candidate_count"]
    override_cost_img = eval_results["B"]["false_alarm_images"] - eval_results["A"]["false_alarm_images"]
    
    summary = {
        "configurations": {
            "A": {
                "name": "Config A (Veto ON, Override OFF)",
                "recall_defect_level": eval_results["A"]["defect_level_recall"],
                "false_alarm_images": eval_results["A"]["false_alarm_images"],
                "false_alarm_image_rate": eval_results["A"]["false_alarm_image_rate"],
                "false_candidates_count": eval_results["A"]["false_candidate_count"],
                "detected_gt": eval_results["A"]["defective_detected_count"],
                "total_gt": tot_gt
            },
            "B": {
                "name": "Config B (Veto ON, Override ON - Baseline)",
                "recall_defect_level": eval_results["B"]["defect_level_recall"],
                "false_alarm_images": eval_results["B"]["false_alarm_images"],
                "false_alarm_image_rate": eval_results["B"]["false_alarm_image_rate"],
                "false_candidates_count": eval_results["B"]["false_candidate_count"],
                "detected_gt": eval_results["B"]["defective_detected_count"],
                "total_gt": tot_gt
            },
            "C": {
                "name": "Config C (Veto OFF, Override ON)",
                "recall_defect_level": eval_results["C"]["defect_level_recall"],
                "false_alarm_images": eval_results["C"]["false_alarm_images"],
                "false_alarm_image_rate": eval_results["C"]["false_alarm_image_rate"],
                "false_candidates_count": eval_results["C"]["false_candidate_count"],
                "detected_gt": eval_results["C"]["defective_detected_count"],
                "total_gt": tot_gt
            },
            "D": {
                "name": "Config D (Veto OFF, Override OFF)",
                "recall_defect_level": eval_results["D"]["defect_level_recall"],
                "false_alarm_images": eval_results["D"]["false_alarm_images"],
                "false_alarm_image_rate": eval_results["D"]["false_alarm_image_rate"],
                "false_candidates_count": eval_results["D"]["false_candidate_count"],
                "detected_gt": eval_results["D"]["defective_detected_count"],
                "total_gt": tot_gt
            }
        },
        "comparisons": {
            "rescue_count_B_vs_A": rescued_count,
            "override_cost_candidates_B_vs_A": override_cost_cand,
            "override_cost_images_B_vs_A": override_cost_img,
        },
        "focal_cases": {
            "defect_242_B20": {
                cfg: eval_results[cfg]["focal_results"]["defect_242"] for cfg in configs
            },
            "defect_362_B6": {
                cfg: eval_results[cfg]["focal_results"]["defect_362"] for cfg in configs
            }
        },
        "per_class": {
            cfg: eval_results[cfg]["per_class"] for cfg in configs
        }
    }
    
    # Save results
    out_json = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "ab_ablation_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        
    print("\n" + "=" * 70)
    print("=== TỔNG HỢP KẾT QUẢ A/B ABLATION ===")
    print("=" * 70)
    print(f"{'Cấu hình':<10} | {'Defect Recall':<15} | {'Ảnh Báo Giả':<15} | {'Số Candidate Giả':<18} | {'Defect Cứu Được':<16}")
    print("-" * 80)
    for cfg in configs:
        s = summary["configurations"][cfg]
        resc = rescued_count if cfg == "B" else "-"
        print(f"Config {cfg:<3} | {s['recall_defect_level']}% ({s['detected_gt']}/{s['total_gt']}) | {s['false_alarm_images']}/30 ({s['false_alarm_image_rate']}%) | {s['false_candidates_count']} candidates | {resc}")
    print("-" * 80)
    print(f"Rescue Count (B vs A): {rescued_count} defect(s)")
    print(f"Override Cost (B vs A): +{override_cost_cand} candidate giả (+{override_cost_img} ảnh báo giả)")
    print(f"Defect 242 (B20): Config A={summary['focal_cases']['defect_242_B20']['A']['detected']}, B={summary['focal_cases']['defect_242_B20']['B']['detected']}, C={summary['focal_cases']['defect_242_B20']['C']['detected']}, D={summary['focal_cases']['defect_242_B20']['D']['detected']}")
    print(f"Defect 362 (B6):  Config A={summary['focal_cases']['defect_362_B6']['A']['detected']}, B={summary['focal_cases']['defect_362_B6']['B']['detected']}, C={summary['focal_cases']['defect_362_B6']['C']['detected']}, D={summary['focal_cases']['defect_362_B6']['D']['detected']}")
    print(f"Kết quả chi tiết đã lưu tại: {out_json}")
    return summary

if __name__ == "__main__":
    evaluate_ablation()
