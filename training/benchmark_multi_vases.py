"""
training/benchmark_multi_vases.py
=================================
Tạo bộ dữ liệu và đánh giá toàn diện trên 5 dòng bình gốm có màu men khác nhau:
- B1: Men trắng vẽ lam cổ điển (Blue and White Porcelain, dáng cao thon)
- B5: Men ngà / kem vàng (Warm Cream/Yellow Glaze)
- B14: Men hồng ấm / san hô (Coral/Pink Hue)
- B21: Men ngọc xám trầm (Celadon/Grayish Glaze)
- B22: Men trắng vẽ hoa văn lam chuẩn (Standard Reference)

Đánh giá 2 kịch bản trên mỗi bình:
- Case A (Intact): 4 góc nhìn lành lặn với biến thiên quang học di động.
- Case B (Defective): 4 góc nhìn có khuyết tật vật lý (Crack, Chip, Stain).
Tổng cộng: 5 bình x 2 kịch bản x 4 góc = 40 lượt thẩm định độc lập.
"""

import os
import sys
import cv2
import json
import time
import numpy as np
import torch
from typing import Dict, List, Tuple, Any

# Ép cache PyTorch sang ổ E
if "TORCH_HOME" not in os.environ and os.path.exists(r"E:\Ceramic_Defect_Benchmark\cache\torch"):
    os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import PROFILES_DIR
from core.pipeline import ReferencePipeline, resolve_profile_id
from training.dataset_generator import (
    Vase3DSurfaceModel,
    _inject_macro_rim_crack,
    _inject_tea_coffee_stain
)
from tests.demo_inspection_b22 import inject_deterministic_rim_chip, add_realistic_mobile_perturbations


TARGET_VASES = [
    {"id": "B22", "desc": "Men trắng vẽ lam chuẩn (Standard Blue & White)", "lab_type": "White"},
    {"id": "B1",  "desc": "Men trắng lam hoa văn dày (Classic Blue & White)", "lab_type": "White/Dense"},
    {"id": "B5",  "desc": "Men ngà vàng nhạt (Cream / Yellow Glaze)",         "lab_type": "Cream/Yellow"},
    {"id": "B14", "desc": "Men hồng san hô ấm (Coral / Pink Glaze)",          "lab_type": "Pink/Coral"},
    {"id": "B21", "desc": "Men ngọc xám trầm (Celadon / Gray Glaze)",         "lab_type": "Celadon/Gray"}
]


def generate_benchmark_for_vase(vase_id: str):
    """Tạo Case A (Intact) và Case B (Defective) cho mẫu bình vase_id nếu chưa có."""
    vase_ref_dir = os.path.join(PROJECT_ROOT, "data", "references", vase_id)
    views = ["front", "back", "left", "right"]
    
    out_a_dir = os.path.join(PROJECT_ROOT, "data", "test_cases", vase_id, "case_a_intact")
    out_b_dir = os.path.join(PROJECT_ROOT, "data", "test_cases", vase_id, "case_b_defective")
    os.makedirs(out_a_dir, exist_ok=True)
    os.makedirs(out_b_dir, exist_ok=True)
    
    # Kiểm tra xem ảnh đã đủ chưa
    has_a = all(os.path.exists(os.path.join(out_a_dir, f"{v}.png")) for v in views)
    has_b = all(os.path.exists(os.path.join(out_b_dir, f"{v}.png")) for v in views)
    if has_a and has_b:
        return out_a_dir, out_b_dir
        
    ref_imgs = {}
    masks = {}
    geos = {}
    
    for v in views:
        p = os.path.join(vase_ref_dir, f"{v}.png")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing reference for {vase_id} view {v}: {p}")
        raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if raw.shape[2] == 4:
            alpha = raw[:, :, 3]
            mask = (alpha > 128).astype(np.uint8) * 255
            bgr = raw[:, :, :3].copy()
            bgr[mask == 0] = [255, 255, 255]
        else:
            bgr = raw
            mask = (bgr < 250).any(axis=2).astype(np.uint8) * 255
            
        ref_imgs[v] = bgr
        masks[v] = mask
        geos[v] = Vase3DSurfaceModel(bgr, mask)
        
    # Kịch bản A (Intact)
    if not has_a:
        for v in views:
            img_a = add_realistic_mobile_perturbations(ref_imgs[v], masks[v], add_glare=True)
            cv2.imwrite(os.path.join(out_a_dir, f"{v}.png"), img_a)
            
    # Kịch bản B (Defective)
    if not has_b:
        np.random.seed(42 + hash(vase_id) % 1000)
        
        # 1. Front: Crack + Rim Chip
        front_mod = ref_imgs["front"].copy()
        front_mod, _, crack_box = _inject_macro_rim_crack(geos["front"], front_mod)
        front_mod, _, chip_box_f = inject_deterministic_rim_chip(geos["front"], front_mod, side="rim_left", chip_r_px=18)
        front_mod = add_realistic_mobile_perturbations(front_mod, masks["front"], add_glare=True)
        cv2.imwrite(os.path.join(out_b_dir, "front.png"), front_mod)
        
        # 2. Left: Rim Chip (cùng vị trí 3D với front) + Coffee Stain
        left_mod = ref_imgs["left"].copy()
        left_mod, _, chip_box_l = inject_deterministic_rim_chip(geos["left"], left_mod, side="rim_right", chip_r_px=18)
        left_mod, _, stain_box = _inject_tea_coffee_stain(geos["left"], left_mod)
        left_mod = add_realistic_mobile_perturbations(left_mod, masks["left"], add_glare=True)
        cv2.imwrite(os.path.join(out_b_dir, "left.png"), left_mod)
        
        # 3. Back & Right: Nguyên vẹn
        for v in ["back", "right"]:
            img_b = add_realistic_mobile_perturbations(ref_imgs[v], masks[v], add_glare=True)
            cv2.imwrite(os.path.join(out_b_dir, f"{v}.png"), img_b)
            
    return out_a_dir, out_b_dir


def run_multi_vase_benchmark():
    print("=" * 80)
    print("      MULTI-COLOR CERAMIC BENCHMARK EVALUATION (5 VASE GLUZE VARIANTS)      ")
    print("=" * 80)
    
    pipe = ReferencePipeline(profiles_dir=PROFILES_DIR)
    
    results = {}
    views = ["front", "back", "left", "right"]
    
    for item in TARGET_VASES:
        vase_id = item["id"]
        desc = item["desc"]
        print(f"\n[BENCHMARK] Generating & Evaluating Vase {vase_id} ({desc})...")
        out_a, out_b = generate_benchmark_for_vase(vase_id)
        
        # Session A: Case A (Intact)
        imgs_a = {v: os.path.join(out_a, f"{v}.png") for v in views}
        res_a = pipe.inspect_session(vase_id, imgs_a, output_dir=out_a)
        
        # Session B: Case B (Defective)
        imgs_b = {v: os.path.join(out_b, f"{v}.png") for v in views}
        res_b = pipe.inspect_session(vase_id, imgs_b, output_dir=out_b)
        
        results[vase_id] = {
            "desc": desc,
            "case_a": {
                "severity": res_a["severity"],
                "defects_count": res_a["deduplicated_defect_count"],
                "view_counts": {v: res_a["view_reports"].get(v, {}).get("defect_count", 0) for v in views}
            },
            "case_b": {
                "severity": res_b["severity"],
                "defects_count": res_b["deduplicated_defect_count"],
                "duplicates": res_b["duplicate_pairs_found"],
                "view_counts": {v: res_b["view_reports"].get(v, {}).get("defect_count", 0) for v in views},
                "categories": res_b["category_counts"]
            }
        }
        
    print("\n" + "=" * 80)
    print("                     FINAL MULTI-VASE BENCHMARK SUMMARY                     ")
    print("=" * 80)
    print(f"{'Vase':<6} | {'Glaze Type':<32} | {'Case A (Intact)':<16} | {'Case B (Defective)':<22}")
    print("-" * 80)
    
    total_views_intact = 0
    fp_views_intact = 0
    total_defects_gt = 0
    total_defects_detected = 0
    total_duplicates_detected = 0
    
    for vase_id, r in results.items():
        ca = r["case_a"]
        cb = r["case_b"]
        
        ca_status = f"{ca['severity']} ({ca['defects_count']} def)"
        cb_status = f"{cb['severity']} ({cb['defects_count']} unq, {cb['duplicates']} dup)"
        print(f"{vase_id:<6} | {r['desc'][:32]:<32} | {ca_status:<16} | {cb_status:<22}")
        
        total_views_intact += 4
        fp_views_intact += sum(1 for cnt in ca["view_counts"].values() if cnt > 0)
        
        # In Case B: 3 unique GT defects per vase (1 crack, 1 chip, 1 stain)
        total_defects_gt += 3
        total_defects_detected += cb["defects_count"]
        total_duplicates_detected += cb["duplicates"]
        
    fpr = (fp_views_intact / float(total_views_intact)) * 100.0
    print("-" * 80)
    print(f"Total Intact Views Tested   : {total_views_intact}")
    print(f"False Positive Views (FP)   : {fp_views_intact} (FPR = {fpr:.2f}%)")
    print(f"Ground Truth Defects (GT)   : {total_defects_gt} unique physical defects")
    print(f"Detected Unique Defects     : {total_defects_detected}")
    print(f"Total 3D Duplicates Merged  : {total_duplicates_detected} adjacent view pairs")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    run_multi_vase_benchmark()
