"""
training/benchmark_all_20_vases.py
==================================
Chương trình tự động tạo bộ dữ liệu kiểm thử, thực thi thẩm định tự động,
và dọn dẹp sạch sẽ dữ liệu trên TOÀN BỘ 20 DÒNG BÌNH GỐM (B1 đến B22):

Kịch bản kiểm thử trên mỗi bình:
1. Scenario 1 (Displaced Intact): 4 ảnh bị dịch chuyển/rung lắc/lệch góc (dx, dy, angle, scale, glare) nhưng LÀNH LẶN
   -> Kiểm chứng khả năng triệt tiêu báo lỗi giả (FPR = 0.00%) trên toàn bộ kho bình.
2. Scenario 2 (1 Defective View): 1 ảnh có vết nứt (Front: Crack) + 3 ảnh lành lặn
   -> Kiểm chứng tỷ lệ nhận diện khuyết tật đơn lẻ và khả năng giữ sạch các góc lành.
3. Scenario 3 (2 Defective Views): 2 ảnh lỗi đa dạng (Front: Crack, Left: Stain) + 2 ảnh lành lặn
   -> Kiểm chứng phân loại đa khuyết tật (vết nứt cơ học + vết ố màu men).

Quản lý dữ liệu:
- Toàn bộ dữ liệu ảnh và kết quả trung gian lưu trong thư mục tạm: data/temp_all_vases_workspace/
- Khối try ... finally bảo đảm dọn dẹp (shutil.rmtree) sạch sẽ 100% dữ liệu tạm sau khi hoàn tất.
"""

import os
import sys
import cv2
import json
import time
import shutil
import numpy as np
import torch
from typing import Dict, List, Tuple, Any

# Ép cache PyTorch sang ổ E nếu có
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
from tests.demo_inspection_b22 import add_realistic_mobile_perturbations

TEMP_WORKSPACE = os.path.join(PROJECT_ROOT, "data", "temp_all_vases_workspace")


def apply_camera_displacement(img_bgr: np.ndarray, mask: np.ndarray, tx: float, ty: float, angle_deg: float, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mô phỏng dịch chuyển máy ảnh di động: translation (tx, ty), rotation (angle_deg), scale."""
    h, w = img_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    displaced_bgr = cv2.warpAffine(img_bgr, M, (w, h), borderValue=(255, 255, 255))
    displaced_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return displaced_bgr, displaced_mask


def load_vase_references(vase_id: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Vase3DSurfaceModel]]:
    """Tải 4 góc ảnh gốc và khởi tạo mô hình hình học 3D của bình."""
    vase_ref_dir = os.path.join(PROJECT_ROOT, "data", "references", vase_id)
    views = ["front", "back", "left", "right"]
    ref_imgs = {}
    masks = {}
    geos = {}
    
    for v in views:
        p = os.path.join(vase_ref_dir, f"{v}.png")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing reference image for {vase_id} view {v}: {p}")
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
        
    return ref_imgs, masks, geos


def generate_scenario_images(
    scenario_id: str,
    vase_id: str,
    ref_imgs: Dict[str, np.ndarray],
    masks: Dict[str, np.ndarray],
    geos: Dict[str, Vase3DSurfaceModel],
    session_dir: str
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Sinh 4 ảnh cho từng kịch bản kiểm thử và trả về ground-truth labels."""
    os.makedirs(session_dir, exist_ok=True)
    out_paths = {}
    views = ["front", "back", "left", "right"]
    gt = {
        "scenario_id": scenario_id,
        "vase_id": vase_id,
        "expected_defects": {},
        "expected_severity": "INTACT"
    }
    
    np.random.seed(200 + hash(f"{vase_id}_{scenario_id}") % 10000)

    if scenario_id == "scen_1_displaced_intact":
        # 4 ảnh dịch chuyển / rung lắc / lệch góc nhưng HOÀN TOÀN LÀNH LẶN
        gt["expected_severity"] = "INTACT"
        gt["expected_defects"] = {"front": [], "back": [], "left": [], "right": []}
        
        transforms = {
            "front": {"tx": 5.0,  "ty": -4.0, "angle": 1.5,  "scale": 1.01},
            "back":  {"tx": -5.0, "ty": 4.0,  "angle": -1.2, "scale": 0.99},
            "left":  {"tx": 4.0,  "ty": 5.0,  "angle": 1.0,  "scale": 1.01},
            "right": {"tx": -4.0, "ty": -5.0, "angle": -1.5, "scale": 0.99}
        }
        for v in views:
            t = transforms[v]
            sh_bgr, sh_mask = apply_camera_displacement(ref_imgs[v], masks[v], t["tx"], t["ty"], t["angle"], t["scale"])
            pert = add_realistic_mobile_perturbations(sh_bgr, sh_mask, add_glare=True)
            p_v = os.path.join(session_dir, f"{v}.png")
            cv2.imwrite(p_v, pert)
            out_paths[v] = p_v

    elif scenario_id == "scen_2_single_defect_crack":
        # 1 ảnh lỗi (front: crack), 3 ảnh lành
        gt["expected_severity"] = "DEFECTIVE"
        gt["expected_defects"] = {"front": ["crack"], "back": [], "left": [], "right": []}
        
        # Front: Macro Crack
        front_mod = ref_imgs["front"].copy()
        front_mod, _, _ = _inject_macro_rim_crack(geos["front"], front_mod)
        front_mod = add_realistic_mobile_perturbations(front_mod, masks["front"], add_glare=True)
        p_front = os.path.join(session_dir, "front.png")
        cv2.imwrite(p_front, front_mod)
        out_paths["front"] = p_front
        
        # Back, Left, Right: Lành lặn + mobile perturbations
        for v in ["back", "left", "right"]:
            img_pert = add_realistic_mobile_perturbations(ref_imgs[v], masks[v], add_glare=True)
            p_v = os.path.join(session_dir, f"{v}.png")
            cv2.imwrite(p_v, img_pert)
            out_paths[v] = p_v

    elif scenario_id == "scen_3_multi_defect_indep":
        # 2 ảnh lỗi độc lập (front: crack, left: stain), 2 ảnh lành
        gt["expected_severity"] = "DEFECTIVE"
        gt["expected_defects"] = {"front": ["crack"], "left": ["stain"], "back": [], "right": []}
        
        # Front: Crack
        front_mod = ref_imgs["front"].copy()
        front_mod, _, _ = _inject_macro_rim_crack(geos["front"], front_mod)
        front_mod = add_realistic_mobile_perturbations(front_mod, masks["front"], add_glare=True)
        p_front = os.path.join(session_dir, "front.png")
        cv2.imwrite(p_front, front_mod)
        out_paths["front"] = p_front
        
        # Left: Stain
        left_mod = ref_imgs["left"].copy()
        left_mod, _, _ = _inject_tea_coffee_stain(geos["left"], left_mod)
        left_mod = add_realistic_mobile_perturbations(left_mod, masks["left"], add_glare=True)
        p_left = os.path.join(session_dir, "left.png")
        cv2.imwrite(p_left, left_mod)
        out_paths["left"] = p_left
        
        # Back, Right: Lành lặn
        for v in ["back", "right"]:
            img_pert = add_realistic_mobile_perturbations(ref_imgs[v], masks[v], add_glare=True)
            p_v = os.path.join(session_dir, f"{v}.png")
            cv2.imwrite(p_v, img_pert)
            out_paths[v] = p_v

    return out_paths, gt


def evaluate_session_results(session_res: Dict[str, Any], gt: Dict[str, Any]) -> Dict[str, Any]:
    """So sánh kết quả thẩm định thực tế với Ground Truth."""
    view_reports = session_res.get("view_reports", {})
    views = ["front", "back", "left", "right"]
    
    tp_views = 0
    fp_views = 0
    fn_views = 0
    tn_views = 0
    
    detected_cats_per_view = {}
    for v in views:
        rep = view_reports.get(v, {})
        defects = rep.get("defects", [])
        cnt = len(defects)
        cats = [d.get("category") for d in defects]
        detected_cats_per_view[v] = cats
        
        gt_defects = gt["expected_defects"].get(v, [])
        is_gt_defective = len(gt_defects) > 0
        is_detected_defective = cnt > 0
        
        if is_gt_defective and is_detected_defective:
            tp_views += 1
        elif not is_gt_defective and not is_detected_defective:
            tn_views += 1
        elif not is_gt_defective and is_detected_defective:
            fp_views += 1
        elif is_gt_defective and not is_detected_defective:
            fn_views += 1

    unique_defects = session_res.get("deduplicated_defect_count", 0)
    severity = session_res.get("severity", "INTACT")
    
    return {
        "scenario_id": gt["scenario_id"],
        "vase_id": gt["vase_id"],
        "expected_severity": gt["expected_severity"],
        "actual_severity": severity,
        "severity_matched": (gt["expected_severity"] == severity),
        "tp_views": tp_views,
        "tn_views": tn_views,
        "fp_views": fp_views,
        "fn_views": fn_views,
        "unique_defects": unique_defects,
        "detected_cats": detected_cats_per_view,
        "category_counts": session_res.get("category_counts", {})
    }


def run_all_vases_benchmark():
    print("=" * 90)
    print("      EXHAUSTIVE CERAMIC INSPECTION BENCHMARK ACROSS ALL 20 VASES (B1 -> B22)      ")
    print("=" * 90)
    
    # Phát hiện toàn bộ các bình có trong data/references
    ref_root = os.path.join(PROJECT_ROOT, "data", "references")
    all_vases = sorted([d for d in os.listdir(ref_root) if os.path.isdir(os.path.join(ref_root, d)) and d.startswith("B")],
                       key=lambda x: int(x[1:]) if x[1:].isdigit() else 999)
    
    print(f"[DISCOVERY] Found {len(all_vases)} vase models: {', '.join(all_vases)}")
    
    if os.path.exists(TEMP_WORKSPACE):
        shutil.rmtree(TEMP_WORKSPACE, ignore_errors=True)
    os.makedirs(TEMP_WORKSPACE, exist_ok=True)
    
    pipe = ReferencePipeline(profiles_dir=PROFILES_DIR)
    
    scenarios = [
        ("scen_1_displaced_intact",   "4 Displaced Intact Views (FPR Check)"),
        ("scen_2_single_defect_crack", "1 Defective View (Crack) + 3 Intact Views"),
        ("scen_3_multi_defect_indep",  "2 Defective Views (Crack, Stain) + 2 Intact Views")
    ]
    
    all_records = []
    vase_summaries = {}
    start_time = time.time()
    
    try:
        for idx, vase_id in enumerate(all_vases, 1):
            t_vase_start = time.time()
            print(f"\n[{idx:02d}/{len(all_vases):02d}] Processing Vase {vase_id}...")
            ref_imgs, masks, geos = load_vase_references(vase_id)
            
            v_tp = 0
            v_tn = 0
            v_fp = 0
            v_fn = 0
            v_sessions = []
            
            for sc_id, sc_name in scenarios:
                sess_dir = os.path.join(TEMP_WORKSPACE, f"{vase_id}_{sc_id}")
                view_paths, gt = generate_scenario_images(sc_id, vase_id, ref_imgs, masks, geos, sess_dir)
                
                t0 = time.time()
                session_res = pipe.inspect_session(vase_id, view_paths, output_dir=sess_dir)
                dur = time.time() - t0
                
                eval_rec = evaluate_session_results(session_res, gt)
                eval_rec["duration_sec"] = round(dur, 2)
                eval_rec["sc_name"] = sc_name
                all_records.append(eval_rec)
                
                v_tp += eval_rec["tp_views"]
                v_tn += eval_rec["tn_views"]
                v_fp += eval_rec["fp_views"]
                v_fn += eval_rec["fn_views"]
                v_sessions.append(eval_rec)
                
                status_icon = "[PASS]" if (eval_rec["fp_views"] == 0 and eval_rec["fn_views"] == 0) else "[WARN]"
                print(f"  {status_icon} [{sc_id:<26}] {eval_rec['actual_severity']:<10} | "
                      f"Unq: {eval_rec['unique_defects']} | TP:{eval_rec['tp_views']} TN:{eval_rec['tn_views']} "
                      f"FP:{eval_rec['fp_views']} FN:{eval_rec['fn_views']} | {dur:.2f}s")
                
            vase_time = time.time() - t_vase_start
            v_intact = v_tn + v_fp
            v_defective = v_tp + v_fn
            v_fpr = (v_fp / float(v_intact)) * 100.0 if v_intact > 0 else 0.0
            v_recall = (v_tp / float(v_defective)) * 100.0 if v_defective > 0 else 0.0
            
            vase_summaries[vase_id] = {
                "duration_sec": round(vase_time, 2),
                "tp": v_tp, "tn": v_tn, "fp": v_fp, "fn": v_fn,
                "fpr": round(v_fpr, 2),
                "recall": round(v_recall, 2),
                "accuracy": round(((v_tp + v_tn) / float(v_tp + v_tn + v_fp + v_fn)) * 100.0, 2)
            }
            print(f"  --> {vase_id} Complete in {vase_time:.1f}s | Recall: {v_recall:.1f}% | FPR: {v_fpr:.1f}%")
            
    finally:
        # Dọn dẹp sạch sẽ 100% thư mục tạm
        print("\n" + "=" * 90)
        print("[DATA CLEANUP] Cleaning up temporary workspace: " + TEMP_WORKSPACE)
        shutil.rmtree(TEMP_WORKSPACE, ignore_errors=True)
        if not os.path.exists(TEMP_WORKSPACE):
            print("[DATA CLEANUP] Cleaned successfully. Zero residual files on disk.")
            
    total_time = time.time() - start_time
    total_sessions = len(all_records)
    total_views = total_sessions * 4
    total_tp = sum(r["tp_views"] for r in all_records)
    total_tn = sum(r["tn_views"] for r in all_records)
    total_fp = sum(r["fp_views"] for r in all_records)
    total_fn = sum(r["fn_views"] for r in all_records)
    
    intact_views = total_tn + total_fp
    defective_views = total_tp + total_fn
    
    global_fpr = (total_fp / float(intact_views)) * 100.0 if intact_views > 0 else 0.0
    global_recall = (total_tp / float(defective_views)) * 100.0 if defective_views > 0 else 0.0
    global_acc = ((total_tp + total_tn) / float(total_views)) * 100.0 if total_views > 0 else 0.0
    
    print("\n" + "=" * 90)
    print("                     ALL 20 VASES BENCHMARK QUANTITATIVE SUMMARY             ")
    print("=" * 90)
    print(f"Total Vases Tested                   : {len(all_vases)} vase variants")
    print(f"Total Multi-View Sessions Executed   : {total_sessions} sessions (20 vases x 3 scenarios)")
    print(f"Total Individual Views Inspected     : {total_views} views")
    print(f"Total Execution Duration             : {total_time:.2f} seconds ({total_time / total_views:.2f}s per view)")
    print("-" * 90)
    print(f"True Positives (TP) Defective Views  : {total_tp} / {defective_views} (Defect Recall = {global_recall:.2f}%)")
    print(f"True Negatives (TN) Intact Views     : {total_tn} / {intact_views}")
    print(f"False Positives (FP) Views           : {total_fp} (False Positive Rate FPR = {global_fpr:.2f}%)")
    print(f"False Negatives (FN) Views           : {total_fn}")
    print(f"Overall View Classification Accuracy : {global_acc:.2f}%")
    print("-" * 90)
    
    # Kiểm tra tỷ lệ bình lỗi ở cấp Session
    defective_sessions = [r for r in all_records if r["scenario_id"] in ("scen_2_single_defect_crack", "scen_3_multi_defect_indep")]
    correct_session_detect = sum(1 for r in defective_sessions if r["actual_severity"] in ("DEFECTIVE", "SEVERE_DAMAGE"))
    session_recall = (correct_session_detect / float(len(defective_sessions))) * 100.0 if defective_sessions else 0.0
    print(f"Session-Level Damaged Recall         : {correct_session_detect} / {len(defective_sessions)} ({session_recall:.2f}%)")
    print("=" * 90)
    
    # Bảng chi tiết từng bình
    print(f"\n{'Vase ID':<8} | {'Recall':<10} | {'FPR':<10} | {'Accuracy':<10} | {'Duration (s)':<12}")
    print("-" * 60)
    for vid, vs in vase_summaries.items():
        print(f"{vid:<8} | {vs['recall']:>6.1f}%    | {vs['fpr']:>6.1f}%    | {vs['accuracy']:>6.1f}%    | {vs['duration_sec']:>8.1f}s")
    print("=" * 60)
    
    summary_path = os.path.join(PROJECT_ROOT, "training", "all_20_vases_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_vases": len(all_vases),
            "total_sessions": total_sessions,
            "total_views": total_views,
            "total_duration_sec": total_time,
            "global_recall": global_recall,
            "global_fpr": global_fpr,
            "global_accuracy": global_acc,
            "session_damage_recall": session_recall,
            "total_tp": total_tp,
            "total_tn": total_tn,
            "total_fp": total_fp,
            "total_fn": total_fn,
            "vase_summaries": vase_summaries,
            "records": all_records
        }, f, indent=2, ensure_ascii=False)
        
    print(f"\n[REPORT] Saved full evaluation summary JSON to: {summary_path}")


if __name__ == "__main__":
    run_all_vases_benchmark()
