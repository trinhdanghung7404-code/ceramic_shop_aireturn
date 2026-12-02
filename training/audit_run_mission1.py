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

def run_chip_audit():
    print("=" * 80)
    print("KIỂM ĐỊNH ĐỘC LẬP: 5 CA CHIP (CASE B)")
    print("=" * 80)
    chip_cases = [
        {"id": "CHIP-1", "sku": "B14", "view": "front", "gt": [360, 95, 25, 22]},
        {"id": "CHIP-2", "sku": "B14", "view": "front", "gt": [514, 60, 67, 166]},
        {"id": "CHIP-3", "sku": "B21", "view": "front", "gt": [398, 80, 26, 30]},
        {"id": "CHIP-4", "sku": "B22", "view": "front", "gt": [375, 91, 21, 22]},
        {"id": "CHIP-5", "sku": "B22", "view": "left", "gt": [631, 95, 29, 20]},
    ]
    chip_results = []
    for c in chip_cases:
        cid, sku, v, gt = c["id"], c["sku"], c["view"], c["gt"]
        gx, gy, gw, gh = gt
        img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B")
        defects = res.get("defects", [])
        
        matched = []
        for d in defects:
            bx, by, bw, bh = d["bbox"]
            xi1, yi1 = max(gx, bx), max(gy, by)
            xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
            if xi2 > xi1 and yi2 > yi1:
                inter = (xi2 - xi1) * (yi2 - yi1)
                cov = inter / float(gw * gh)
                matched.append((d, cov))
                
        status = "FAIL"
        cov_max = 0.0
        best_d = None
        if matched:
            matched.sort(key=lambda x: x[1], reverse=True)
            best_d, cov_max = matched[0]
            status = "PASS" if cov_max >= 0.20 else "LOW_COV"
            
        print(f"[{cid}] {sku} {v} GT: {gt} -> Status: {status} (Cov: {cov_max*100:.1f}%)")
        if best_d:
            print(f"      Matched BBox: {best_d['bbox']} | Cat: {best_d['category']} | Label: {best_d['label']}")
        else:
            print(f"      No overlap! Total defects detected: {len(defects)}")
        chip_results.append({"id": cid, "status": status, "cov": cov_max, "best_d": best_d})
    return chip_results

def run_crack_audit():
    print("\n" + "=" * 80)
    print("KIỂM ĐỊNH ĐỘC LẬP: 4 CA CRACK (CASE B)")
    print("=" * 80)
    crack_cases = [
        {"id": "CRACK-1", "sku": "B1", "view": "front", "gt": [513, 59, 124, 199]},
        {"id": "CRACK-2", "sku": "B5", "view": "front", "gt": [512, 60, 164, 193]},
        {"id": "CRACK-3", "sku": "B21", "view": "front", "gt": [477, 63, 97, 186]},
        {"id": "CRACK-4", "sku": "B22", "view": "front", "gt": [509, 60, 184, 187]},
    ]
    crack_results = []
    for c in crack_cases:
        cid, sku, v, gt = c["id"], c["sku"], c["view"], c["gt"]
        gx, gy, gw, gh = gt
        img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B")
        defects = res.get("defects", [])
        
        matched = []
        for d in defects:
            bx, by, bw, bh = d["bbox"]
            xi1, yi1 = max(gx, bx), max(gy, by)
            xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
            if xi2 > xi1 and yi2 > yi1:
                inter = (xi2 - xi1) * (yi2 - yi1)
                cov = inter / float(gw * gh)
                matched.append((d, cov))
        status = "FAIL"
        cov_max = 0.0
        best_d = None
        if matched:
            matched.sort(key=lambda x: x[1], reverse=True)
            best_d, cov_max = matched[0]
            status = "PASS" if cov_max >= 0.35 and best_d.get("category") == "crack" else "WRONG_CAT"
        print(f"[{cid}] {sku} {v} GT: {gt} -> Status: {status} (Cov: {cov_max*100:.1f}%)")
        if best_d:
            print(f"      Matched BBox: {best_d['bbox']} | Cat: {best_d['category']} | Label: {best_d['label']}")
        crack_results.append({"id": cid, "status": status, "cov": cov_max, "best_d": best_d})
    return crack_results

def run_intact_audit():
    print("\n" + "=" * 80)
    print("KIỂM ĐỊNH ĐỘC LẬP: 30 ẢNH INTACT BENCHMARK (NEGATIVE TEST)")
    print("=" * 80)
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    meta_p = os.path.join(intact_dir, "intact_30_metadata.json")
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    false_alarms = []
    for item in meta:
        fn = item["filename"]
        sku = item["sku"]
        v = item["view"]
        img_p = os.path.join(intact_dir, fn)
        prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B")
        defects = res.get("defects", [])
        is_dam = res.get("is_damaged", False)
        if is_dam or len(defects) > 0:
            print(f"[FALSE ALARM] {fn}: detected {len(defects)} defect(s)!")
            for d in defects:
                print(f"   - Box: {d['bbox']} | Cat: {d['category']} | Label: {d['label']}")
            false_alarms.append((fn, defects))
        else:
            # print(f"[PASS] {fn}: 0 defects")
            pass
    print(f"Total False Alarms on 30 Intact: {len(false_alarms)} / 30 ({len(false_alarms)/30*100:.1f}%)")
    return false_alarms

if __name__ == "__main__":
    c_res = run_chip_audit()
    cr_res = run_crack_audit()
    int_fa = run_intact_audit()
    print("\n" + "=" * 80)
    print("TỔNG KẾT NHANH:")
    print(f"  • Chip: {sum(1 for x in c_res if x['status']=='PASS')}/5")
    print(f"  • Crack: {sum(1 for x in cr_res if x['status']=='PASS')}/4")
    print(f"  • Intact False Alarms: {len(int_fa)}/30")
    print("=" * 80)
