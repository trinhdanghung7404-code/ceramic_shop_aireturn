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

def audit_all():
    print("=" * 80)
    print("KIỂM ĐỊNH ĐỘC LẬP NHIỆM VỤ 1: CHUYỂN QUYỀN LỌC ỨNG VIÊN CHO CD-MLP")
    print("=" * 80)

    # 1. 5 CA STAIN
    stains = [
        {"id": "STAIN-1", "sku": "B1", "view": "left", "gt": [556, 656, 51, 46]},
        {"id": "STAIN-2", "sku": "B5", "view": "left", "gt": [397, 719, 59, 62]},
        {"id": "STAIN-3", "sku": "B14", "view": "left", "gt": [454, 634, 57, 48]},
        {"id": "STAIN-4", "sku": "B21", "view": "left", "gt": [493, 681, 64, 64]},
        {"id": "STAIN-5", "sku": "B22", "view": "left", "gt": [547, 701, 51, 44]}
    ]
    stain_res = []
    print("\n--- 1. ĐỐI SOÁT 5 CA STAIN ---")
    for s in stains:
        sid, sku, v, gt = s["id"], s["sku"], s["view"], s["gt"]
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
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gw * gh)
                matched.append((d, cov))
        cov_max = 0.0
        best_d = None
        status = "FAIL"
        if matched:
            matched.sort(key=lambda x: x[1], reverse=True)
            best_d, cov_max = matched[0]
            status = "PASS" if cov_max >= 0.35 and best_d.get("category") == "stain" else "FAIL"
        print(f"[{sid}] {sku} {v} GT: {gt} -> Status: {status} (Cov: {cov_max*100:.1f}%)")
        stain_res.append({"id": sid, "status": status, "cov": cov_max, "best_d": best_d})

    # 2. 5 CA CHIP
    chips = [
        {"id": "CHIP-1", "sku": "B14", "view": "front", "gt": [360, 95, 25, 22]},
        {"id": "CHIP-2", "sku": "B14", "view": "front", "gt": [514, 60, 67, 166]},
        {"id": "CHIP-3", "sku": "B21", "view": "front", "gt": [398, 80, 26, 30]},
        {"id": "CHIP-4", "sku": "B22", "view": "front", "gt": [375, 91, 21, 22]},
        {"id": "CHIP-5", "sku": "B22", "view": "left", "gt": [631, 95, 29, 20]}
    ]
    chip_res = []
    print("\n--- 2. ĐỐI SOÁT 5 CA CHIP (KIỂM TRA HỒI QUY) ---")
    for c in chips:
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
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gw * gh)
                matched.append((d, cov))
        cov_max = 0.0
        best_d = None
        status = "FAIL"
        if matched:
            matched.sort(key=lambda x: x[1], reverse=True)
            best_d, cov_max = matched[0]
            status = "PASS" if cov_max >= 0.20 else "FAIL"
        print(f"[{cid}] {sku} {v} GT: {gt} -> Status: {status} (Cov: {cov_max*100:.1f}%)")
        chip_res.append({"id": cid, "status": status, "cov": cov_max, "best_d": best_d})

    # 3. 4 CA CRACK
    cracks = [
        {"id": "CRACK-1", "sku": "B1", "view": "front", "gt": [513, 59, 124, 199]},
        {"id": "CRACK-2", "sku": "B5", "view": "front", "gt": [512, 60, 164, 193]},
        {"id": "CRACK-3", "sku": "B21", "view": "front", "gt": [477, 63, 97, 186]},
        {"id": "CRACK-4", "sku": "B22", "view": "front", "gt": [509, 60, 184, 187]}
    ]
    crack_res = []
    print("\n--- 3. ĐỐI SOÁT 4 CA CRACK (KIỂM TRA HỒI QUY) ---")
    for c in cracks:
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
                cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gw * gh)
                matched.append((d, cov))
        cov_max = 0.0
        best_d = None
        status = "FAIL"
        if matched:
            matched.sort(key=lambda x: x[1], reverse=True)
            best_d, cov_max = matched[0]
            status = "PASS" if cov_max >= 0.35 and best_d.get("category") == "crack" else "FAIL"
        print(f"[{cid}] {sku} {v} GT: {gt} -> Status: {status} (Cov: {cov_max*100:.1f}%)")
        crack_res.append({"id": cid, "status": status, "cov": cov_max, "best_d": best_d})

    # 4. 30 ẢNH INTACT
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    meta_p = os.path.join(intact_dir, "intact_30_metadata.json")
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    print("\n--- 4. ĐỐI SOÁT 30 ẢNH INTACT (NEGATIVE TEST & FALSE ALARM RATE) ---")
    false_alarms = []
    for item in meta:
        fn, sku, v = item["filename"], item["sku"], item["view"]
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
    print(f"Total False Alarms on 30 Intact: {len(false_alarms)} / 30 ({len(false_alarms)/30*100:.1f}%)")

    # 5. TEST CA SỢI CHỈ ĐỎ (66379f44)
    print("\n--- 5. KIỂM ĐỊNH TRÊN SESSION SỢI CHỈ ĐỎ (66379f44) ---")
    thread_img = os.path.join(BASE_DIR, "uploads", "66379f44", "customer_front_processed.png")
    res_thread = pipe.inspect_return(thread_img, "B22_01_front", ablation_mode="B")
    t_defects = res_thread.get("defects", [])
    print(f"Session 66379f44 front -> is_damaged: {res_thread.get('is_damaged')}, Total defects: {len(t_defects)}")
    total_detected_area = sum(d.get("area_pixels", 0) for d in t_defects)
    print(f"Total detected defect area: {total_detected_area:.1f} pixels")
    for idx, d in enumerate(t_defects, 1):
        print(f"   {idx}. Box: {d['bbox']} | Area: {d.get('area_pixels')} | Cat: {d['category']} | Label: {d['label']}")

    print("\n" + "=" * 80)
    print("TỔNG KẾT NGHIỆM THU ĐỘC LẬP NHIỆM VỤ 1:")
    print(f"  • STAIN: {sum(1 for x in stain_res if x['status']=='PASS')}/5")
    print(f"  • CHIP:  {sum(1 for x in chip_res if x['status']=='PASS')}/5")
    print(f"  • CRACK: {sum(1 for x in crack_res if x['status']=='PASS')}/4")
    print(f"  • INTACT FALSE ALARMS: {len(false_alarms)}/30 (FPR = {len(false_alarms)/30*100:.1f}%)")
    print(f"  • RED THREAD DETECTED: {len(t_defects)} clusters ({total_detected_area:.1f} px detected)")
    print("=" * 80)

if __name__ == "__main__":
    audit_all()
