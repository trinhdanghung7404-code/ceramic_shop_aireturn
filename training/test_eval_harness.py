import os
import sys
import json
import time
import numpy as np

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()

def test_eval_sample():
    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    records = json.load(open(gt_file, encoding="utf-8"))[:5]

    for item in records:
        img_p = item["image_path"]
        vase_id = item["vase_id"]
        view_name = item["view_name"]
        prof_id = f"{vase_id}_{view_name}"
        gt_type = item["defect_type"]
        gx, gy, gw, gh = item["bbox_xywh"]
        img_w, img_h = item["image_size"]

        gt_x_norm = (gx + gw / 2.0) / float(img_w)
        gt_y_norm = (gy + gh / 2.0) / float(img_h)

        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B")
        defects = res.get("defects", [])
        is_dam = res.get("is_damaged", False)

        matched_defects = []
        for d in defects:
            dx_norm = d.get("x_norm", 0)
            dy_norm = d.get("y_norm", 0)
            dist = np.sqrt((dx_norm - gt_x_norm)**2 + (dy_norm - gt_y_norm)**2)
            if dist <= 0.15:
                matched_defects.append((d, dist))

        print(f"Item: {item['item_id']} ({gt_type}) -> is_damaged: {is_dam}, defects: {len(defects)}, matched: {len(matched_defects)}")
        if matched_defects:
            best_d, dist = min(matched_defects, key=lambda x: x[1])
            print(f"   Matched: Cat={best_d['category']} (Expected {gt_type}), Dist={dist:.4f}")

test_eval_sample()
