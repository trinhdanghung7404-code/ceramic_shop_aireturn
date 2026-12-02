import os
import sys
import json
import cv2
import numpy as np

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()
views = ["front", "back", "left", "right"]
sessions = ["66379f44", "391b5fd1", "a6221fba", "01d95c31"]

print("=" * 80)
print("KIỂM TRA CÁC PHIÊN CHỤP SỢI CHỈ ĐỎ (B22)")
print("=" * 80)

for sid in sessions:
    s_dir = os.path.join(BASE_DIR, "uploads", sid)
    if not os.path.exists(s_dir):
        continue
    print(f"\n--- SESSION: {sid} ---")
    for idx, v in enumerate(views, 1):
        img_p = os.path.join(s_dir, f"customer_{v}_processed.png")
        if not os.path.exists(img_p):
            img_p = os.path.join(s_dir, f"{v}.jpg")
        if not os.path.exists(img_p):
            continue
        prof_id = f"B22_0{idx}_{v}"
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B")
        defects = res.get("defects", [])
        is_dam = res.get("is_damaged", False)
        print(f"[{v.upper()}] is_damaged: {is_dam} | defect count: {len(defects)}")
        for d in defects:
            print(f"    - Cat: {d.get('category')} | Label: {d.get('label')} | BBox: {d.get('bbox')}")
