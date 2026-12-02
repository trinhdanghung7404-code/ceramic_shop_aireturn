import os
import sys
import json

sys.stdout.reconfigure(encoding='utf-8')
BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"

skus = ["B1", "B5", "B14", "B21", "B22"]
views = ["front", "back", "left", "right"]

all_gt = []

for sku in skus:
    dir_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective")
    reps = [f for f in os.listdir(dir_p) if f.endswith("_report.json")]
    for r in reps:
        with open(os.path.join(dir_p, r), "r", encoding="utf-8") as f:
            data = json.load(f)
            # Find matching view
            for d in data.get("defects", []):
                all_gt.append({
                    "sku": sku,
                    "report_file": r,
                    "category": d.get("category"),
                    "bbox": d.get("bbox"),
                    "area_pixels": d.get("area_pixels"),
                    "label": d.get("label"),
                    "x_norm": d.get("x_norm"),
                    "y_norm": d.get("y_norm"),
                })

print(f"Tổng số GT defects tìm thấy trong reports: {len(all_gt)}")
for i, g in enumerate(all_gt):
    print(f"{i+1}. {g['sku']} - {g['report_file']} - Cat: {g['category']} - BBox: {g['bbox']} - y_norm: {g.get('y_norm')}")
