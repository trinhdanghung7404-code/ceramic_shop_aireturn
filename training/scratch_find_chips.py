import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()

for sc in ["D3", "D5"]:
    gt_file = os.path.join(r"E:\Ceramic_Defect_Benchmark", f"ground_truth_{sc}.json")
    records = [x for x in json.load(open(gt_file, encoding="utf-8")) if x["defect_type"] == "chip"]
    matched = []
    print(f"\n--- Scanning Chip cases in {sc} ({len(records)} images) ---")
    t0 = time.time()
    for idx, r in enumerate(records):
        prof_id = f"{r['vase_id']}_{r['view_name']}"
        res = pipe.inspect_return(r["image_path"], prof_id, ablation_mode="B")
        gx, gy, gw, gh = r["bbox_xywh"]
        gt_x = (gx + gw / 2.0) / float(r["image_size"][0])
        gt_y = (gy + gh / 2.0) / float(r["image_size"][1])
        
        for d in res.get("defects", []):
            dist = np.sqrt((d["x_norm"] - gt_x)**2 + (d["y_norm"] - gt_y)**2)
            if dist <= 0.15:
                matched.append({
                    "item_id": r["item_id"],
                    "cat": d["category"],
                    "label": d["label"],
                    "dist": float(dist),
                    "gt_bbox": r["bbox_xywh"],
                    "det_bbox": d["bbox"]
                })
                print(f"[{idx+1}/{len(records)}] MATCH: {r['item_id']} | Cat: {d['category']} | Label: {d['label']} | Dist: {dist:.3f}")
        if (idx + 1) % 20 == 0:
            print(f"  Processed {idx+1}/{len(records)} ({time.time()-t0:.1f}s)...")
    print(f"Total matched for {sc}: {len(matched)}")
    print(json.dumps(matched, indent=2))
