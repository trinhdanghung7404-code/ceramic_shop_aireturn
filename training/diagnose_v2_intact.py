import os
import sys
import json

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline_v2 import ReferencePipelineV2

pipe = ReferencePipelineV2()

# 1. Check B22 items in ground truth D1
gt_d1 = json.load(open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json", encoding="utf-8"))
b22_items = [x for x in gt_d1 if x["vase_id"] == "B22"]
print(f"Total B22 items in D1: {len(b22_items)}")
for it in b22_items[:5]:
    print(" ", it["item_id"], it["image_path"])

# 2. Check Intact B1 front
intact_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"
prof_id = "B1_01_front"
res = pipe.inspect_return(intact_p, prof_id)
print("\n--- Intact B1 Front inspection ---")
print("is_damaged:", res.get("is_damaged"))
print("defect_count:", res.get("defect_count"))
for d in res.get("defects", []):
    print("  Defect:", d["category"], d["label"], d["bbox"], "area:", d["area_pixels"], "dino:", d["dino_probs"])
