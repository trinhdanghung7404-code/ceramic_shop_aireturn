import json
import numpy as np

gt_d1 = json.load(open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json", encoding="utf-8"))
chips = [x for x in gt_d1 if x["defect_type"] == "chip"]

print(f"Total chip instances in GT: {len(chips)}")

rim_chips = []      # y_norm <= 0.08
body_chips = []     # 0.08 < y_norm <= 0.85
base_chips = []     # y_norm > 0.85

for c in chips:
    gx, gy, gw, gh = c["bbox_xywh"]
    img_w, img_h = c["image_size"]
    cy = gy + gh / 2.0
    y_norm = cy / float(img_h)
    
    info = {
        "item_id": c["item_id"],
        "vase_id": c["vase_id"],
        "view": c["view_name"],
        "bbox": c["bbox_xywh"],
        "y_norm": round(y_norm, 4)
    }
    
    if y_norm <= 0.08:
        rim_chips.append(info)
    elif y_norm <= 0.85:
        body_chips.append(info)
    else:
        base_chips.append(info)

print(f"Rim chips (y_norm <= 0.08): {len(rim_chips)}")
print(f"Body chips (0.08 < y_norm <= 0.85): {len(body_chips)}")
print(f"Base chips (y_norm > 0.85): {len(base_chips)}")

print("\nSample Rim chips:")
for r in rim_chips[:5]:
    print(" ", r)

print("\nSample Body chips:")
for b in body_chips[:5]:
    print(" ", b)

print("\nSample Base chips:")
for bs in base_chips[:5]:
    print(" ", bs)
