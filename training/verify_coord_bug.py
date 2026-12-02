import json
import numpy as np

rep = json.load(open(r"C:\Users\Admin\Documents\Module4_AIReturn\uploads\B1_01_front_B1_01_front_chip_00_report.json"))
all_gt = json.load(open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"))
gt = next(x for x in all_gt if x["item_id"] == "B1_01_front_chip_00")

print("=== GROUND TRUTH ===")
print("item_id:", gt["item_id"])
print("bbox_xywh:", gt["bbox_xywh"])
print("image_size:", gt["image_size"])
gx, gy, gw, gh = gt["bbox_xywh"]
img_w, img_h = gt["image_size"]

gt_x_norm_raw = (gx + gw / 2.0) / float(img_w)
gt_y_norm_raw = (gy + gh / 2.0) / float(img_h)
print(f"audit script gt_norm: x={gt_x_norm_raw:.4f}, y={gt_y_norm_raw:.4f}")

# What pipeline returned:
print("\n=== PIPELINE DETECTED DEFECTS ===")
for i, d in enumerate(rep.get("defects", [])):
    dx = d["x_norm"]
    dy = d["y_norm"]
    dist = np.sqrt((dx - gt_x_norm_raw)**2 + (dy - gt_y_norm_raw)**2)
    print(f"Defect {i}: cat={d['category']}, label={d['label']}, bbox={d['bbox']}")
    print(f"  pipe x_norm={dx:.4f}, y_norm={dy:.4f}")
    print(f"  Euclidean dist to gt_norm: {dist:.4f} (Threshold is 0.15: Match = {dist <= 0.15})")
