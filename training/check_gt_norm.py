import json
import cv2
import numpy as np

# Load ground truth item
d = json.load(open("E:/Ceramic_Defect_Benchmark/ground_truth_D1.json"))
item = d[0] # B1_01_front_crack_00
gx, gy, gw, gh = item["bbox_xywh"]

im = cv2.imread(item["image_path"])
h, w = im.shape[:2]
gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
mask = (gray < 250).astype(np.uint8) * 255
ys, xs = np.where(mask > 0)
vx, vy, vw, vh = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1

gt_cx = gx + gw / 2.0
gt_cy = gy + gh / 2.0
gt_x_norm = (gt_cx - vx) / float(vw)
gt_y_norm = (gt_cy - vy) / float(vh)
gt_h_norm = float(gh) / float(vh)

print(f"Original image: w={w}, h={h}, vase bbox: [{vx}, {vy}, {vw}, {vh}]")
print(f"GT bbox: [{gx}, {gy}, {gw}, {gh}]")
print(f"GT norm: x_norm={gt_x_norm:.4f}, y_norm={gt_y_norm:.4f}, h_norm={gt_h_norm:.4f}")
