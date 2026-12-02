import os
import sys
import cv2
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id
pipe = ReferencePipeline()

sku = "B14"
v = "front"
gx, gy, gw, gh = [514, 60, 67, 166]
gt_area = gw * gh

img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)

dE_pre = pipe.last_debug_maps["min_dE_pre"]
valid_m = pipe.last_debug_maps["valid_inspect_mask"]

# What if P=0 on B14 front?
score_pre = np.clip((dE_pre - 25.0) / 25.0, 0.0, 1.0)
score_pre[~valid_m] = 0.0
bin_pre_raw = (score_pre > 0.15).astype(np.uint8) * 255
kernel_7x7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
bin_pre_closed = cv2.morphologyEx(bin_pre_raw, cv2.MORPH_CLOSE, kernel_7x7)

cnts, _ = cv2.findContours(bin_pre_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Number of contours before penalty (P=0): {len(cnts)}")
for c in cnts:
    bx, by, bw, bh = cv2.boundingRect(c)
    xi1, yi1 = max(gx, bx), max(gy, by)
    xi2, yi2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
    if xi2 > xi1 and yi2 > yi1:
        cov = ((xi2 - xi1) * (yi2 - yi1)) / float(gt_area)
        print(f"  Contour BBox: [{bx}, {by}, {bw}, {bh}], Area: {cv2.contourArea(c)}, Cov: {cov:.4f}")
