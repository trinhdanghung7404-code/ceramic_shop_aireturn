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

img_p = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective", f"{v}.png")
prof_id = resolve_profile_id(sku, v, pipe.profiles_dir)
res = pipe.inspect_return(img_p, prof_id, ablation_mode="B", local_search_k=7, artwork_penalty=40.0)

dE_post = pipe.last_debug_maps["min_dE_post"]
valid_m = pipe.last_debug_maps["valid_inspect_mask"]
confirmed_score = np.clip((dE_post - 25.0) / 25.0, 0.0, 1.0)
confirmed_score[~valid_m] = 0.0
binary_raw = (confirmed_score > 0.15).astype(np.uint8) * 255
kernel_7x7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
binary_closed = cv2.morphologyEx(binary_raw, cv2.MORPH_CLOSE, kernel_7x7)

# Print all pixels in binary_closed between y=100 and y=160
ys, xs = np.where(binary_closed[100:160, 510:560] > 0)
ys = ys + 100
xs = xs + 510

print("Exact pixels in binary_closed between Y=100 and Y=160:")
grid = {}
for y, x in zip(ys, xs):
    grid.setdefault(y, []).append(x)

for y in sorted(grid.keys()):
    print(f"Y={y}: X={grid[y]}")
