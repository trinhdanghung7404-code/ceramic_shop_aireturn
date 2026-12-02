import os
import cv2
import numpy as np
import torch

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
img_path = os.path.join(BASE_DIR, "uploads", "66379f44", "customer_front_processed.png")
im = cv2.imread(img_path)
h, w = im.shape[:2]

b, g, r = cv2.split(im.astype(np.float32))
redness = r - np.maximum(b, g)
red_mask = (redness > 40) & (r > 80)

ys, xs = np.where(red_mask)
print(f"Red pixels count: {len(xs)}")
print(f"Red bounding box: x=[{xs.min()}, {xs.max()}], y=[{ys.min()}, {ys.max()}]")
print(f"BBox width={xs.max()-xs.min()+1}, height={ys.max()-ys.min()+1}")

prof = torch.load(os.path.join(BASE_DIR, "data", "profiles", "B22_01_front_profile.pt"), weights_only=False)
print("Profile keys:", prof.keys())
