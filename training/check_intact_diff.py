import cv2
import numpy as np
import torch
import sys

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.preprocessor import clean_rembg_image

intact_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"
prof_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
prof = torch.load(prof_p, map_location="cpu", weights_only=False)

ret_bgr, ret_fg = clean_rembg_image(intact_p, target_size=1024, return_mask=True)
ref_bgr = prof["reference_bgr"]
ref_fg = prof["fg_mask"]

# Align
ret_pts = np.argwhere(ret_fg > 0)
ref_pts = np.argwhere(ref_fg > 0)
y1_r, x1_r = ret_pts.min(axis=0); y2_r, x2_r = ret_pts.max(axis=0)
h_ret, w_ret = y2_r - y1_r, x2_r - x1_r
y1_ref, x1_ref = ref_pts.min(axis=0); y2_ref, x2_ref = ref_pts.max(axis=0)
h_ref, w_ref = y2_ref - y1_ref, x2_ref - x1_ref
scale = min(h_ret / float(h_ref), w_ret / float(w_ref))
tx = (x1_r + w_ret / 2.0) - (x1_ref + w_ref / 2.0) * scale
ty = (y1_r + h_ret / 2.0) - (y1_ref + h_ref / 2.0) * scale
M_sil = np.array([[scale, 0, tx], [0, scale, ty]], dtype=np.float32)

ref_warped = cv2.warpAffine(ref_bgr, M_sil, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)

dL = np.abs(ret_lab[..., 0] - ref_lab[..., 0])
da = ret_lab[..., 1] - ref_lab[..., 1]
db = ret_lab[..., 2] - ref_lab[..., 2]
dC = np.sqrt(da**2 + db**2)

print("Inside vase mask:")
mask = (ret_fg > 0)
print(f"dL mean={dL[mask].mean():.2f}, p95={np.percentile(dL[mask], 95):.2f}")
print(f"dC mean={dC[mask].mean():.2f}, p95={np.percentile(dC[mask], 95):.2f}")
