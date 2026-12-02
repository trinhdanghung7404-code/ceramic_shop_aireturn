import os
import sys
import json
import cv2
import numpy as np
import torch

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id

pipe = ReferencePipeline()
img_path = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png"
prof_id = "B1_01_front"

print("=" * 80)
print("AUDIT YÊU CẦU 5: TRACE CHI TIẾT CA CHIP CỰC BIÊN B1_01_front_chip_00")
print("=" * 80)

# 1. Inspect return with full candidate audit
res = pipe.inspect_return(img_path, prof_id, ablation_mode="B")
print(f"Inspection Result: is_damaged = {res.get('is_damaged')}")
print(f"Defects detected: {len(res.get('defects', []))}")

cand_audit = res.get("candidate_audit", [])
print(f"Total candidates reaching CD-MLP: {len(cand_audit)}")
for c in cand_audit:
    print(f"  - BBox: {c['bbox']}, area: {c['area']}, pred_class: {c['pred_class']}, probs: {c['probs']}, veto_triggered: {c['veto_triggered']}, veto_rejected: {c['veto_rejected']}")

# 2. Let's trace why the chip was not detected or where it failed before CD-MLP
profile_path = os.path.join(pipe.profiles_dir, f"{prof_id}_profile.pt")
profile = torch.load(profile_path, map_location="cpu", weights_only=False)
ref_bgr = profile["reference_bgr"]
ref_fg = profile["fg_mask"]

from core.preprocessor import clean_rembg_image
standardized = clean_rembg_image(img_path, target_size=1024)
ret_bgr = standardized
h_r, w_r = ret_bgr.shape[:2]

ret_fg = pipe.extract_vase_mask(ret_bgr)
ref_warped, ref_fg_warped, transform_type, M_rigid = pipe.align_rigid_partial(ret_bgr, ret_fg, ref_bgr, ref_fg) if hasattr(pipe, 'align_rigid_partial') else (None, None, None, None)

# Align fallback or SIFT
if M_rigid is None:
    rx, ry, rw, rh = cv2.boundingRect(ref_fg)
    cx, cy, cw, ch = cv2.boundingRect(ret_fg)
    s_scale = max(0.80, min(1.20, (float(cw)/rw + float(ch)/rh)/2.0))
    dx = float((cx + cw/2.0) - (rx + rw/2.0)*s_scale)
    dy = float((cy + ch/2.0) - (ry + rh/2.0)*s_scale)
    M_sil = np.float32([[s_scale, 0.0, dx], [0.0, s_scale, dy]])
    ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), borderValue=(255, 255, 255))
    ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)

min_dE_full, dL_map, da_map, db_map = pipe.compute_local_search_delta_e(ret_bgr, ref_warped, k=7) if hasattr(pipe, 'compute_local_search_delta_e') else (None, None, None, None)
common_vase = (ret_fg > 0) & (ref_fg_warped > 0)

# Check the rim area where the chip was injected
# In original image, GT was [358, 5, 44, 34]
print("\n--- PHÂN TÍCH VÙNG VÀNH MIỆNG CHỨA VẾT MẺ ---")
ys_vase, xs_vase = np.where(ret_fg > 0)
print(f"Ret vase top_y = {ys_vase.min()}, bottom_y = {ys_vase.max()}, height = {ys_vase.max() - ys_vase.min() + 1}")
print(f"Top 5% of vase is y from {ys_vase.min()} to {ys_vase.min() + int(0.05 * (ys_vase.max() - ys_vase.min()))}")
