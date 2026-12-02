import os
import sys
import cv2
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline
from core.preprocessor import clean_rembg_image

pipe = ReferencePipeline()

def analyze_scenario(sc_name, img_p):
    prof_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
    prof = torch.load(prof_p, map_location="cpu", weights_only=False)

    ref_bgr = prof["reference_bgr"]
    ref_fg = prof["fg_mask"]
    h_r, w_r = 1024, 1024

    ret_bgr_clean, ret_fg = clean_rembg_image(img_p, target_size=1024, return_mask=True)

    ret_pts = np.argwhere(ret_fg > 0)
    ref_pts = np.argwhere(ref_fg > 0)

    y1_r, x1_r = ret_pts.min(axis=0)
    y2_r, x2_r = ret_pts.max(axis=0)
    h_ret, w_ret = y2_r - y1_r, x2_r - x1_r

    y1_ref, x1_ref = ref_pts.min(axis=0)
    y2_ref, x2_ref = ref_pts.max(axis=0)
    h_ref, w_ref = y2_ref - y1_ref, x2_ref - x1_ref

    scale = min(h_ret / float(h_ref), w_ret / float(w_ref))
    tx = (x1_r + w_ret / 2.0) - (x1_ref + w_ref / 2.0) * scale
    ty = (y1_r + h_ret / 2.0) - (y1_ref + h_ref / 2.0) * scale
    M_sil = np.array([[scale, 0, tx], [0, scale, ty]], dtype=np.float32)

    ref_warped = cv2.warpAffine(ref_bgr, M_sil, (w_r, h_r), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    ref_fg_warped = cv2.warpAffine(ref_fg, M_sil, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)

    common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
    valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0

    # Ret bgr lab diff
    diff_L = np.abs(cv2.cvtColor(ret_bgr_clean, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) - cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32))
    confirmed_score = diff_L / 100.0
    confirmed_score[~valid_inspect_mask] = 0.0

    binary_defects = (confirmed_score > 0.15).astype(np.uint8) * 255
    binary_defects = cv2.morphologyEx(binary_defects, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    cnts, _ = cv2.findContours(binary_defects, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"\n[{sc_name}] Image: {img_p}")
    print(f"[{sc_name}] Total raw contours in binary_defects: {len(cnts)}")
    
    # Check around rim region: y <= 150
    rim_cnts = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if y <= 120 and (x >= 450 and x <= 650):
            a = cv2.contourArea(c)
            arc = cv2.arcLength(c, False)
            gate1 = (a >= 35 or (arc >= 35 and max(w, h) >= 20)) and min(w, h) >= 4 and max(w, h) >= 10
            rim_cnts.append({
                "bbox": [x, y, w, h], "area": a, "arc_len": arc,
                "passed_gate1": gate1
            })
    print(f"[{sc_name}] Rim region contours near GT:")
    for rc in rim_cnts:
        print(" ", rc)

analyze_scenario("D1", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png")
analyze_scenario("D5", r"E:\Ceramic_Defect_Benchmark\D5_Intricate_Artistry\B1_01_front_chip_00.png")
