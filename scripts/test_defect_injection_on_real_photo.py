import os, sys
PROJECT_ROOT = "C:/Users/Admin/Documents/Module4_AIReturn"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2, numpy as np, torch
from core.pipeline import ReferencePipeline, resolve_profile_id
from config import PROFILES_DIR
from training.dataset_generator import (
    Vase3DSurfaceModel,
    _inject_macro_rim_crack,
    _inject_tea_coffee_stain
)

# 1. Đường dẫn ảnh thật khách chụp vừa xong
sess_id = "01d95c31"
real_img_path = f"C:/Users/Admin/Documents/Module4_AIReturn/uploads/{sess_id}/customer_front_processed.png"
raw_bgr = cv2.imread(real_img_path)
h, w = raw_bgr.shape[:2]

# Tạo mặt nạ thân bình từ ảnh đã tách nền
mask = (raw_bgr < 250).any(axis=2).astype(np.uint8) * 255
geo = Vase3DSurfaceModel(raw_bgr, mask)

# 2. Sinh 1 vết nứt thật (Rim Crack) trên ảnh thật vừa chụp
cracked_bgr, crack_mask, bbox_crack = _inject_macro_rim_crack(geo, raw_bgr)
out_crack_path = f"C:/Users/Admin/Documents/Module4_AIReturn/uploads/{sess_id}/test_injected_crack.png"
cv2.imwrite(out_crack_path, cracked_bgr)
print(f"[INJECT 1] Injected crack at bbox={bbox_crack}, saved to {out_crack_path}")

# 3. Sinh thêm 1 vết ố trà/cà phê (Tea/Coffee Stain) trên thân bình
stain_bgr, stain_mask, bbox_stain = _inject_tea_coffee_stain(geo, raw_bgr)
out_stain_path = f"C:/Users/Admin/Documents/Module4_AIReturn/uploads/{sess_id}/test_injected_stain.png"
cv2.imwrite(out_stain_path, stain_bgr)
print(f"[INJECT 2] Injected stain at bbox={bbox_stain}, saved to {out_stain_path}")

# 4. Chạy kiểm tra thuật toán trên ảnh nứt
pipe = ReferencePipeline(PROFILES_DIR)
prof_id = "B22_01_front"

res_crack = pipe.inspect_return(out_crack_path, prof_id, output_dir=f"C:/Users/Admin/Documents/Module4_AIReturn/uploads/{sess_id}")
print("\n--- KẾT QUẢ KIỂM TRA ẢNH NỨT (INJECTED CRACK) ---")
print(f"Is damaged: {res_crack.get('is_damaged')}")
print(f"Defect count: {len(res_crack.get('defects', []))}")
print(f"Severity: {res_crack.get('severity')}")
for d in res_crack.get('defects', []):
    print(f" -> {d.get('category')} ({d.get('label')}) tại bbox={d.get('bbox')}, diện tích={d.get('area_pixels')}px")

# 5. Chạy kiểm tra thuật toán trên ảnh ố
res_stain = pipe.inspect_return(out_stain_path, prof_id, output_dir=f"C:/Users/Admin/Documents/Module4_AIReturn/uploads/{sess_id}")
print("\n--- KẾT QUẢ KIỂM TRA ẢNH Ố (INJECTED STAIN) ---")
print(f"Is damaged: {res_stain.get('is_damaged')}")
print(f"Defect count: {len(res_stain.get('defects', []))}")
print(f"Severity: {res_stain.get('severity')}")
for d in res_stain.get('defects', []):
    print(f" -> {d.get('category')} ({d.get('label')}) tại bbox={d.get('bbox')}, diện tích={d.get('area_pixels')}px")
