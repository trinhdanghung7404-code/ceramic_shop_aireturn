import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2, numpy as np, torch
from core.pipeline import ReferencePipeline
from config import PROFILES_DIR

pipe = ReferencePipeline(profiles_dir=PROFILES_DIR)
ret_p = r'C:\Users\Admin\Documents\Module4_AIReturn\uploads\d5fb7b1b\customer_front_processed.png'

res = pipe.inspect_return(ret_p, 'B6_01_front')
print('=== B6 FRONT INSPECTION ===')
print('is_damaged:', res.get('is_damaged'))
print('total defects:', len(res.get('defects', [])))
for idx, d in enumerate(res.get('defects', []), 1):
    print(f"Defect #{idx}: cat={d.get('category')}, label={d.get('label')}, bbox={d.get('bbox')}, area={d.get('area_pixels')}, y_norm={d.get('y_norm')}")
