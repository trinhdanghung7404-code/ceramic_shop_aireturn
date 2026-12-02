import sys
import os
import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline_v2 import ReferencePipelineV2

pipe = ReferencePipelineV2()
# We will temporarily modify inspect_return or test directly to print cand details
prof = pipe._load_profile("B1_01_front")
ref_bgr = prof["reference_bgr"]
ref_fg = prof["fg_mask"]

img_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"
raw_bgr = cv2.imread(img_p)

# Run inspect_return and print what happens inside
res = pipe.inspect_return(img_p, "B1_01_front")
print("Total defects detected:", len(res["defects"]))
for i, d in enumerate(res["defects"]):
    print(f"Defect #{i}: cat={d['category']}, label={d['label']}, bbox={d['bbox']}, dino_probs={d['dino_probs']}")
