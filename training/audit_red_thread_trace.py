import os
import sys
import cv2
import numpy as np
import torch

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()

# Target session 66379f44 - view: front
img_path = os.path.join(BASE_DIR, "uploads", "66379f44", "customer_front_processed.png")
if not os.path.exists(img_path):
    img_path = os.path.join(BASE_DIR, "uploads", "66379f44", "front.jpg")

prof_id = "B22_01_front"

print(f"[AUDIT] Tracing image: {img_path} against profile: {prof_id}")

# Run inspection with full trace
res = pipe.inspect_return(img_path, prof_id, ablation_mode="B")
print(f"[RESULT] is_damaged: {res.get('is_damaged')}")
print(f"[RESULT] defect count: {len(res.get('defects', []))}")
for d in res.get('defects', []):
    print(f"  - {d}")

# Let's inspect the candidate audit log if available
cand_audit = res.get('candidate_audit', [])
print(f"\n[AUDIT] Total candidates reaching CD-MLP: {len(cand_audit)}")
for c in cand_audit:
    print(f"  - BBox: {c['bbox']}, area: {c['area']}, probs: {c['probs']}, veto_triggered: {c['veto_triggered']}, veto_rejected: {c['veto_rejected']}")
