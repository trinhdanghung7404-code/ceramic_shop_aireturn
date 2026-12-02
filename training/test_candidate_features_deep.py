import os
import sys
import cv2
import numpy as np
import torch

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2

pipe = ReferencePipelineV2()

cases = [
    ("Intact B1", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "B1_01_front"),
    ("Rim Chip B1", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png", "B1_01_front"),
    ("Base Chip B10", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_01.png", "B10_01_front"),
    ("Crack B1", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png", "B1_01_front"),
    ("Stain B1", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png", "B1_01_front"),
]

for label, p, prof_id in cases:
    res = pipe.inspect_return(p, prof_id)
    print(f"\n==================== {label} ====================")
    print(f"Damaged: {res.get('is_damaged')}, Defects: {len(res.get('defects', []))}, Candidates: {res.get('raw_candidates_generated')}")
    for d in res.get("defects", []):
        print(f"  -> Cat: {d['category']}, Conf: {d['confidence']}, BBoxRaw: {d['bbox_raw']}, DINO: {d['dino_probs']}")
