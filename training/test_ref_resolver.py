import os
import sys
import json
import time
import cv2
import torch
import numpy as np

# Protect C drive: cache to E:
BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"
CACHE_DIR = os.path.join(BENCHMARK_ROOT, "cache")
os.environ["TORCH_HOME"] = os.path.join(CACHE_DIR, "torch")
os.environ["HF_HOME"] = os.path.join(CACHE_DIR, "huggingface")

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if os.path.join(BASE_DIR, "benchmarks") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "benchmarks"))

from common_eval import load_scenario_ground_truth, extract_eval_patches_for_item, compute_comprehensive_metrics
from benchmarks.eval_m5_proposed_cdmlp import get_dinov2_backbone, check_photometric_glare
from core.classifier import CeramicDefectHead
from torchvision import transforms

def resolve_ref_path(old_path: str) -> str:
    if os.path.exists(old_path):
        return old_path
    dirname = os.path.dirname(old_path)
    basename = os.path.basename(old_path)
    mapping = {
        "truoc_nb.png": "front.png",
        "sau_nb.png": "back.png",
        "trai_nb.png": "left.png",
        "phai_nb.png": "right.png",
        "truoc.png": "front.png",
        "sau.png": "back.png",
        "trai.png": "left.png",
        "phai.png": "right.png"
    }
    if basename in mapping:
        cand = os.path.join(dirname, mapping[basename])
        if os.path.exists(cand):
            return cand
    return old_path

print("=== CHECK RESOLVE REF PATH ===")
p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B1\truoc_nb.png"
res_p = resolve_ref_path(p)
print(f"Old: {p}")
print(f"Resolved: {res_p} -> Exists: {os.path.exists(res_p)}")
