import os
import sys
BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()
img_path = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png"
prof_id = "B1_01_front"

res = pipe.inspect_return(img_path, prof_id, ablation_mode="B")
print(f"Result: is_damaged = {res.get('is_damaged')}")
print(f"Defect count = {len(res.get('defects', []))}")
for d in res.get('defects', []):
    print("  -", d)
