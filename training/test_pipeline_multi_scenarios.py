import os
import sys
BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()

test_samples = [
    {"sc": "D1", "path": r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png", "prof": "B1_01_front", "exp": "crack"},
    {"sc": "D1", "path": r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png", "prof": "B1_01_front", "exp": "chip"},
    {"sc": "D1", "path": r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png", "prof": "B1_01_front", "exp": "stain"},
    {"sc": "D2", "path": r"E:\Ceramic_Defect_Benchmark\D2_Specular_Glare\B1_01_front_crack_00.png", "prof": "B1_01_front", "exp": "crack"},
    {"sc": "D3", "path": r"E:\Ceramic_Defect_Benchmark\D3_Illumination\B1_01_front_stain_00.png", "prof": "B1_01_front", "exp": "stain"},
    {"sc": "D4", "path": r"E:\Ceramic_Defect_Benchmark\D4_Perspective_Tilt\B1_01_front_crack_00.png", "prof": "B1_01_front", "exp": "crack"},
    {"sc": "D5", "path": r"E:\Ceramic_Defect_Benchmark\D5_Intricate_Artistry\B1_01_front_crack_00.png", "prof": "B1_01_front", "exp": "crack"},
]

print("=== RUNNING ACTUAL PIPELINE ON E: BENCHMARK SAMPLES ===")
for s in test_samples:
    p = s["path"]
    if not os.path.exists(p):
        print(f"[{s['sc']}] File not found: {p}")
        continue
    res = pipe.inspect_return(p, s["prof"], ablation_mode="B")
    defects = res.get("defects", [])
    cats = [d.get("category") for d in defects]
    print(f"[{s['sc']}] {os.path.basename(p)} -> is_damaged: {res.get('is_damaged')} | Defect count: {len(defects)} | Cats: {cats} | Expected: {s['exp']}")
