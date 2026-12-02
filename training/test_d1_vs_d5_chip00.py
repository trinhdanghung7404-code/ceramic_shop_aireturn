import os
import sys
import json

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()

p1 = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png"
p5 = r"E:\Ceramic_Defect_Benchmark\D5_Intricate_Artistry\B1_01_front_chip_00.png"
prof_id = "B1_01_front"

print("=" * 60)
print("TESTING D1: B1_01_front_chip_00.png")
r1 = pipe.inspect_return(p1, prof_id, output_dir="training/tmp_d1", ablation_mode="B")
print("D1 is_damaged:", r1.get("is_damaged"))
print("D1 defects:", r1.get("defects"))
print("D1 candidate_audit:", len(r1.get("candidate_audit", [])))

print("=" * 60)
print("TESTING D5: B1_01_front_chip_00.png")
r5 = pipe.inspect_return(p5, prof_id, output_dir="training/tmp_d5", ablation_mode="B")
print("D5 is_damaged:", r5.get("is_damaged"))
print("D5 defects:", r5.get("defects"))
print("D5 candidate_audit:", len(r5.get("candidate_audit", [])))
