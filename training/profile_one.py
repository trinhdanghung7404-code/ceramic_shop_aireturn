import time
import cv2
import numpy as np
import sys
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline

pipe = ReferencePipeline()

img_p = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png"
prof_id = "B1_01_front"

t0 = time.perf_counter()
pipe.inspect_return(img_p, prof_id, ablation_mode="B")
print(f"Total time: {(time.perf_counter() - t0)*1000:.2f} ms")
