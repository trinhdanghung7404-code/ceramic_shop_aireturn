import sys
import json
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline_v2 import ReferencePipelineV2

pipe = ReferencePipelineV2()
res = pipe.inspect_return(r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "B1_01_front")
print("Total defects:", len(res["defects"]))
for d in res["defects"][:10]:
    print(" ", d["category"], d["label"], d["bbox"], "dino:", d["dino_probs"])
