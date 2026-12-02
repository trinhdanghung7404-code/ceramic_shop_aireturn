import sys
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline_v2 import ReferencePipelineV2

pipe = ReferencePipelineV2()
res = pipe.inspect_return(r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "B1_01_front")

# Filter defects where p_norm >= 0.55
filtered = []
for d in res["defects"]:
    p_norm = d["dino_probs"][0]
    if p_norm < 0.55:
        filtered.append(d)

print("Original defects on Intact B1:", len(res["defects"]))
print("Defects after respecting DINOv2 Normal (p_norm < 0.55):", len(filtered))
for f in filtered:
    print(" ", f["category"], f["label"], f["bbox"], "dino:", f["dino_probs"])
