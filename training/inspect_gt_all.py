import json
import os

root = r"E:\Ceramic_Defect_Benchmark"
for sc in ["D1", "D2", "D3", "D4", "D5"]:
    p = os.path.join(root, f"ground_truth_{sc}.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        types = {}
        vases = set()
        for x in d:
            t = x.get("defect_type", "unknown")
            types[t] = types.get(t, 0) + 1
            vases.add(x.get("vase_id"))
        print(f"[{sc}] Total: {len(d)} | Types: {types} | Unique vases: {len(vases)} ({sorted(list(vases))[:5]}...)")
