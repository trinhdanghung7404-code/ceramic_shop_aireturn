import sys, os, json
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\system_matrix_v4_simulation.json") as f:
    d = json.load(f)

cfg0 = d["Config 0: Baseline (Current V3-C)"]
cfg1 = d["Config 1: Chip V4 Only"]
cfg2 = d["Config 2: Chip V4 + Median Crack (tau=135)"]

print("=== CONFIG 0 (BASELINE) NORMAL SUMMARY ===")
print(cfg0["normal_summary"])
print("=== CONFIG 1 (CHIP V4) NORMAL SUMMARY ===")
print(cfg1["normal_summary"])
print("=== CONFIG 2 (CHIP V4 + MEDIAN CRACK) NORMAL SUMMARY ===")
print(cfg2["normal_summary"])

# Check all 15 Confirmed FPs in Config 1
print("\n=== 15 CONFIRMED FPs IN CONFIG 1 ===")
for x in cfg1["confirmed_fps"]:
    print(f"  {x['img']:20s} {x['cid']:10s} {x['cat']:22s} {x['rule']:35s} {x['scores']}")

# Count per image in Config 1
c1_img_counts = {}
for x in cfg1["confirmed_fps"]:
    c1_img_counts[x["img"]] = c1_img_counts.get(x["img"], 0) + 1
print("Config 1 Confirmed FP per image:", c1_img_counts)
