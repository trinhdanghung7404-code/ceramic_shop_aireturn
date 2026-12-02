import os, glob, re, json
from collections import defaultdict

all_skus = [f"B{i}" for i in range(1, 23) if i not in [16, 18]]

# 1. Check Profiles: Which SKUs have profiles generated?
prof_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles"
prof_files = os.listdir(prof_dir)
sku_profiles = defaultdict(list)
for pf in prof_files:
    m = re.match(r"^(B\d+)_", pf)
    if m:
        sku_profiles[m.group(1)].append(pf)

# 2. Check intact_30_benchmark
intact_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark"
intact_files = os.listdir(intact_dir)
sku_intact = defaultdict(list)
for inf in intact_files:
    m = re.search(r"_(B\d+)_", inf)
    if m:
        sku_intact[m.group(1)].append(inf)

# 3. Check test_cases directory
tc_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\test_cases"
tc_skus = os.listdir(tc_dir) if os.path.exists(tc_dir) else []

# 4. Check E:\Ceramic_Defect_Benchmark\D1_Standard
d1_dir = r"E:\Ceramic_Defect_Benchmark\D1_Standard"
d1_files = os.listdir(d1_dir) if os.path.exists(d1_dir) else []
sku_d1 = defaultdict(list)
for df in d1_files:
    m = re.match(r"^(B\d+)_", df)
    if m:
        sku_d1[m.group(1)].append(df)

# 5. Check CD-MLP training data (did it train on all SKUs?)
# Let's inspect prompt_cd_mlp.txt, train_cd_mlp.py, dataset_generator.py
mlp_files = glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*mlp*.py") + \
            glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*train*.py") + \
            glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*dataset*.py")

sku_mlp_training = defaultdict(list)
for mf in mlp_files:
    with open(mf, encoding="utf-8", errors="ignore") as fp:
        c = fp.read()
    for s in all_skus:
        if re.search(rf"\b{s}\b", c):
            sku_mlp_training[s].append(os.path.basename(mf))

# 6. Check V2 / small batch / focal cases
v2_files = glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\data\*v2*.json") + \
           glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\data\*focal*.json") + \
           glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\data\*extra*.json") + \
           glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*v2*.py")

sku_v2 = defaultdict(list)
for vf in v2_files:
    try:
        with open(vf, encoding="utf-8", errors="ignore") as fp:
            c = fp.read()
        for s in all_skus:
            if re.search(rf"\b{s}\b", c):
                sku_v2[s].append(os.path.basename(vf))
    except Exception:
        pass

# 7. Check V3 (V3-A, V3-B, V3-C)
v3_files = glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\*.json") + \
           glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*v3*.py") + \
           glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*system_matrix*.py") + \
           glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*audit*.py")

sku_v3 = defaultdict(list)
for vf in v3_files:
    try:
        with open(vf, encoding="utf-8", errors="ignore") as fp:
            c = fp.read()
        for s in all_skus:
            if re.search(rf"\b{s}\b", c):
                sku_v3[s].append(os.path.basename(vf))
    except Exception:
        pass

# 8. Check ground_truth_D1.json defect breakdown per SKU
gt_d1_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
sku_defects_d1 = defaultdict(lambda: defaultdict(int))
if os.path.exists(gt_d1_file):
    with open(gt_d1_file) as fp:
        gt_d1 = json.load(fp)
    for item in gt_d1:
        fn = item.get("filename", "")
        m = re.match(r"^(B\d+)_", fn)
        if m:
            s = m.group(1)
            # check defects
            defs = item.get("defects", [])
            for d in defs:
                t = d.get("type", "unknown")
                sku_defects_d1[s][t] += 1
            if not defs:
                sku_defects_d1[s]["normal"] += 1

print("=========================================================================================")
print(f"{'SKU':4s} | {'D1 Images':9s} | {'D1 Defect Counts':35s} | {'In test_cases?':14s} | {'In intact_30?':13s} | {'V3 Exposure':12s}")
print("=========================================================================================")

for s in all_skus:
    d1_cnt = len(sku_d1[s])
    def_dict = dict(sku_defects_d1[s])
    def_str = ", ".join([f"{k}:{v}" for k, v in def_dict.items()]) if def_dict else "None (Not in D1)"
    in_tc = "YES" if s in tc_skus else "NO"
    in_intact = f"YES ({len(sku_intact[s])} imgs)" if s in sku_intact else "NO"
    v3_cnt = len(sku_v3[s])
    v3_str = f"YES ({v3_cnt} files)" if v3_cnt > 0 else "NO"
    print(f"{s:4s} | {d1_cnt:9d} | {def_str:35s} | {in_tc:14s} | {in_intact:13s} | {v3_str:12s}")

# Save full audit dictionary
full_audit = {
    s: {
        "d1_image_count": len(sku_d1[s]),
        "d1_defects": dict(sku_defects_d1[s]),
        "in_test_cases": s in tc_skus,
        "intact_30_images": sku_intact[s],
        "profile_count": len(sku_profiles[s]),
        "mlp_scripts": list(set(sku_mlp_training[s])),
        "v2_files": list(set(sku_v2[s])),
        "v3_files": list(set(sku_v3[s]))
    }
    for s in all_skus
}

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\full_sku_history_audit.json", "w") as fp:
    json.dump(full_audit, fp, indent=2)

print("\nSaved full_sku_history_audit.json successfully!")
