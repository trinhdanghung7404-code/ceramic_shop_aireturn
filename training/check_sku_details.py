import os, json, glob, re
from collections import defaultdict

skus = [f"B{i}" for i in range(1, 23) if i not in [16, 18]]

# Detailed analysis per SKU
sku_analysis = {}

# 1. Check training of CD-MLP
mlp_train_script = r"C:\Users\Admin\Documents\Module4_AIReturn\training\train_cd_mlp.py"
mlp_content = ""
if os.path.exists(mlp_train_script):
    with open(mlp_train_script, encoding="utf-8", errors="ignore") as f:
        mlp_content = f.read()

# 2. Check dataset_generator.py (what SKUs were used to generate synthetic training data?)
gen_script = r"C:\Users\Admin\Documents\Module4_AIReturn\training\dataset_generator.py"
gen_content = ""
if os.path.exists(gen_script):
    with open(gen_script, encoding="utf-8", errors="ignore") as f:
        gen_content = f.read()

# 3. Check focal cases and test cases
focal_file = r"C:\Users\Admin\Documents\Module4_AIReturn\data\focal_cases\focal_cases_metadata.json"
focal_skus = set()
if os.path.exists(focal_file):
    with open(focal_file) as f:
        fc = json.load(f)
    for item in fc:
        s = item.get("sku") or item.get("vase_id")
        if s: focal_skus.add(s)

print("Focal cases SKUs:", focal_skus)

# 4. Check test_cases directory
tc_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\test_cases"
tc_skus = set(os.listdir(tc_dir)) if os.path.exists(tc_dir) else set()
print("Test cases SKUs:", tc_skus)

# 5. Check 14 GT development set SKUs
dev_14_skus = {"B1", "B5", "B10", "B14"}
normal_5_skus = {"B1", "B5", "B14", "B22"}

# 6. Check all 2280 images evaluation in V1 (audit_run_pipeline_all_2280.py)
# Did audit_run_pipeline_all_2280.py evaluate D1-D5 on all SKUs?
# Yes, we saw D1-D5 includes all 19 SKUs B1-B21 (except B16, B18, B22).

# 7. Check if any script in training/ examined or audited specific SKUs
training_scripts = glob.glob(r"C:\Users\Admin\Documents\Module4_AIReturn\training\*.py")

script_mentions = defaultdict(lambda: defaultdict(list))
for s_path in training_scripts:
    fn = os.path.basename(s_path)
    with open(s_path, encoding="utf-8", errors="ignore") as f:
        c = f.read()
    for s in skus:
        # Check specific mentions
        if re.search(rf"\b{s}\b", c) or f"'{s}_" in c or f'"{s}_' in c:
            # Classify type of script
            if any(k in fn for k in ["tune", "optimize", "train", "design", "formula", "fix"]):
                stype = "algorithm_tuning"
            elif any(k in fn for k in ["ablation", "simulate", "matrix", "test"]):
                stype = "simulation_evaluation"
            elif any(k in fn for k in ["audit", "inspect", "check", "deep_trace", "debug"]):
                stype = "error_audit"
            else:
                stype = "general"
            script_mentions[s][stype].append(fn)

for s in skus:
    print(f"\nSKU {s}:")
    for stype, files in script_mentions[s].items():
        print(f"  {stype} ({len(files)}): {files[:5]}")
