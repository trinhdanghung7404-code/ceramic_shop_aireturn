import json
import numpy as np

with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/audit_38_surface_features.json') as f:
    records = json.load(f)

gt_records = [r for r in records if r['is_gt']]
norm_records = [r for r in records if not r['is_gt']]

p2531 = [r for r in gt_records if r['cid'] == 'PROP_2531'][0]
p0624 = [r for r in gt_records if r['cid'] == 'PROP_0624'][0]

print("=========================================================================================")
print(f"Total records: {len(records)} (GT: {len(gt_records)}, Normal: {len(norm_records)})")
print("=========================================================================================")

features = [
    "max_dL_dep", "mean_dL_dep", "p95_dL_dep", "max_dE", "mean_dE",
    "std_ret_L", "area_bbox", "area_mask", "aspect_ratio", "circularity", "A_total"
]

print(f"{'Feature':15s} | {'PROP_2531 (GT)':15s} | {'PROP_0624 (GT)':15s} | {'Normal Min':10s} | {'Normal Median':13s} | {'Normal Max':10s} | {'Norm Overlap with 2531'}")
print("-" * 110)

for feat in features:
    v2531 = p2531[feat]
    v0624 = p0624[feat]
    norm_vals = [r[feat] for r in norm_records]
    n_min = min(norm_vals)
    n_med = np.median(norm_vals)
    n_max = max(norm_vals)
    
    # Check how many normal candidates have value >= v2531 (if v2531 > n_med) or <= v2531 (if v2531 < n_med)
    if v2531 >= n_med:
        n_overlap = sum(1 for v in norm_vals if v >= v2531)
        dir_str = f">= {v2531}: {n_overlap}/{len(norm_vals)} ({100*n_overlap/len(norm_vals):.1f}%)"
    else:
        n_overlap = sum(1 for v in norm_vals if v <= v2531)
        dir_str = f"<= {v2531}: {n_overlap}/{len(norm_vals)} ({100*n_overlap/len(norm_vals):.1f}%)"

    print(f"{feat:15s} | {v2531:15.3f} | {v0624:15.3f} | {n_min:10.3f} | {n_med:13.3f} | {n_max:10.3f} | {dir_str}")

print("\n--- DETAILED INSPECTION OF NORMAL CANDIDATES EXCEEDING PROP_2531 ---")
for feat in ["max_dL_dep", "mean_dL_dep", "max_dE", "A_total"]:
    v2531 = p2531[feat]
    exceeding = [r for r in norm_records if r[feat] >= v2531]
    print(f"\nFeature {feat} >= {v2531} (PROP_2531): {len(exceeding)} normal candidates exceed!")
    for r in exceeding[:5]:
        print(f"  {r['image']:20s} | {r['cid']:9s} | {feat}={r[feat]} | bbox={r['bbox']} | area={r['area_bbox']}")

# Now let's test if there is any simple threshold or combination on the 268 normal proposals!
# Load all 268 proposals
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/policy_c_deep_trace_268.json') as f:
    trace_268 = json.load(f)

print("\n=========================================================================================")
print("EVALUATION ON FULL 268 NORMAL PROPOSALS:")
print("=========================================================================================")
# Check area >= 500 on 268 normal proposals
n_area_500 = sum(1 for c in trace_268 if c['area_px'] >= 500)
print(f"Number of candidates in 268 Normal Proposals with area >= 500 px: {n_area_500} / 268 ({100*n_area_500/268:.1f}%)")
# What images do they belong to?
from collections import Counter
c_area_500 = Counter(c['img'] for c in trace_268 if c['area_px'] >= 500)
print("Distribution of area >= 500 across 5 normal images:", c_area_500)
