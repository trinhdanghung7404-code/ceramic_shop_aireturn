import json
from collections import Counter

with open(r'E:\Ceramic_Defect_Benchmark\ground_truth_D1.json', 'r', encoding='utf-8') as f:
    gt_list = json.load(f)

dev_skus = {'B1', 'B5', 'B10', 'B14'}
dev_gts = [g for g in gt_list if g['vase_id'] in dev_skus]
print(f"Total GTs in Benchmark: {len(gt_list)}")
print(f"Total GTs in Dev Set: {len(dev_gts)}")

type_counts = Counter(g['defect_type'] for g in dev_gts)
print("Dev Set GT counts by type:", type_counts)

views = sorted(list(set(f"{g['vase_id']}_{g['view_name']}" for g in dev_gts)))
print(f"Dev Set unique defect views: {len(views)}")
for v in views:
    sub = [g for g in dev_gts if f"{g['vase_id']}_{g['view_name']}" == v]
    print(f"  {v} ({len(sub)} GTs): {[(g['item_id'], g['defect_type']) for g in sub]}")

# Also check normal images
normal_images = [
    "intact_01_B1_front", "intact_02_B1_back", "intact_05_B5_front",
    "intact_09_B14_front", "intact_17_B22_front"
]
print(f"\nNormal benchmark images ({len(normal_images)}):", normal_images)
