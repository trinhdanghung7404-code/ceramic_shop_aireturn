import json
import numpy as np

with open('C:/Users/Admin/Documents/Module4_AIReturn/eval_results/blind_test_v3c_final_summary.json') as f:
    data = json.load(f)

b17_cases = [d for d in data['eval_details'] if d['sku'] == 'B17']
print(f"Total B17 cases: {len(b17_cases)}")

for b in b17_cases:
    nid = b['neutral_id']
    view = b['view']
    exp = b['expected_type']
    gt = b['gt_bbox']
    iou = b['best_iou']
    iog = b['best_iog']
    dist = b['best_dist_px']
    is_p = b['is_preserved']
    cand = b['matched_cand_id']
    cat = b['assigned_cat']
    print(f"{nid:34s} | {view:8s} | {exp:5s} | Preserved: {str(is_p):5s} | IoU: {iou:.3f} | IoG: {iog:.3f} | Dist: {dist:6.2f} px | Cand: {str(cand):9s} | {cat}")

print("\n--- B17 MISSED CANDIDATES (is_preserved == False) ---")
for b in b17_cases:
    if not b['is_preserved']:
        print(f"  {b['neutral_id']}: GT={b['gt_bbox']}, best_iou={b['best_iou']}, best_iog={b['best_iog']}, dist={b['best_dist_px']}")
