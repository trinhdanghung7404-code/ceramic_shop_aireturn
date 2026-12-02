import json
import numpy as np

# Load trace and 128 normal candidates
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/policy_c_deep_trace_268.json') as f:
    trace = json.load(f)

# Load GT cases
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/v3_b_proposal_recall_summary.json') as f:
    v3b = json.load(f)
gt_cases = v3b['defect_cases']

from scratch_ablation import eval_consensus, platt

normal_cands = []
for c in trace:
    align = 'ALIGNMENT_DEGRADED' if ('B5' in c['img'] or 'B14' in c['img']) else 'ALIGNMENT_OPTIMAL'
    if not c['is_border']:
        chip_raw = min(0.20, 0.20 * c['s_rough'] + 0.20 * c['s_spec'])
        chip_s = platt(chip_raw)
    else:
        chip_s = c['chip_fused_p0']
    scores = {'crack': c['scores_p0']['crack'], 'chip': chip_s, 'stain': c['scores_p0']['stain'], 'other': 0.0526}
    st, cat, rule = eval_consensus(scores, c['A_total'], align, mode='decoupled')
    if st == 'NORMAL':
        normal_cands.append(c)

print(f"Total NORMAL candidates in Config 4: {len(normal_cands)}")
by_img = {}
for c in normal_cands:
    by_img[c['img']] = by_img.get(c['img'], 0) + 1
print("Normal candidates by image:", by_img)

# Function to compute IoU between two bboxes [x, y, w, h]
def bbox_iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa, ya = max(x1, x2), max(y1, y2)
    xb, yb = min(x1+w1, x2+w2), min(y1+h1, y2+h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    u = w1*h1 + w2*h2 - inter
    return inter / u if u > 0 else 0.0

# Check overlap between normal candidates and GT bboxes for corresponding SKU
overlap_found = []
for c in normal_cands:
    sku = c['img'].split('_')[2] # e.g. B1, B22
    for g in gt_cases:
        g_sku = g['id'].split('_')[0]
        if sku == g_sku:
            iou = bbox_iou(c['bbox'], g['gt_bbox'])
            if iou > 0.05:
                overlap_found.append((c['img'], c['cid'], g['id'], iou))

print(f"Overlaps between 128 NORMAL candidates and 14 GT bounding boxes: {len(overlap_found)}")
if overlap_found:
    for o in overlap_found:
        print("  Overlap:", o)
else:
    print("  CONFIRMED: Zero overlap between 128 NORMAL candidates and the 14 defect GT regions!")
