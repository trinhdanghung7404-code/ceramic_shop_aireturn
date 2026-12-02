import json

with open('C:/Users/Admin/Documents/Module4_AIReturn/eval_results/blind_test_v3c_final_summary.json') as f:
    data = json.load(f)

with open('C:/Users/Admin/Documents/Module4_AIReturn/eval_results/blind_test_raw_predictions.json') as f:
    raw = json.load(f)

stains = [d for d in data['eval_details'] if d['expected_type'] == 'stain']
print(f"Total Stains: {len(stains)}")

crack_scores = []
stain_scores = []
chip_scores = []

for s in stains:
    nid = s['neutral_id']
    cid = s['matched_cand_id']
    pred = raw[nid]
    cand = next((c for c in pred['decisions'] if c['candidate_id'] == cid), None)
    
    sc = s['scores']
    cr = sc.get('crack', 0.0)
    st = sc.get('stain', 0.0)
    ch = sc.get('chip', 0.0)
    
    crack_scores.append(cr)
    stain_scores.append(st)
    chip_scores.append(ch)
    
    cat = s['assigned_cat']
    rule = s['rule_triggered']
    iou = s['best_iou']
    print(f"{nid:36s} | IoU: {iou:.3f} | Crack: {cr:.4f} | Stain: {st:.4f} | Chip: {ch:.4f} -> {cat:20s} ({rule})")

print("\n--- STAIN SUMMARY STATS ---")
import numpy as np
print(f"Crack Score on Stains: Mean={np.mean(crack_scores):.4f}, Min={np.min(crack_scores):.4f}, Max={np.max(crack_scores):.4f}")
print(f"Stain Score on Stains: Mean={np.mean(stain_scores):.4f}, Min={np.min(stain_scores):.4f}, Max={np.max(stain_scores):.4f}")
print(f"Chip Score on Stains:  Mean={np.mean(chip_scores):.4f}, Min={np.min(chip_scores):.4f}, Max={np.max(chip_scores):.4f}")
