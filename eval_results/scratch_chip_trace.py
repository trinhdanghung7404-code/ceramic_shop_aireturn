import json
from collections import Counter

with open('C:/Users/Admin/Documents/Module4_AIReturn/eval_results/blind_test_v3c_final_summary.json') as f:
    data = json.load(f)

chips = [d for d in data['eval_details'] if d['expected_type'] == 'chip']
print(f"Total Chips: {len(chips)}")

cats = Counter()
reasons = Counter()

for c in chips:
    nid = c['neutral_id']
    is_p = c['is_preserved']
    cat = c['assigned_cat']
    rule = c['rule_triggered']
    iou = c['best_iou']
    sc = c['scores']
    ch = sc.get('chip', 0.0)
    cr = sc.get('crack', 0.0)
    st = sc.get('stain', 0.0)

    # Determine failure reason
    if not is_p:
        reason = "NO_CANDIDATE_FOUND"
    elif 'CHIP' in cat:
        reason = "CORRECT_CHIP_CLASSIFIED"
    elif ch < 0.35 and max(cr, st) < 0.35:
        reason = "SURFACE_CHIP_CAPPED_LOW_SCORE"
    elif cr >= 0.50 and cr > ch:
        reason = "CRACK_OVERRODE_CHIP"
    elif st >= 0.50 and st > ch:
        reason = "STAIN_OVERRODE_CHIP"
    else:
        reason = "AMBIGUOUS_OR_MULTI_DEFECT"

    reasons[reason] += 1
    cats[cat] += 1
    print(f"{nid:36s} | IoU: {iou:.3f} | Chip: {ch:.4f} | Crack: {cr:.4f} | Stain: {st:.4f} -> {cat:22s} [{reason}]")

print("\n--- CHIP SUMMARY BREAKDOWN (32 GTs) ---")
for r, cnt in reasons.items():
    print(f"  {r:30s}: {cnt:2d} ({cnt/32*100:.1f}%)")
