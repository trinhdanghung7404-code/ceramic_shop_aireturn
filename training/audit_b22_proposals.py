import json
import os

with open('C:/Users/Admin/Documents/Module4_AIReturn/eval_results/v3_c_end_to_end_summary.json') as f:
    d = json.load(f)

print("=== NORMAL RESULTS IN V3-C END-TO-END SUMMARY ===")
norm = d.get('normal_results', [])
total_norm_proposals = 0
for res in norm:
    img = res.get('image', 'unknown')
    primary = len(res.get('proposals', []))
    confirmed = len(res.get('confirmed_defects', []))
    review = len(res.get('needs_human_review_items', []))
    normal = len(res.get('normal_items', []))
    total_p = res.get('total_proposals', 0)
    total_c = res.get('total_candidates', 0)
    total_norm_proposals += total_p
    print(f"{img}: total_cand={total_c}, total_prop={total_p}, primary={primary}, confirmed={confirmed}, review={review}, normal={normal}")
    p_ids = [p['id'] for p in res.get('proposals', [])]
    print(f"  Count IDs: {len(p_ids)}, Min ID: {min(p_ids) if p_ids else None}, Max ID: {max(p_ids) if p_ids else None}")


print(f"Total normal proposals across 5 images: {total_norm_proposals}")

print("\n=== V3-B PROPOSAL RECALL SUMMARY ===")
if os.path.exists('C:/Users/Admin/Documents/Module4_AIReturn/eval_results/v3_b_proposal_recall_summary.json'):
    with open('C:/Users/Admin/Documents/Module4_AIReturn/eval_results/v3_b_proposal_recall_summary.json') as f:
        v3b = json.load(f)
    print(list(v3b.keys()))
    if 'normal_results' in v3b:
        for img, res in v3b['normal_results'].items():
            print(f"V3-B {img}: {res}")
    elif 'results' in v3b:
        for item in v3b['results']:
            print(f"V3-B item: {item.get('image', item.get('id'))}")
    else:
        print("V3-B dump:")
        for k, v in list(v3b.items())[:5]:
            print(f"  {k}: {type(v)}")

