import json
import numpy as np

# Load 268 normal trace
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/policy_c_deep_trace_268.json') as f:
    trace_268 = json.load(f)

# Load 14 GTs
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/v3_b_proposal_recall_summary.json') as f:
    v3b = json.load(f)
gt_cases = v3b['defect_cases']

norm_a_total = [c['A_total'] for c in trace_268]
gt_a_total = [c['best_cand_A_total'] for c in gt_cases]

print("=== A_TOTAL ON 268 NORMAL PROPOSALS ===")
print(f"Min: {min(norm_a_total):.3f}, Max: {max(norm_a_total):.3f}, Mean: {np.mean(norm_a_total):.3f}, Median: {np.median(norm_a_total):.3f}")
p90 = np.percentile(norm_a_total, 90)
p95 = np.percentile(norm_a_total, 95)
print(f"P90: {p90:.3f}, P95: {p95:.3f}")
n_ge_5 = sum(1 for a in norm_a_total if a >= 5.0)
print(f"Count >= 5.0 in Normal: {n_ge_5} / {len(norm_a_total)} ({100*n_ge_5/len(norm_a_total):.2f}%)")

top_norm = sorted(trace_268, key=lambda x: x['A_total'], reverse=True)[:6]
print("\nTop Normal candidates by A_total:")
for c in top_norm:
    print(f"  {c['img']:19s} | {c['cid']:9s} | bbox={str(c['bbox']):16s} | A_total={c['A_total']:.3f} | area={c['area_px']}")

print("\n=== A_TOTAL ON 14 DEFECT GTs ===")
print(f"Min: {min(gt_a_total):.3f}, Max: {max(gt_a_total):.3f}, Mean: {np.mean(gt_a_total):.3f}, Median: {np.median(gt_a_total):.3f}")
gt_ge_5 = sum(1 for a in gt_a_total if a >= 5.0)
print(f"Count >= 5.0 in GT: {gt_ge_5} / {len(gt_a_total)} ({100*gt_ge_5/len(gt_a_total):.2f}%)")

print("\n14 GT candidates A_total list:")
for c in sorted(gt_cases, key=lambda x: x['best_cand_A_total'], reverse=True):
    print(f"  {c['id']:22s} ({c['type']:5s}) | Cand={c['best_cand_id']:9s} | A_total={c['best_cand_A_total']:.3f}")
