import json

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_257_reviews_detailed.json") as f:
    reviews = json.load(f)

opt_images = ["intact_01_B1_front", "intact_02_B1_back", "intact_17_B22_front"]
opt_reviews = [r for r in reviews if r["img"] in opt_images]
print(f"Total reviews in 3 Alignment Optimal images: {len(opt_reviews)}")

for img in opt_images:
    cands = [r for r in opt_reviews if r["img"] == img]
    print(f"\n=== {img} (N={len(cands)}) ===")
    rules = {}
    groups = {}
    for c in cands:
        r = c["rule_c2"]
        g = c["review_group"]
        rules[r] = rules.get(r, 0) + 1
        groups[g] = groups.get(g, 0) + 1
    print("  Rules:", rules)
    print("  Groups:", groups)

# Deep dive into B22: why 28/28 are REVIEW
b22_cands = [r for r in opt_reviews if r["img"] == "intact_17_B22_front"]
print("\n=== B22 28 CANDIDATES DETAIL ===")
for c in b22_cands:
    print(f"  {c['cid']:9s} | A_tot={c['A_total']:4.1f} | Rule={c['rule_c2']:38s} | Group={c['review_group']:35s} | Scores: {c['fused_scores']}")
