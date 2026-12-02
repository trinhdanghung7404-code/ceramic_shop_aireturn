import json, numpy as np

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_257_reviews_detailed.json") as f:
    reviews = json.load(f)

# 1. 58 Level 6 candidates
lvl6 = [r for r in reviews if r["rule_c2"] == "LEVEL_6_ISOLATED_HIGH_OTHER"]
print(f"Total Level 6 (Isolated High Other) candidates: {len(lvl6)}")

# Distribution of images for Level 6
img_dist = {}
for r in lvl6:
    img_dist[r["img"]] = img_dist.get(r["img"], 0) + 1
print("Level 6 by image:", img_dist)

# Scores of Level 6
other_scores = [r["fused_scores"]["other"] for r in lvl6]
a_totals = [r["A_total"] for r in lvl6]
areas = [r["area_px"] for r in lvl6]
print(f"Level 6 Other Fused Score: Min={min(other_scores):.4f}, Mean={np.mean(other_scores):.4f}, Max={max(other_scores):.4f}")
print(f"Level 6 A_total: Min={min(a_totals):.2f}, Mean={np.mean(a_totals):.2f}, Max={max(a_totals):.2f}")
print(f"Level 6 Area Px: Min={min(areas)}, Median={np.median(areas)}, Max={max(areas)}")

# 2. 24 B22 candidates in Level 6
b22_lvl6 = [r for r in lvl6 if r["img"] == "intact_17_B22_front"]
print(f"\nB22 in Level 6: {len(b22_lvl6)} candidates")
print("B22 sample 5 candidates:")
for r in b22_lvl6[:5]:
    print(f"  {r['cid']}: A_tot={r['A_total']}, Area={r['area_px']}, RawScores={r['raw_scores']}, FusedScores={r['fused_scores']}")

# 3. 42 candidates where all 4 experts report clean (Group 4)
clean42 = [r for r in reviews if r["review_group"] == "GROUP_4_CONSENSUS_DEFAULT_RULE_7A"]
print(f"\nGroup 4 (All 4 experts clean S < 0.35, but A_total >= 0.35): {len(clean42)} candidates")
clean_img_dist = {}
for r in clean42:
    clean_img_dist[r["img"]] = clean_img_dist.get(r["img"], 0) + 1
print("Group 4 by image:", clean_img_dist)
print("Group 4 sample 5 candidates:")
for r in clean42[:5]:
    max_s = max(r["fused_scores"].values())
    print(f"  {r['img']} {r['cid']}: A_tot={r['A_total']}, Area={r['area_px']}, MaxScore={max_s:.4f}, Rule={r['rule_c2']}")
