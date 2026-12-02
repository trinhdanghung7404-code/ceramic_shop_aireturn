import json

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\policy_c_deep_trace_268.json") as f:
    eval_records = json.load(f)

# Shifted candidates
shifted = [r for r in eval_records if r["status_p0"] == "NEEDS_HUMAN_REVIEW" and r["status_pC"] == "CONFIRMED_DEFECT"]
print(f"Total shifted from Review to Confirmed: {len(shifted)}")

# Group by image and zone
zone_dist = {}
border_dist = {}
rule_p0_dist = {}
for r in shifted:
    z = r["zone"]
    b = r["is_border"]
    r0 = r["rule_p0"]
    zone_dist[z] = zone_dist.get(z, 0) + 1
    border_dist[b] = border_dist.get(b, 0) + 1
    rule_p0_dist[r0] = rule_p0_dist.get(r0, 0) + 1

print("Zone distribution of shifted candidates:", zone_dist)
print("Is Border distribution of shifted candidates:", border_dist)
print("Previous Rule in Policy 0 (Config 2):", rule_p0_dist)

print("\n--- DETAILED DECONSTRUCTION OF SHIFTED CANDIDATES ---")
# Print 10 representative candidates
for r in shifted[:15]:
    print(f"{r['img']:20s} {r['cid']:10s} Zone={r['zone']:6s} is_b={str(r['is_border']):5s} | inw={r['inward_deficit']:4.1f} d_area={r['deficit_area']:4.1f} s_tan={r['s_tan']:.2f} s_rough={r['s_rough']:.2f} s_spec={r['s_spec']:.2f}")
    print(f"   -> ChipRaw={r['chip_v4_raw']:.4f} ChipFused={r['chip_fused_pC']:.4f} | OldRule={r['rule_p0']} (Other={r['other_fused_p0']:.3f}) -> NewRule={r['rule_pC']} (Other={r['other_fused_pC']:.3f})")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\shifted_candidates_analysis.json", "w") as f:
    json.dump(shifted, f, indent=2)
