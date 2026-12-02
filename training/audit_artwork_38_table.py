import json

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\crack_median_skeleton_simulation.json") as f:
    crack_sim = json.load(f)

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_257_reviews_detailed.json") as f:
    reviews = json.load(f)

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\audit_109_false_positives_detailed.json") as f:
    fp109 = json.load(f)

art_records = [c for c in fp109["detailed_candidate_records"] if c["cause_group"] == "GROUP_3_PAINTED_ARTWORK_MISALIGNMENT"]
print(f"Total Artwork FP records: {len(art_records)}")

# Map candidate id to review info
rev_map = {r["cid"]: r for r in reviews}
crack_map = {r["cand_id"]: r for r in crack_sim if not r["is_gt"]}

art_audit_table = []
for a in art_records:
    cid = a["candidate_id"]
    img = a["image_id"]
    csim = crack_map.get(cid, {})
    rev = rev_map.get(cid, {})
    
    m25 = csim.get("masks", {}).get("tau_mask_25", {})
    med_skel = m25.get("median_skel", 0.0)
    phi_135 = m25.get("phi_values", {}).get("phi_135", 0.0)
    
    old_crack = a["scores"]["crack"]
    new_crack = rev.get("fused_scores", {}).get("crack", 0.0)
    
    chip_s = rev.get("fused_scores", {}).get("chip", a["scores"]["chip"])
    stain_s = rev.get("fused_scores", {}).get("stain", a["scores"]["stain"])
    other_s = rev.get("fused_scores", {}).get("other", a["scores"]["other"])
    
    st_c0 = rev.get("status_c0", a["post_failsafe_status"])
    st_c1 = rev.get("status_c1", "UNKNOWN")
    st_c2 = rev.get("status_c2", "UNKNOWN")
    cat_c2 = rev.get("cat_c2", "UNKNOWN")
    rule_c2 = rev.get("rule_c2", "UNKNOWN")
    
    art_audit_table.append({
        "img": img, "cid": cid, "med_skel": med_skel, "phi_135": phi_135,
        "old_crack": old_crack, "new_crack": new_crack,
        "chip": chip_s, "stain": stain_s, "other": other_s,
        "st_c0": st_c0, "st_c1": st_c1, "st_c2": st_c2,
        "cat_c2": cat_c2, "rule_c2": rule_c2
    })

print(f"Total entries in table: {len(art_audit_table)}")

# Summary of status in Config 2 for 38 Artwork:
c2_statuses = {}
c2_rules = {}
for r in art_audit_table:
    c2_statuses[r["st_c2"]] = c2_statuses.get(r["st_c2"], 0) + 1
    c2_rules[r["rule_c2"]] = c2_rules.get(r["rule_c2"], 0) + 1

print("\nStatus of 38 Artwork candidates in Config 2:")
print(c2_statuses)
print("\nRules triggered by 38 Artwork candidates in Config 2:")
print(c2_rules)

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\artwork_38_detailed_audit.json", "w") as f:
    json.dump(art_audit_table, f, indent=2)
