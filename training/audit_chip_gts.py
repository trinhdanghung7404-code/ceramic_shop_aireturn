import sys, os, json
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3_b_proposal_recall_summary.json") as f:
    v3b = json.load(f)

chips = [c for c in v3b["defect_cases"] if c["type"] == "chip"]
print(f"Total Chip GTs in defect_cases: {len(chips)}")
for c in chips:
    print(f"  {c['id']:25s} bbox={c['gt_bbox']} desc={c.get('description', '')}")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\system_matrix_v4_simulation.json") as f:
    sys_mat = json.load(f)

cfg2_gts = sys_mat["Config 2: Chip V4 + Median Crack (tau=135)"]["gt_details"]
chip_sim = [g for g in cfg2_gts if g["type"] == "chip"]

print("\n=== 6 CHIP GTs IN SYSTEM SIMULATION ===")
for g in chip_sim:
    print(f"  {g['id']:25s} matched={g['cand_id']:10s} IoU={g['iou']:.3f} Status={g['status']:19s} Cat={g['cat']:22s} Rule={g['rule']:35s}")
    print(f"     RawChip={g['raw_chip']:.4f} RawCrack={g['raw_crack']:.4f} Scores={g['scores']}")
