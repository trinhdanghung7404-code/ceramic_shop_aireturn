import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r"models/kfold_checkpoints/chip_audit_5cases.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for c in data:
    cid = c["id"]
    sku = c["sku"]
    v = c["view"]
    desc = c["desc"]
    gt = c["gt_bbox"]
    area = c["gt_area"]
    print("=" * 70)
    print(f"CASE {cid}: {sku} {v} - GT: {gt} (Area: {area} px) - {desc}")
    print(f"  Stage 2 Mask Cov: {c['stage2_mask_cov']*100:.1f}%")
    print(f"  Stage 4 dE pre-penalty: max={c['stage4_dE_pre_max']}, mean={c['stage4_dE_pre_mean']}, px>=25: {c['stage4_px_ge_25']}")
    print(f"  Stage 5 dE post-penalty: max={c['stage5_dE_post_max']}, mean={c['stage5_dE_post_mean']}, px>=25: {c['stage5_px_ge_25']} (Artwork coverage: {c['art_zone_pct']}%)")
    print(f"  Contours intersecting GT: {len(c['intersecting_contours'])}")
    for i, cnt in enumerate(c['intersecting_contours']):
        print(f"    Contour #{i+1}: bbox={cnt['bbox']}, area={cnt['area']}, cov={cnt['gt_coverage']}, y_norm={cnt['y_norm']}")
        print(f"      min_dL={cnt['min_dL']}, p95_sob={cnt['p95_sob']}, max_sob={cnt['max_sob']}, art_overlap={cnt['art_overlap']}")
        print(f"      is_chip_line703={cnt['is_chip_line703']}, is_ribbon={cnt['is_ribbon']}, killed_by_ribbon={cnt['killed_by_ribbon_line711']}")
        print(f"      is_crack={cnt['is_crack']}, is_stain={cnt['is_stain']}, killed_by_no_cat={cnt['killed_by_no_cat_line738']}")
    print(f"  Final Pipeline Output intersecting GT: {c['final_intersecting_defects']}")
