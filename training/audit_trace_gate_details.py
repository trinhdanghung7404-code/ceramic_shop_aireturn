import json

data = json.load(open(r"C:\Users\Admin\Documents\Module4_AIReturn\data\audit_consistency_760_chips.json", encoding="utf-8"))

print("=== CHI TIẾT CÁC CA ĐƯỢC PHÁT HIỆN Ở D3 & D5 ===")
for sc in ["D3", "D5"]:
    print(f"\n--- Scenario {sc} ---")
    sc_recs = data[sc]["records"]
    for r in sc_recs:
        t = r["trace"]
        if t["legacy_matched"] or t["spatial_matched"]:
            if t["legacy_category"] == "chip" or t["spatial_category"] == "chip":
                print(f"[{sc}] CHIP TP: {r['item_id']} | Region: {t['region']} | Legacy: {t['legacy_category']} (dist={t['legacy_dist']}) | Spatial: {t['spatial_category']} (dist_px={t['spatial_dist_px']}) | Label: {t['spatial_label']} | Box: {t['spatial_bbox']}")

print("\n=== PHÂN BỔ NGUYÊN NHÂN BỊ LOẠI BỎ (GATE TERMINATION) THEO KỊCH BẢN ===")
for sc in ["D1", "D2", "D3", "D4", "D5"]:
    sc_recs = data[sc]["records"]
    gate_counts = {}
    for r in sc_recs:
        verdict = r["trace"]["verdict"]
        gate_counts[verdict] = gate_counts.get(verdict, 0) + 1
    print(f"\nScenario {sc} (152 ca):")
    for k, v in sorted(gate_counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v} ({v/152*100:.1f}%)")
