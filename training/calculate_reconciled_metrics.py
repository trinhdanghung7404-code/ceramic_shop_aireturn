import os
import sys
import json
import numpy as np

# Load chip audit data
chips_data = json.load(open(r"C:\Users\Admin\Documents\Module4_AIReturn\data\audit_consistency_760_chips.json", encoding="utf-8"))
report_2280 = json.load(open(r"C:\Users\Admin\Documents\Module4_AIReturn\data\final_audit_report_pipeline_2280.json", encoding="utf-8"))

scenarios = ["D1", "D2", "D3", "D4", "D5"]

print("=" * 80)
print("TÍNH TOÁN BẢNG ĐÁNH GIÁ CHIP & ĐỐI SOÁT TOÀN BỘ THEO SPATIAL MATCHING")
print("=" * 80)

# Total chip cases across 5 scenarios = 760
total_chips_all = 760
total_spatial_tp_all = 0
total_misclass_all = 0
total_fn_all = 0
gate_causes_all = {}

spatial_results = {}

for sc in scenarios:
    sc_chips = chips_data[sc]["records"]
    stats = chips_data[sc]["stats"]
    
    tp_chip = stats["tp_chip_spatial"]
    misclass_stain = stats["misclassified_stain_spatial"]
    misclass_thread = stats["misclassified_thread_spatial"]
    misclass_ribbon = stats["misclassified_ribbon_spatial"]
    misclass_crack = stats["misclassified_crack_spatial"]
    total_misclass = misclass_stain + misclass_thread + misclass_ribbon + misclass_crack
    
    missed_loc = stats["fn_total_spatial"]
    
    total_spatial_tp_all += tp_chip
    total_misclass_all += total_misclass
    total_fn_all += missed_loc
    
    # Gate causes for this scenario
    gate_causes = {}
    for r in sc_chips:
        v = r["trace"]["verdict"]
        gate_causes[v] = gate_causes.get(v, 0) + 1
        gate_causes_all[v] = gate_causes_all.get(v, 0) + 1

    # Off-target detections for Chip in this scenario from report_2280
    # In report_2280, fp['chip'] included both off-target chip detections and misclassified
    # Let's see: How many detected boxes were labeled 'chip' that did NOT match any GT?
    # In report_2280, fp['chip'] for D1: 35. For D5: 66.
    fp_chip_off_target = report_2280[sc]["fp"]["chip"]
    
    # Correct localization = tp_chip + total_misclass
    correct_loc = tp_chip + total_misclass
    
    # Unified Precision, Recall, F1 for CHIP:
    # TP = tp_chip (correct loc & correct class)
    # Total FP = fp_chip_off_target + (cases where crack/stain were misclassified as chip)
    # (misclassified as chip: D5 had 1 crack misclassified as chip, D1-D4 had 0)
    # Recall = TP / 152
    prec_chip = tp_chip / max(1, tp_chip + fp_chip_off_target) if (tp_chip + fp_chip_off_target) > 0 else 0.0
    rec_chip = tp_chip / 152.0
    f1_chip = (2 * prec_chip * rec_chip) / (prec_chip + rec_chip) if (prec_chip + rec_chip) > 0 else 0.0
    
    # Recalculate per-class and Macro F1 with spatial matching for Chip
    # Crack and Stain values from report_2280:
    tp_crack = report_2280[sc]["tp"]["crack"]
    fp_crack = report_2280[sc]["fp"]["crack"]
    fn_crack = report_2280[sc]["fn"]["crack"]
    p_crack = tp_crack / max(1, tp_crack + fp_crack)
    r_crack = tp_crack / max(1, tp_crack + fn_crack)
    f1_crack = (2 * p_crack * r_crack) / (p_crack + r_crack) if (p_crack + r_crack) > 0 else 0.0
    
    tp_stain = report_2280[sc]["tp"]["stain"]
    fp_stain = report_2280[sc]["fp"]["stain"]
    fn_stain = report_2280[sc]["fn"]["stain"]
    p_stain = tp_stain / max(1, tp_stain + fp_stain)
    r_stain = tp_stain / max(1, tp_stain + fn_stain)
    f1_stain = (2 * p_stain * r_stain) / (p_stain + r_stain) if (p_stain + r_stain) > 0 else 0.0
    
    macro_f1_new = (f1_crack + f1_chip + f1_stain) / 3.0
    
    spatial_results[sc] = {
        "tp_chip": tp_chip,
        "misclassified": {
            "total": total_misclass,
            "stain": misclass_stain,
            "thread": misclass_thread,
            "ribbon": misclass_ribbon,
            "crack": misclass_crack
        },
        "missed_loc": missed_loc,
        "correct_loc": correct_loc,
        "off_target_fp_chip": fp_chip_off_target,
        "metrics_chip": {
            "precision": round(prec_chip * 100, 2),
            "recall": round(rec_chip * 100, 2),
            "f1": round(f1_chip, 4)
        },
        "macro_f1": {
            "legacy": report_2280[sc]["macro_f1"],
            "spatial": round(macro_f1_new, 4)
        },
        "gate_causes": gate_causes
    }
    
    print(f"\n[{sc}] CHIP Breakdown:")
    print(f"  - Correct Localization, Correct Class (TP): {tp_chip} ({tp_chip/152*100:.2f}%)")
    print(f"  - Correct Localization, Wrong Class (Misclassified): {total_misclass} ({total_misclass/152*100:.2f}%)")
    print(f"    * Misclassified as STAIN: {misclass_stain}")
    print(f"    * Misclassified as THREAD/RIBBON/CRACK: {misclass_thread+misclass_ribbon+misclass_crack}")
    print(f"  - Missed Localization (FN): {missed_loc} ({missed_loc/152*100:.2f}%)")
    print(f"  - Off-target Chip Detections (FP): {fp_chip_off_target}")
    print(f"  - Precision: {prec_chip*100:.2f}% | Recall: {rec_chip*100:.2f}% | F1: {f1_chip:.4f}")
    print(f"  - Macro F1: Legacy = {report_2280[sc]['macro_f1']:.4f} -> Spatial = {macro_f1_new:.4f}")

print("\n" + "=" * 80)
print("TỔNG HỢP 760 CA CHIP TRÊN TOÀN BỘ BENCHMARK (5 KỊCH BẢN):")
print(f"1. Tổng số ca định vị đúng (Correct Localization): {total_spatial_tp_all + total_misclass_all} / {total_chips_all} ({(total_spatial_tp_all + total_misclass_all)/total_chips_all*100:.2f}%)")
print(f"2. Định vị đúng VÀ phân loại đúng (TP Chip): {total_spatial_tp_all} / {total_chips_all} ({total_spatial_tp_all/total_chips_all*100:.2f}%)")
print(f"3. Định vị đúng NHƯNG gán nhãn sai (Misclassified): {total_misclass_all} / {total_chips_all} ({total_misclass_all/total_chips_all*100:.2f}%)")
print(f"4. Bị các Gate loại bỏ hoàn toàn (Missed Localization / FN): {total_fn_all} / {total_chips_all} ({total_fn_all/total_chips_all*100:.2f}%)")
print("\nPhân bổ nguyên nhân Gate loại bỏ trên 760 ca:")
for k, v in sorted(gate_causes_all.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v} ({v/total_chips_all*100:.2f}%)")

with open(r"C:\Users\Admin\Documents\Module4_AIReturn\data\audit_spatial_recalculated.json", "w", encoding="utf-8") as f:
    json.dump(spatial_results, f, ensure_ascii=False, indent=2)
