import os
import sys
import json

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
results_file = os.path.join(BASE_DIR, "data", "final_verification_cycle_results.json")

with open(results_file, "r", encoding="utf-8") as f:
    d = json.load(f)

fp_details = d["task_b_context_expansion"]["fp_details"]
gt_details = d["task_b_context_expansion"]["gt_details"]

print("=" * 80)
print("1. PHÂN TÍCH 59 NORMAL FPS TRONG TASK B (CONTEXT EXPANSION)")
print("=" * 80)
already_normal = []
flipped_to_normal = []
still_defect = []

for fp in fp_details:
    pn = fp["pred_narrow"]
    pe = fp["pred_exp"]
    if pn == "normal" and pe == "normal":
        already_normal.append(fp)
    elif pn != "normal" and pe == "normal":
        flipped_to_normal.append(fp)
    else:
        still_defect.append(fp)

print(f"Tổng số FP: {len(fp_details)}")
print(f"- Nhóm 1 (Đã là Normal từ Narrow, Exp vẫn giữ Normal): {len(already_normal)}")
print(f"- Nhóm 2 (Narrow đoán Defect, Exp mới lật sang Normal): {len(flipped_to_normal)}")
print(f"- Nhóm 3 (Cả Narrow và Exp vẫn là Defect): {len(still_defect)}")

print("\n" + "=" * 80)
print("2. ĐỐI SOÁT 14 GTs TRONG TASK B")
print("=" * 80)
gt_exp_normal = []
gt_exp_defect = []
for gt in gt_details:
    cid = gt["case_id"]
    gtype = gt["gt_type"]
    pn = gt["pred_narrow"]
    pe = gt["pred_exp"]
    p_norm_n = gt["p_narrow"][0]
    p_norm_e = gt["p_exp"][0]
    is_norm = (pe == "normal")
    print(f"{cid:<25} ({gtype:<5}): Narrow={pn:<6} (p_norm={p_norm_n:.4f}) -> Exp={pe:<6} (p_norm={p_norm_e:.4f})")
    if is_norm:
        gt_exp_normal.append(gt)
    else:
        gt_exp_defect.append(gt)

print(f"\nTổng số GT có Exp = Normal: {len(gt_exp_normal)}")
print("Danh sách GT bị Exp đoán là Normal:")
for g in gt_exp_normal:
    print(f"  * {g['case_id']} ({g['gt_type']}): Narrow={g['pred_narrow']} -> Exp={g['pred_exp']}")

print("\n" + "=" * 80)
print("3. PHÂN BIỆT KẾT QUẢ PHÂN LOẠI ROI VS SỐ FP THỰC SỰ ĐƯỢC LOẠI KHỎI PIPELINE CUỐI")
print("=" * 80)
# In config 1 (Baseline V2) vs config 3 (Option E + Context Exp)
cfg1 = d["task_d_controlled_combinations"]["1_baseline_v2"]
cfg3 = d["task_d_controlled_combinations"]["3_option_e_plus_context_exp"]
print(f"Baseline V2 Normal FP boxes: {cfg1['normal_stats']['total_fp_boxes']}")
print(f"Config 3 (Opt E + Ctx Exp) Normal FP boxes: {cfg3['normal_stats']['total_fp_boxes']}")
diff_boxes = cfg1['normal_stats']['total_fp_boxes'] - cfg3['normal_stats']['total_fp_boxes']
print(f"Số FP box thực sự được loại khỏi Pipeline cuối: {diff_boxes} boxes (từ 59 xuống 39)")

print("\n" + "=" * 80)
print("4. KIỂM CHỨNG PHYSICAL CRACK OVERRIDE TRÊN CRACK GTs VÀ NORMAL FPs")
print("=" * 80)
task_c_fps = d["task_c_crack_override"]["fp_analysis"]
task_c_gts = d["task_c_crack_override"]["crack_gt_analysis"]

print(f"Crack GTs ({len(task_c_gts)} cases):")
for cgt in task_c_gts:
    print(f"  {cgt['case_id']}: dSobel={cgt['max_delta_sobel']}, min_dL={cgt['min_dL']}, p05_dL={cgt['p05_dL']}, groove_len={cgt['max_groove_len']}")

# Why does Crack Recall end up 2/4 in pipeline while 4/4 Crack GTs have physical crack groove?
print("\nTrạng thái 4 Crack GTs trong Baseline V2 và Config 4/5:")
for r in cfg1["case_records"]:
    if r["gt_type"] == "crack":
        print(f"  Baseline: {r['id']} -> {r['status']}")

cfg5 = d["task_d_controlled_combinations"]["5_option_e_all_combined"]
for r in cfg5["case_records"]:
    if r["gt_type"] == "crack":
        print(f"  Config 5: {r['id']} -> {r['status']}")

print("\n" + "=" * 80)
print("5. KIỂM TRA B14 STAIN (STRICT VS PROXIMITY-ONLY)")
print("=" * 80)
for r in cfg1["case_records"]:
    if r["id"] == "B14_01_front_stain_00":
        print(f"Baseline B14_01_front_stain_00: {r['status']}")
for r in cfg5["case_records"]:
    if r["id"] == "B14_01_front_stain_00":
        print(f"Config 5 B14_01_front_stain_00: {r['status']}")

print("\n" + "=" * 80)
print("6. SO SÁNH METRIC CONFIG 3 VÀ CONFIG 5")
print("=" * 80)
print(f"Config 3 (Opt E + Ctx Exp):")
print(f"  Macro F1 (Strict): {cfg3['macro_f1_strict']}, With Prox: {cfg3['macro_f1_all_tp']}")
print(f"  Crack F1: {cfg3['metrics']['crack']['strict']['f1']} (Prec={cfg3['metrics']['crack']['strict']['precision']}%, Rec={cfg3['metrics']['crack']['strict']['recall']}%)")
print(f"  Chip  F1: {cfg3['metrics']['chip']['strict']['f1']} (Prec={cfg3['metrics']['chip']['strict']['precision']}%, Rec={cfg3['metrics']['chip']['strict']['recall']}%)")
print(f"  Stain F1: {cfg3['metrics']['stain']['strict']['f1']} (Prec={cfg3['metrics']['stain']['strict']['precision']}%, Rec={cfg3['metrics']['stain']['strict']['recall']}%)")

print(f"\nConfig 5 (Opt E + All Combined):")
print(f"  Macro F1 (Strict): {cfg5['macro_f1_strict']}, With Prox: {cfg5['macro_f1_all_tp']}")
print(f"  Crack F1: {cfg5['metrics']['crack']['strict']['f1']} (Prec={cfg5['metrics']['crack']['strict']['precision']}%, Rec={cfg5['metrics']['crack']['strict']['recall']}%)")
print(f"  Chip  F1: {cfg5['metrics']['chip']['strict']['f1']} (Prec={cfg5['metrics']['chip']['strict']['precision']}%, Rec={cfg5['metrics']['chip']['strict']['recall']}%)")
print(f"  Stain F1: {cfg5['metrics']['stain']['strict']['f1']} (Prec={cfg5['metrics']['stain']['strict']['precision']}%, Rec={cfg5['metrics']['stain']['strict']['recall']}%)")

# Check B14 defects
gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
with open(gt_file, "r", encoding="utf-8") as f:
    gt_list = json.load(f)
gt_map = {item["item_id"]: item for item in gt_list}
gt_box = gt_map["B14_01_front_stain_00"]["bbox_xywh"]
gx, gy, gw, gh = gt_box
gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
print("\n" + "=" * 80)
print(f"GT B14 Stain box: {gt_box}, center: ({gcx:.1f}, {gcy:.1f})")

import sys
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from core.pipeline_v2 import ReferencePipelineV2
pipe = ReferencePipelineV2()
res = pipe.inspect_return(gt_map["B14_01_front_stain_00"]["image_path"], "B14_01_front")
defs = res["defects"]
print(f"Pipeline V2 inspect_return found {len(defs)} defects on B14")
import numpy as np
min_dist = 999.0
best_d_info = None
for i, d in enumerate(defs):
    bx, by, bw, bh = d["bbox_raw"]
    dcx, dcy = bx + bw / 2.0, by + bh / 2.0
    dist = float(np.sqrt((gcx - dcx)**2 + (gcy - dcy)**2))
    ix1, iy1 = max(gx, bx), max(gy, by)
    ix2, iy2 = min(gx+gw, bx+bw), min(gy+gh, by+bh)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    iarea = iw * ih
    uarea = gw*gh + bw*bh - iarea
    iou = float(iarea / float(uarea)) if uarea > 0 else 0.0
    if dist < min_dist:
        min_dist = dist
        best_d_info = (i, d["bbox_raw"], d["category"], dist, iou)
    if dist < 50.0 or iou > 0:
        print(f"Defect {i}: bbox_raw={d['bbox_raw']}, cat={d['category']}, dist={dist:.1f}px, IoU={iou:.4f}")

print(f"Best match for B14: idx={best_d_info[0]}, bbox={best_d_info[1]}, cat={best_d_info[2]}, dist={best_d_info[3]:.1f}px, IoU={best_d_info[4]:.4f}")
