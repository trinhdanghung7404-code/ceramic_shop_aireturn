"""
training/run_defect_level_aggregation.py
========================================
Thực thi Bước 1: Đánh giá ở cấp Khuyết tật Vật lý (Defect-Level Aggregation).
Gom 2.430 dự đoán patch từ 5-fold cross-validation theo 456 defect_id gốc.
Phân loại thành 4 nhóm chuẩn hóa:
  1. Completely Detected: 100% patch được dự đoán đúng lớp.
  2. Partially Correct: Có >= 1 patch đúng lớp, nhưng không phải tất cả.
  3. Misclassified: 0 patch đúng lớp, nhưng có >= 1 patch bị đoán là lớp khuyết tật khác (không phải 100% Normal).
  4. Completely Missed: 100% patch bị dự đoán là Normal (0).

Tính 2 chỉ số độc lập:
  - Defect-level Classification Recall = (Completely Detected + Partially Correct) / Total
  - Defect-level Anomaly Detection Recall = (Completely Detected + Partially Correct + Misclassified) / Total
"""

import os
import sys
import json
import torch
import numpy as np

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
sys.path.insert(0, BASE_DIR)
from training.train_group_kfold import get_group_kfold_splits

# 1. Nạp danh mục 456 bản ghi khuyết tật gốc
with open(os.path.join(BASE_DIR, "training", "ground_truth_defects.json"), "r", encoding="utf-8") as f:
    records = json.load(f)

# 2. Xây dựng metadata mapping 1-1 cho toàn bộ 2.430 patches
patch_metadata = []
for i, r in enumerate(records):
    sku = r["vase_id"]
    cid = r["class_id"]
    did = r["defect_id"]
    iid = r["item_id"]
    dtype = r["defect_type"]

    n_defect = 3 if i in (99, 213) else 4
    for p in range(n_defect):
        patch_metadata.append({
            "patch_type": "defect",
            "defect_id": did,
            "sku_id": sku,
            "item_id": iid,
            "defect_type": dtype,
            "ground_truth_class": cid
        })
    n_norm = 2 if i < 152 else 1
    for p in range(n_norm):
        patch_metadata.append({
            "patch_type": "normal",
            "defect_id": None,
            "sku_id": sku,
            "item_id": iid,
            "defect_type": "normal",
            "ground_truth_class": 0
        })

sku_ids = [m["sku_id"] for m in patch_metadata]
splits = get_group_kfold_splits(sku_ids, n_splits=5, seed=42)

# 3. Nạp dự đoán từ 5 fold
predictions_by_patch_idx = {}
for fold_idx in range(1, 6):
    pred_file = os.path.join(BASE_DIR, "models", "kfold_checkpoints", f"fold_{fold_idx}_predictions.json")
    with open(pred_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    train_idx, val_idx, val_skus = splits[fold_idx - 1]
    y_preds = data["y_pred"]
    for idx_in_val, patch_idx in enumerate(val_idx):
        predictions_by_patch_idx[patch_idx] = y_preds[idx_in_val]

# 4. Gom nhóm theo defect_id (456 defects)
defects_results = {}
for patch_idx, meta in enumerate(patch_metadata):
    if meta["patch_type"] != "defect":
        continue
    did = meta["defect_id"]
    if did not in defects_results:
        defects_results[did] = {
            "defect_id": did,
            "sku_id": meta["sku_id"],
            "item_id": meta["item_id"],
            "defect_type": meta["defect_type"],
            "ground_truth_class": meta["ground_truth_class"],
            "patch_preds": []
        }
    defects_results[did]["patch_preds"].append(predictions_by_patch_idx[patch_idx])

summary_by_class = {
    1: {"name": "Crack", "total": 0, "completely_detected": 0, "partially_correct": 0, "misclassified": 0, "completely_missed": 0, "missed_ids": []},
    2: {"name": "Chip",  "total": 0, "completely_detected": 0, "partially_correct": 0, "misclassified": 0, "completely_missed": 0, "missed_ids": []},
    3: {"name": "Stain", "total": 0, "completely_detected": 0, "partially_correct": 0, "misclassified": 0, "completely_missed": 0, "missed_ids": []}
}

for did, dinfo in sorted(defects_results.items()):
    cid = dinfo["ground_truth_class"]
    preds = dinfo["patch_preds"]
    total_p = len(preds)
    correct_p = preds.count(cid)
    normal_p = preds.count(0)
    other_defect_p = total_p - correct_p - normal_p

    summary_by_class[cid]["total"] += 1

    if correct_p == total_p:
        summary_by_class[cid]["completely_detected"] += 1
        dinfo["status"] = "Completely Detected"
    elif correct_p > 0:
        summary_by_class[cid]["partially_correct"] += 1
        dinfo["status"] = "Partially Correct"
    elif other_defect_p > 0:
        summary_by_class[cid]["misclassified"] += 1
        dinfo["status"] = "Misclassified"
    else:
        summary_by_class[cid]["completely_missed"] += 1
        summary_by_class[cid]["missed_ids"].append(did)
        dinfo["status"] = "Completely Missed"

# In báo cáo
print("="*90)
print("BÁO CÁO ĐÁNH GIÁ CẤP KHUYẾT TẬT VẬT LÝ (DEFECT-LEVEL AGGREGATION)")
print("Gom nhóm 2.430 dự đoán patch từ GroupKFold 5-fold theo 456 defect_id gốc")
print("="*90)
print(f"{'Lớp':<8} | {'Tổng':<6} | {'Completely Det':<16} | {'Partially Corr':<16} | {'Misclassified':<15} | {'Compl Missed':<14} | {'Class Recall':<14} | {'Anomaly Recall':<14}")
print("-"*90)

tot_all = 0
cd_all = 0
pc_all = 0
mc_all = 0
cm_all = 0

for cid in [1, 2, 3]:
    info = summary_by_class[cid]
    tot = info["total"]
    cd = info["completely_detected"]
    pc = info["partially_correct"]
    mc = info["misclassified"]
    cm = info["completely_missed"]

    class_rec = (cd + pc) / float(tot) * 100.0
    anom_rec = (cd + pc + mc) / float(tot) * 100.0

    tot_all += tot
    cd_all += cd
    pc_all += pc
    mc_all += mc
    cm_all += cm

    print(f"{info['name']:<8} | {tot:<6} | {cd:<16} | {pc:<16} | {mc:<15} | {cm:<14} | {class_rec:6.2f}%       | {anom_rec:6.2f}%")

print("-"*90)
total_class_rec = (cd_all + pc_all) / float(tot_all) * 100.0
total_anom_rec = (cd_all + pc_all + mc_all) / float(tot_all) * 100.0
print(f"{'TỔNG CỘNG':<8} | {tot_all:<6} | {cd_all:<16} | {pc_all:<16} | {mc_all:<15} | {cm_all:<14} | {total_class_rec:6.2f}%       | {total_anom_rec:6.2f}%")

print("\n" + "="*90)
print("[DANH SÁCH KHUYẾT TẬT VẬT LÝ BỊ BỎ SÓT HOÀN TOÀN (100% PATCH DỰ ĐOÁN NORMAL)]")
print("="*90)
for cid in [1, 2, 3]:
    info = summary_by_class[cid]
    missed_list = info["missed_ids"]
    print(f"\n* Lớp {info['name']} (Tổng {len(missed_list)}/{info['total']} defects bị bỏ sót hoàn toàn):")
    if missed_list:
        for did in missed_list:
            item = defects_results[did]
            print(f"  - Defect ID {did:3d} | SKU: {item['sku_id']:<4} | Item: {item['item_id']:<25} | Patch preds: {item['patch_preds']}")
    else:
        print("  - Không có defect nào bị bỏ sót hoàn toàn.")

# Lưu toàn bộ báo cáo chi tiết ra JSON
output_report_file = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "defect_level_evaluation_report.json")
with open(output_report_file, "w", encoding="utf-8") as f:
    json.dump({
        "summary": summary_by_class,
        "metrics": {
            "total_defects": tot_all,
            "completely_detected": cd_all,
            "partially_correct": pc_all,
            "misclassified": mc_all,
            "completely_missed": cm_all,
            "defect_level_classification_recall": total_class_rec,
            "defect_level_anomaly_detection_recall": total_anom_rec
        },
        "defects_detail": defects_results
    }, f, indent=2)

print(f"\n[XUẤT BÁO CÁO] Đã lưu báo cáo cấp defect chi tiết tại: {output_report_file}")
