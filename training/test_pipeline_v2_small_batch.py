import os
import sys
import json
import time
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2

def evaluate_v2_small_batch():
    pipe = ReferencePipelineV2()

    # Load official Ground Truth from ground_truth_D1.json
    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

    # 19 representative cases: 5 Normal, 4 Crack, 6 Chip (Rim/Body/Base), 4 Stain
    test_cases = [
        # Normal (Intact)
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "prof_id": "B1_01_front", "id": "intact_01_B1_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", "prof_id": "B1_02_back", "id": "intact_02_B1_back"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png", "prof_id": "B5_01_front", "id": "intact_05_B5_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png", "prof_id": "B14_01_front", "id": "intact_09_B14_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png", "prof_id": "B22_01_front", "id": "intact_17_B22_front"},
        
        # Crack
        {"type": "crack", "prof_id": "B1_01_front", "id": "B1_01_front_crack_00"},
        {"type": "crack", "prof_id": "B1_02_back", "id": "B1_02_back_crack_00"},
        {"type": "crack", "prof_id": "B5_01_front", "id": "B5_01_front_crack_00"},
        {"type": "crack", "prof_id": "B10_01_front", "id": "B10_01_front_crack_00"},

        # Chip (Rim, Body, Base)
        {"type": "chip", "prof_id": "B1_01_front", "region": "rim", "id": "B1_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_03_left", "region": "rim", "id": "B1_03_left_chip_01"},
        {"type": "chip", "prof_id": "B1_01_front", "region": "body", "id": "B1_01_front_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "body", "id": "B10_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_02_back", "region": "base", "id": "B1_02_back_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "base", "id": "B10_01_front_chip_01"},

        # Stain
        {"type": "stain", "prof_id": "B1_01_front", "id": "B1_01_front_stain_00"},
        {"type": "stain", "prof_id": "B5_01_front", "id": "B5_01_front_stain_00"},
        {"type": "stain", "prof_id": "B14_01_front", "id": "B14_01_front_stain_00"},
        {"type": "stain", "prof_id": "B10_01_front", "id": "B10_01_front_stain_00"},
    ]

    print("=" * 80)
    print(f"BẮT ĐẦU CHẠY THỰC NGHIỆM PIPELINE V2 TRÊN BỘ MINI-BENCHMARK ({len(test_cases)} ẢNH)")
    print("=" * 80)

    stats = {
        "normal": {"total": 5, "tn": 0, "fp": 0},
        "crack": {"total": 4, "tp": 0, "fn": 0, "fp": 0, "misclassified": 0},
        "chip": {"total": 6, "tp": 0, "fn": 0, "fp": 0, "misclassified": 0},
        "stain": {"total": 4, "tp": 0, "fn": 0, "fp": 0, "misclassified": 0}
    }

    per_image_results = []

    for item in test_cases:
        gt_type = item["type"]
        prof_id = item["prof_id"]
        cid = item["id"]

        if gt_type == "normal":
            img_p = item["path"]
            gt_box = None
        else:
            gt_info = gt_map.get(cid)
            img_p = gt_info["image_path"]
            gt_box = gt_info["bbox_xywh"]

        res = pipe.inspect_return(img_p, prof_id)
        is_dam = res.get("is_damaged", False)
        defects = res.get("defects", [])
        cands_gen = res.get("raw_candidates_generated", 0)

        img_log = {
            "id": cid,
            "type": gt_type,
            "region": item.get("region", "n/a"),
            "gt_box": gt_box,
            "is_damaged": is_dam,
            "defect_count": len(defects),
            "candidates_generated": cands_gen,
            "latency_ms": res.get("latency_ms", 0),
            "defects_detected": []
        }

        # Case 1: Normal image
        if gt_type == "normal":
            if not is_dam:
                stats["normal"]["tn"] += 1
                img_log["outcome"] = "TN (True Negative - Correctly Intact)"
            else:
                stats["normal"]["fp"] += 1
                img_log["outcome"] = f"FP (False Alarm on Intact: {len(defects)} defects)"
                for d in defects:
                    c = d.get("category", "stain")
                    if c in stats:
                        stats[c]["fp"] += 1
                    img_log["defects_detected"].append({
                        "category": c,
                        "label": d.get("label"),
                        "bbox_raw": d.get("bbox_raw"),
                        "role": "NORMAL_FP"
                    })
        else:
            # Case 2: Defective image (1-to-1 matching)
            gx, gy, gw, gh = gt_box
            gcx = gx + gw / 2.0
            gcy = gy + gh / 2.0
            g_diag = np.sqrt(gw**2 + gh**2)

            best_match = None
            min_dist = 9999.0
            best_iou = 0.0

            for d in defects:
                bx, by, bw, bh = d["bbox_raw"]
                dcx = bx + bw / 2.0
                dcy = by + bh / 2.0
                p_dist = np.sqrt((dcx - gcx)**2 + (dcy - gcy)**2)
                
                # IoU
                ix1, iy1 = max(gx, bx), max(gy, by)
                ix2, iy2 = min(gx + gw, bx + bw), min(gy + gh, by + bh)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = gw * gh + bw * bh - inter
                iou = inter / float(max(1, union))

                # Tight 1-to-1 matching: IoU >= 0.10 or center distance within box diagonal + 25px
                if (iou >= 0.10 or p_dist <= g_diag + 25.0) and p_dist < min_dist:
                    min_dist = p_dist
                    best_iou = iou
                    best_match = d

            if best_match is not None:
                det_cat = best_match.get("category")
                img_log["matched_defect"] = {
                    "category": det_cat,
                    "label": best_match.get("label"),
                    "bbox_raw": best_match.get("bbox_raw"),
                    "dist_px": round(min_dist, 1),
                    "iou": round(best_iou, 4)
                }
                if det_cat == gt_type:
                    stats[gt_type]["tp"] += 1
                    img_log["outcome"] = f"TP ({gt_type.upper()} correctly localized & classified, IoU={best_iou:.3f}, dist={min_dist:.1f}px)"
                else:
                    stats[gt_type]["misclassified"] += 1
                    stats[gt_type]["fn"] += 1
                    if det_cat in stats:
                        stats[det_cat]["fp"] += 1
                    img_log["outcome"] = f"MISCLASSIFIED (GT {gt_type.upper()} localized but classified as {det_cat.upper()}, IoU={best_iou:.3f})"
            else:
                stats[gt_type]["fn"] += 1
                img_log["outcome"] = f"FN (GT {gt_type.upper()} missed, {cands_gen} candidates generated)"

            # Extra detections are off-target FPs
            for d in defects:
                if d is not best_match:
                    cat = d.get("category")
                    if cat in stats:
                        stats[cat]["fp"] += 1
                    img_log["defects_detected"].append({
                        "category": cat,
                        "label": d.get("label"),
                        "bbox_raw": d.get("bbox_raw"),
                        "role": "OFF_TARGET_FP"
                    })

        per_image_results.append(img_log)
        print(f"[{cid}] GT={gt_type:6s} -> {img_log['outcome']} | Detections: {len(defects)} | Cands: {cands_gen} | {res.get('latency_ms', 0):.1f}ms")

    # Metrics computation
    print("\n" + "=" * 80)
    print("KẾT QUẢ ĐÁNH GIÁ THỰC NGHIỆM V2 (MINI-BENCHMARK 19 ẢNH):")
    print("=" * 80)

    print(f"1. NORMAL (INTACT): TN = {stats['normal']['tn']}/5, FP = {stats['normal']['fp']}/5 (FPR = {stats['normal']['fp']/5.0*100:.1f}%)")

    f1_list = []
    summary_table = {}

    for c in ["crack", "chip", "stain"]:
        tp = stats[c]["tp"]
        fp = stats[c]["fp"]
        fn = stats[c]["fn"]
        misc = stats[c]["misclassified"]
        tot = stats[c]["total"]

        prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tot)
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)

        summary_table[c] = {
            "total_gt": tot,
            "tp": tp, "fp": fp, "fn": fn,
            "misclassified": misc,
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1, 4)
        }
        print(f"\n{c.upper()} ({tot} ca GT):")
        print(f"  - TP: {tp} | FP: {fp} | FN: {fn} (Misclassified: {misc})")
        print(f"  - Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1:.4f}")

    macro_f1 = float(np.mean(f1_list))
    print(f"\n---> MACRO F1 (Crack, Chip, Stain): {macro_f1:.4f}")

    out_file = os.path.join(BASE_DIR, "data", "pipeline_v2_small_batch_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary_table,
            "normal_stats": stats["normal"],
            "macro_f1": round(macro_f1, 4),
            "per_image": per_image_results
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Đã lưu kết quả chi tiết: {out_file}")

if __name__ == "__main__":
    evaluate_v2_small_batch()
