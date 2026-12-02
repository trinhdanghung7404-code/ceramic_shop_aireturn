import os
import sys
import json
import time
import numpy as np

# Protect C drive: cache to E:
BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"
CACHE_DIR = os.path.join(BENCHMARK_ROOT, "cache")
os.environ["TORCH_HOME"] = os.path.join(CACHE_DIR, "torch")
os.environ["HF_HOME"] = os.path.join(CACHE_DIR, "huggingface")

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline, resolve_profile_id

def run_full_audit():
    print("=" * 80)
    print(" BẮT ĐẦU KIỂM ĐỊNH TOÀN BỘ 2.280 ẢNH QUA ReferencePipeline (HƯỚNG 2 - READ ONLY)")
    print("=" * 80)

    pipe = ReferencePipeline()

    scenarios = ["D1", "D2", "D3", "D4", "D5"]
    sc_names = {
        "D1": "D1 (Standard Benchmark - Chuẩn)",
        "D2": "D2 (Specular Glare - Lóa sáng)",
        "D3": "D3 (Illumination - Ánh sáng)",
        "D4": "D4 (Perspective Tilt - Rung/Lệch)",
        "D5": "D5 (Intricate Artistry - Hoa văn)"
    }

    overall_results = {}
    progress_file = os.path.join(BASE_DIR, "data", "audit_pipeline_2280_progress.json")
    
    # Load existing progress if any
    if os.path.exists(progress_file):
        try:
            overall_results = json.load(open(progress_file, "r", encoding="utf-8"))
            print(f"[RESUME] Đã tìm thấy tiến trình trước đó với các kịch bản: {list(overall_results.keys())}")
        except Exception:
            overall_results = {}

    for sc in scenarios:
        if sc in overall_results and overall_results[sc].get("completed", False):
            print(f"[SKIP] Kịch bản {sc} đã hoàn thành, bỏ qua.")
            continue

        gt_file = os.path.join(BENCHMARK_ROOT, f"ground_truth_{sc}.json")
        if not os.path.exists(gt_file):
            print(f"[ERROR] Không tìm thấy ground truth: {gt_file}")
            continue

        records = json.load(open(gt_file, "r", encoding="utf-8"))
        print(f"\n" + "=" * 80)
        print(f" KIỂM ĐỊNH KỊCH BẢN: {sc_names[sc]} (Tổng số ảnh: {len(records)})")
        print("=" * 80)

        # Metrics trackers for this scenario
        classes = ["crack", "chip", "stain"]
        counts = {
            "total_images": len(records),
            "processed": 0,
            "failed_execution": 0,
            "is_damaged_true": 0,
            "is_damaged_false": 0,
            "tp": {"crack": 0, "chip": 0, "stain": 0},
            "fp": {"crack": 0, "chip": 0, "stain": 0},
            "fn": {"crack": 0, "chip": 0, "stain": 0},
            "misclassified": 0,
            "off_target_fp": 0,
            "gt_counts": {"crack": 0, "chip": 0, "stain": 0},
            "latencies": []
        }

        t_start_sc = time.time()

        for idx, item in enumerate(records, 1):
            img_p = item["image_path"]
            vase_id = item["vase_id"]
            view_name = item["view_name"]
            prof_id = f"{vase_id}_{view_name}"
            gt_type = item["defect_type"]
            counts["gt_counts"][gt_type] = counts["gt_counts"].get(gt_type, 0) + 1

            gx, gy, gw, gh = item["bbox_xywh"]
            img_w, img_h = item["image_size"]
            gt_x_norm = (gx + gw / 2.0) / float(img_w)
            gt_y_norm = (gy + gh / 2.0) / float(img_h)

            t0 = time.perf_counter()
            try:
                res = pipe.inspect_return(img_p, prof_id, ablation_mode="B")
                lat_ms = (time.perf_counter() - t0) * 1000.0
                counts["latencies"].append(lat_ms)
                counts["processed"] += 1
            except Exception as e:
                counts["failed_execution"] += 1
                counts["fn"][gt_type] += 1
                continue

            is_dam = res.get("is_damaged", False)
            defects = res.get("defects", [])

            if is_dam:
                counts["is_damaged_true"] += 1
            else:
                counts["is_damaged_false"] += 1

            # Match detected defects with GT
            matched = False
            gt_matched_defect = None
            min_dist = 999.0

            for d in defects:
                dx_norm = d.get("x_norm", 0)
                dy_norm = d.get("y_norm", 0)
                dist = np.sqrt((dx_norm - gt_x_norm)**2 + (dy_norm - gt_y_norm)**2)
                if dist <= 0.15 and dist < min_dist:
                    min_dist = dist
                    gt_matched_defect = d

            if gt_matched_defect is not None:
                det_cat = gt_matched_defect.get("category")
                if det_cat == gt_type:
                    counts["tp"][gt_type] += 1
                    matched = True
                else:
                    # Detected as damage, but wrong category
                    counts["misclassified"] += 1
                    counts["fn"][gt_type] += 1
                    counts["fp"][det_cat] = counts["fp"].get(det_cat, 0) + 1
                    matched = True
            else:
                # No defect matched GT location
                counts["fn"][gt_type] += 1

            # Any other defects that were not matched to GT are off-target false positives
            for d in defects:
                if d is not gt_matched_defect:
                    cat = d.get("category", "stain")
                    counts["fp"][cat] = counts["fp"].get(cat, 0) + 1
                    counts["off_target_fp"] += 1

            if idx % 50 == 0 or idx == len(records):
                elapsed = time.time() - t_start_sc
                print(f"  [{sc}] {idx}/{len(records)} ({elapsed:.1f}s) | is_damaged: {counts['is_damaged_true']}/{idx} | TP: Crack={counts['tp']['crack']}, Chip={counts['tp']['chip']}, Stain={counts['tp']['stain']}", flush=True)

        # Calculate metrics for scenario
        sc_summary = {
            "completed": True,
            "scenario": sc,
            "name": sc_names[sc],
            "total_images": counts["total_images"],
            "processed": counts["processed"],
            "failed_execution": counts["failed_execution"],
            "damage_detection_rate": (counts["is_damaged_true"] / max(1, counts["processed"])) * 100.0,
            "tp": counts["tp"],
            "fp": counts["fp"],
            "fn": counts["fn"],
            "gt_counts": counts["gt_counts"],
            "misclassified": counts["misclassified"],
            "off_target_fp": counts["off_target_fp"],
            "mean_latency_ms": float(np.mean(counts["latencies"])) if counts["latencies"] else 0.0,
            "p95_latency_ms": float(np.percentile(counts["latencies"], 95)) if counts["latencies"] else 0.0,
            "per_class": {}
        }

        # Compute Precision, Recall, F1 per class
        f1_list = []
        for c in classes:
            tp = counts["tp"][c]
            fp = counts["fp"][c]
            fn = counts["fn"][c]
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec) / max(1e-6, prec + rec) if (prec + rec) > 0 else 0.0
            sc_summary["per_class"][c] = {
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1": round(f1, 4),
                "tp": tp, "fp": fp, "fn": fn
            }
            f1_list.append(f1)

        sc_summary["macro_f1"] = round(float(np.mean(f1_list)), 4)
        overall_results[sc] = sc_summary

        # Save progress
        with open(progress_file, "w", encoding="utf-8") as f:
            json.dump(overall_results, f, ensure_ascii=False, indent=2)

    # Save final report
    final_report_file = os.path.join(BASE_DIR, "data", "final_audit_report_pipeline_2280.json")
    with open(final_report_file, "w", encoding="utf-8") as f:
        json.dump(overall_results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("HOÀN TẤT KIỂM ĐỊNH TOÀN BỘ 2.280 ẢNH QUA ReferencePipeline!")
    print("=" * 80)

if __name__ == "__main__":
    run_full_audit()
