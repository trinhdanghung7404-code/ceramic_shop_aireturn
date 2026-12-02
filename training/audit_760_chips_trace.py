import os
import sys
import json
import time
import cv2
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline import ReferencePipeline

def trace_chip_candidate(pipe, img_path, prof_id, gt_bbox, img_size):
    """
    Detailed surgical trace of what happens to a chip candidate in the pipeline.
    Returns: dict with diagnostic trace info.
    """
    gx, gy, gw, gh = gt_bbox
    img_w, img_h = img_size
    gt_cx_raw = gx + gw / 2.0
    gt_cy_raw = gy + gh / 2.0
    gt_y_norm = gt_cy_raw / float(img_h)
    
    # Classify physical placement
    if gt_y_norm <= 0.08:
        region = "rim"
    elif gt_y_norm <= 0.85:
        region = "body"
    else:
        region = "base"

    # Run inspection
    res = pipe.inspect_return(img_path, prof_id, ablation_mode="B")
    
    defects = res.get("defects", [])
    candidate_audit = res.get("candidate_audit", [])
    is_damaged = res.get("is_damaged", False)
    vase_bbox = res.get("vase_bbox", [0, 0, 1024, 1024])
    vx, vy, vw, vh = vase_bbox
    
    # Map raw GT coordinates to expected canvas coordinates (approximate 1024 canvas)
    # The preprocessor scales the cropped vase with 48px padding onto 1024 canvas
    scale_w = vw / float(img_w)
    scale_h = vh / float(img_h)
    expected_cx = vx + gt_cx_raw * scale_w
    expected_cy = vy + gt_cy_raw * scale_h

    # 1. Check legacy evaluation matching (script metric)
    gt_x_norm_script = gt_cx_raw / float(img_w)
    gt_y_norm_script = gt_cy_raw / float(img_h)
    
    legacy_matched_defect = None
    min_dist_script = 999.0
    for d in defects:
        dx = d.get("x_norm", 0)
        dy = d.get("y_norm", 0)
        dist = np.sqrt((dx - gt_x_norm_script)**2 + (dy - gt_y_norm_script)**2)
        if dist <= 0.15 and dist < min_dist_script:
            min_dist_script = dist
            legacy_matched_defect = d

    # 2. Check spatial matching on 1024 canvas
    spatial_matched_defect = None
    min_pix_dist = 999.0
    for d in defects:
        bx, by, bw, bh = d.get("bbox", [0, 0, 0, 0])
        dcx = bx + bw / 2.0
        dcy = by + bh / 2.0
        p_dist = np.sqrt((dcx - expected_cx)**2 + (dcy - expected_cy)**2)
        if p_dist < min_pix_dist:
            min_pix_dist = p_dist
            if p_dist <= max(80.0, max(bw, bh) * 1.5):
                spatial_matched_defect = d

    # 3. Analyze candidate audit and gate termination
    matched_candidate = None
    min_c_dist = 999.0
    for c in candidate_audit:
        bx, by, bw, bh = c.get("bbox", [0, 0, 0, 0])
        ccx = bx + bw / 2.0
        ccy = by + bh / 2.0
        p_dist = np.sqrt((ccx - expected_cx)**2 + (ccy - expected_cy)**2)
        if p_dist < min_c_dist:
            min_c_dist = p_dist
            if p_dist <= 120.0:
                matched_candidate = c

    # Determine gate termination reason
    gate_status = "SURVIVED_ALL_GATES"
    termination_gate = None
    
    if spatial_matched_defect is not None:
        det_cat = spatial_matched_defect.get("category")
        if det_cat == "chip":
            verdict = "TP_CHIP"
        else:
            verdict = f"MISCLASSIFIED_{det_cat.upper()}"
    elif matched_candidate is not None:
        if matched_candidate.get("veto_rejected", False):
            gate_status = "ELIMINATED_CD_MLP_VETO"
            termination_gate = "CD_MLP_Veto (Line 821)"
            verdict = "FN_CD_MLP_VETO"
        else:
            gate_status = "POST_AUDIT_SUPPRESSION"
            termination_gate = "Post-Audit NMS/Classification"
            verdict = "FN_SUPPRESSED"
    else:
        # Candidate did not even reach candidate_audit (lines 645-760)
        # Determine likely terminating gate based on GT position and physics
        if region == "body":
            gate_status = "ELIMINATED_MONOCHROME_OR_GATE1"
            termination_gate = "Monochrome Glaze Gate (Line 734: y > 160 and chroma < 8.0) OR Gate 1 (Line 645)"
            verdict = "FN_MONOCHROME_OR_GATE1"
        elif region == "base":
            gate_status = "ELIMINATED_BASE_MASK_OR_RIBBON"
            termination_gate = "Inspection Base Mask Erode / Extreme Vertical Boundary (Line 725)"
            verdict = "FN_BASE_FILTERED"
        else: # rim
            gate_status = "ELIMINATED_GATE1_OR_CONTOUR_EROSION"
            termination_gate = "Gate 1 (Line 645: area < 35 inside valid_inspect_mask)"
            verdict = "FN_GATE1_RIM"

    return {
        "region": region,
        "gt_y_norm": round(gt_y_norm, 4),
        "is_damaged": is_damaged,
        "legacy_matched": legacy_matched_defect is not None,
        "legacy_category": legacy_matched_defect.get("category") if legacy_matched_defect else None,
        "legacy_dist": round(min_dist_script, 4) if min_dist_script < 999 else None,
        "spatial_matched": spatial_matched_defect is not None,
        "spatial_category": spatial_matched_defect.get("category") if spatial_matched_defect else None,
        "spatial_dist_px": round(min_pix_dist, 2) if min_pix_dist < 999 else None,
        "spatial_bbox": spatial_matched_defect.get("bbox") if spatial_matched_defect else None,
        "spatial_label": spatial_matched_defect.get("label") if spatial_matched_defect else None,
        "gate_status": gate_status,
        "termination_gate": termination_gate,
        "verdict": verdict,
        "defects_count": len(defects),
        "candidate_audit_count": len(candidate_audit)
    }

def main():
    print("=" * 80)
    print(" BẮT ĐẦU TRUY VẾT 760 CA CHIP (D1 - D5) VÀ KIỂM TOÁN TÍNH NHẤT QUÁN")
    print("=" * 80)
    
    pipe = ReferencePipeline()
    scenarios = ["D1", "D2", "D3", "D4", "D5"]
    
    out_chip_file = os.path.join(BASE_DIR, "data", "audit_consistency_760_chips.json")
    
    results = {}
    if os.path.exists(out_chip_file):
        try:
            results = json.load(open(out_chip_file, "r", encoding="utf-8"))
            print(f"[RESUME] Đã nạp dữ liệu truy vết có sẵn cho các kịch bản: {list(results.keys())}")
        except Exception:
            results = {}

    for sc in scenarios:
        if sc in results and len(results[sc].get("records", [])) == 152:
            print(f"[SKIP] Kịch bản {sc} đã có đủ 152 bản ghi truy vết.")
            continue
            
        gt_file = os.path.join(BENCHMARK_ROOT, f"ground_truth_{sc}.json")
        all_gt = json.load(open(gt_file, "r", encoding="utf-8"))
        chip_records = [x for x in all_gt if x["defect_type"] == "chip"]
        
        print(f"\n--- Đang xử lý {sc}: {len(chip_records)} ảnh Chip ---")
        sc_data = {
            "scenario": sc,
            "total_chips": len(chip_records),
            "records": [],
            "stats": {
                "rim_count": 0, "body_count": 0, "base_count": 0,
                "tp_chip_spatial": 0, "misclassified_stain_spatial": 0,
                "misclassified_thread_spatial": 0, "misclassified_ribbon_spatial": 0,
                "misclassified_crack_spatial": 0, "fn_total_spatial": 0,
                "legacy_tp_chip": 0, "legacy_misclassified": 0, "legacy_fn": 0
            }
        }
        
        t0 = time.time()
        for idx, item in enumerate(chip_records, 1):
            prof_id = f"{item['vase_id']}_{item['view_name']}"
            img_p = item["image_path"]
            trace = trace_chip_candidate(pipe, img_p, prof_id, item["bbox_xywh"], item["image_size"])
            
            rec = {
                "item_id": item["item_id"],
                "vase_id": item["vase_id"],
                "view_name": item["view_name"],
                "gt_bbox": item["bbox_xywh"],
                "image_size": item["image_size"],
                "trace": trace
            }
            sc_data["records"].append(rec)
            
            # Aggregate stats
            reg = trace["region"]
            sc_data["stats"][f"{reg}_count"] += 1
            
            if trace["spatial_matched"]:
                cat = trace["spatial_category"]
                if cat == "chip":
                    sc_data["stats"]["tp_chip_spatial"] += 1
                elif cat == "stain":
                    sc_data["stats"]["misclassified_stain_spatial"] += 1
                elif cat == "thread":
                    sc_data["stats"]["misclassified_thread_spatial"] += 1
                elif cat == "ribbon":
                    sc_data["stats"]["misclassified_ribbon_spatial"] += 1
                elif cat == "crack":
                    sc_data["stats"]["misclassified_crack_spatial"] += 1
            else:
                sc_data["stats"]["fn_total_spatial"] += 1
                
            if trace["legacy_matched"]:
                lcat = trace["legacy_category"]
                if lcat == "chip":
                    sc_data["stats"]["legacy_tp_chip"] += 1
                else:
                    sc_data["stats"]["legacy_misclassified"] += 1
            else:
                sc_data["stats"]["legacy_fn"] += 1
                
            if idx % 20 == 0 or idx == len(chip_records):
                el = time.time() - t0
                print(f"  [{sc}] {idx}/{len(chip_records)} ({el:.1f}s) | Spatial TP={sc_data['stats']['tp_chip_spatial']}, Misclass={sc_data['stats']['misclassified_stain_spatial']+sc_data['stats']['misclassified_thread_spatial']}, FN={sc_data['stats']['fn_total_spatial']}")
                
        results[sc] = sc_data
        with open(out_chip_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print(f"HOÀN THÀNH TRUY VẾT 760 CA CHIP! ĐÃ LƯU: {out_chip_file}")
    print("=" * 80)

if __name__ == "__main__":
    main()
