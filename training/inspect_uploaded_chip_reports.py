import os
import json

UPLOADS_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn\uploads"
GT_D5 = r"E:\Ceramic_Defect_Benchmark\ground_truth_D5.json"

gt_data = {x["item_id"]: x for x in json.load(open(GT_D5, encoding="utf-8")) if x["defect_type"] == "chip"}

chip_files = [f for f in os.listdir(UPLOADS_DIR) if "_chip_" in f and f.endswith("_report.json")]
print(f"Total chip reports in uploads: {len(chip_files)}")

matched_tp = []
detected_other = []
unmatched = []

for cf in chip_files:
    # item_id is usually after the first prof_id prefix, e.g. B10_01_front_B10_01_front_chip_00_report.json
    # Let's match by looking for key in gt_data
    matched_gt = None
    for k in gt_data:
        if f"_{k}_report.json" in cf:
            matched_gt = gt_data[k]
            break
    if not matched_gt:
        continue
    
    rep = json.load(open(os.path.join(UPLOADS_DIR, cf), encoding="utf-8"))
    defects = rep.get("defects", [])
    candidate_audit = rep.get("candidate_audit", [])
    
    gx, gy, gw, gh = matched_gt["bbox_xywh"]
    img_w, img_h = matched_gt["image_size"]
    gt_x = (gx + gw/2.0) / float(img_w)
    gt_y = (gy + gh/2.0) / float(img_h)
    
    found_match = False
    for d in defects:
        dist = ((d["x_norm"] - gt_x)**2 + (d["y_norm"] - gt_y)**2)**0.5
        if dist <= 0.15:
            found_match = True
            info = {
                "item_id": matched_gt["item_id"],
                "file": cf,
                "gt_bbox": matched_gt["bbox_xywh"],
                "dist": round(dist, 4),
                "det_cat": d.get("category"),
                "det_label": d.get("label"),
                "det_bbox": d.get("bbox"),
                "candidates_in_audit": len(candidate_audit)
            }
            if d.get("category") == "chip":
                matched_tp.append(info)
            else:
                detected_other.append(info)
            break
    if not found_match:
        unmatched.append({
            "item_id": matched_gt["item_id"],
            "candidates_count": len(candidate_audit),
            "defects_count": len(defects)
        })

print(f"\n--- D5 Analysis from uploads ---")
print(f"Matched TP Chip: {len(matched_tp)}")
for m in matched_tp:
    print("  TP:", m)
print(f"Matched but other cat: {len(detected_other)}")
for m in detected_other:
    print("  Other:", m)
print(f"Unmatched: {len(unmatched)}")
