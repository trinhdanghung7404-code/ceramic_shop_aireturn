import os
import sys
import cv2
import numpy as np
import json

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2

def verify_and_export_overlays():
    pipe = ReferencePipelineV2()
    
    out_dir = os.path.join(BASE_DIR, "data", "overlays_verification")
    os.makedirs(out_dir, exist_ok=True)
    
    # Load exact Ground Truth from ground_truth_D1.json
    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}
    
    cases = [
        {"item_id": "B1_01_front_chip_00", "prof": "B1_01_front", "region": "rim", "type": "chip"},
        {"item_id": "B1_01_front_chip_01", "prof": "B1_01_front", "region": "body", "type": "chip"},
        {"item_id": "B1_02_back_chip_01", "prof": "B1_02_back", "region": "base", "type": "chip"},
        {"item_id": "B10_01_front_chip_01", "prof": "B10_01_front", "region": "base", "type": "chip"},
        {"item_id": "B1_01_front_crack_00", "prof": "B1_01_front", "region": "rim", "type": "crack"},
        {"item_id": "B1_02_back_crack_00", "prof": "B1_02_back", "region": "body", "type": "crack"},
        {"item_id": "B1_01_front_stain_00", "prof": "B1_01_front", "region": "body", "type": "stain"},
        {"item_id": "intact_01_B1_front", "prof": "B1_01_front", "region": "normal", "type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png"}
    ]
    
    reports = []
    
    for c in cases:
        cid = c["item_id"]
        gt_type = c["type"]
        prof_id = c["prof"]
        
        if gt_type == "normal":
            img_p = c["path"]
            gt_box = None
        else:
            gt_item = gt_map.get(cid)
            img_p = gt_item["image_path"]
            gt_box = gt_item["bbox_xywh"]
            
        raw_bgr = cv2.imread(img_p)
        raw_h, raw_w = raw_bgr.shape[:2]
        
        res = pipe.inspect_return(img_p, prof_id)
        defects = res.get("defects", [])
        
        vis = raw_bgr.copy()
        matched_pred = None
        min_d = 9999.0
        best_iou = 0.0
        
        if gt_box is not None:
            gx, gy, gw, gh = gt_box
            gcx, gcy = gx + gw / 2.0, gy + gh / 2.0
            g_diag = np.sqrt(gw**2 + gh**2)
            
            # Ground truth in Bright Green
            cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
            cv2.putText(vis, f"GT: {gt_type.upper()}", (gx, max(15, gy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            for d in defects:
                bx, by, bw, bh = d["bbox_raw"]
                dcx, dcy = bx + bw / 2.0, by + bh / 2.0
                dist = np.sqrt((dcx - gcx)**2 + (dcy - gcy)**2)
                
                # IoU
                ix1, iy1 = max(gx, bx), max(gy, by)
                ix2, iy2 = min(gx + gw, bx + bw), min(gy + gh, by + bh)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = gw * gh + bw * bh - inter
                iou = inter / float(max(1, union))
                
                if (iou >= 0.10 or dist <= g_diag + 25.0) and dist < min_d:
                    min_d = dist
                    best_iou = iou
                    matched_pred = d
        else:
            cv2.putText(vis, "GT: INTACT (NORMAL)", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
        for d in defects:
            bx, by, bw, bh = d["bbox_raw"]
            cat = d["category"]
            is_target_match = (d is matched_pred)
            
            if is_target_match:
                color = (0, 255, 255) if cat == "chip" else ((0, 0, 255) if cat == "crack" else (255, 128, 0))
                thick = 2
            else:
                color = (128, 128, 255) # Soft red for other detections / FP
                thick = 1
                
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, thick)
            label_text = f"{d['label']}"
            cv2.putText(vis, label_text, (bx, max(15, by - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
        out_img_name = f"overlay_{cid}.png"
        out_img_path = os.path.join(out_dir, out_img_name)
        cv2.imwrite(out_img_path, vis)
        print(f"[OVERLAY] Saved: {out_img_path} | GT: {gt_box} | Matched: {matched_pred['label'] if matched_pred else 'NONE'} (dist={min_d:.1f}px, IoU={best_iou:.3f})")
        
        reports.append({
            "case": cid,
            "image_path": out_img_path,
            "gt_type": gt_type,
            "region": c["region"],
            "gt_box": gt_box,
            "matched_prediction": matched_pred,
            "distance_px": round(min_d, 2) if min_d < 9999 else None,
            "iou": round(best_iou, 4),
            "total_defects_detected": len(defects),
            "transform_info": res.get("canvas_transform")
        })
        
    out_json = os.path.join(out_dir, "overlay_verification_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Full verification report saved: {out_json}")

if __name__ == "__main__":
    verify_and_export_overlays()
