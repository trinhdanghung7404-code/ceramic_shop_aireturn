import os
import sys
import cv2
import numpy as np
import json
import torch

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2, normalize_to_canvas_v2, canvas_bbox_to_raw

def audit_normal_false_positives():
    print("=== STARTING AUDIT OF FALSE POSITIVES ON 4 NORMAL IMAGES ===")
    pipe = ReferencePipelineV2()

    out_crops_dir = os.path.join(BASE_DIR, "data", "normal_fps_audit", "crops")
    out_overlays_dir = os.path.join(BASE_DIR, "data", "normal_fps_audit", "overlays")
    os.makedirs(out_crops_dir, exist_ok=True)
    os.makedirs(out_overlays_dir, exist_ok=True)

    normal_cases = [
        {"id": "intact_01_B1_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "prof_id": "B1_01_front"},
        {"id": "intact_02_B1_back", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", "prof_id": "B1_02_back"},
        {"id": "intact_05_B5_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png", "prof_id": "B5_01_front"},
        {"id": "intact_09_B14_front", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png", "prof_id": "B14_01_front"},
    ]

    all_fp_records = []

    for item in normal_cases:
        case_id = item["id"]
        img_p = item["path"]
        prof_id = item["prof_id"]

        print(f"\nProcessing {case_id} (Profile: {prof_id})...")
        prof = pipe._load_profile(prof_id)
        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]

        # Run pipeline inspection
        res = pipe.inspect_return(img_p, prof_id)
        defects = res.get("defects", [])
        accepted_cands = res.get("accepted_candidates", [])
        t_info = res.get("canvas_transform")

        raw_bgr = cv2.imread(img_p)
        raw_h, raw_w = raw_bgr.shape[:2]

        # Draw full overlay for this normal image
        overlay_full = raw_bgr.copy()

        # Canvas representations
        ret_bgr, ret_fg, _ = normalize_to_canvas_v2(img_p, target_size=1024)

        # Align ref to ret (as in pipeline)
        sift = cv2.SIFT_create(nfeatures=2500)
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), None)
        kp2, des2 = sift.detectAndCompute(cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY), None)
        M_align = None
        if des1 is not None and des2 is not None and len(des1) >= 4 and len(des2) >= 4:
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
            if len(matches) >= 8:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
                if M is not None and inliers is not None and inliers.sum() >= 10:
                    M_align = M

        if M_align is None:
            # Fallback
            M_align = np.array([[1.0, 0, 0], [0, 1.0, 0]], dtype=np.float32)

        ref_warped = cv2.warpAffine(ref_bgr, M_align, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_align, (1024, 1024), flags=cv2.INTER_NEAREST, borderValue=0)

        # Gray & Sobel maps
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)

        sob_rx = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        sob_ry = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_r = cv2.magnitude(sob_rx, sob_ry)

        sob_refx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        sob_refy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_ref = cv2.magnitude(sob_refx, sob_refy)
        delta_sobel = np.abs(sob_r - sob_ref)

        ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)

        for fp_idx, d in enumerate(defects):
            bx_raw, by_raw, bw_raw, bh_raw = d["bbox_raw"]
            cx_canv, cy_canv, cw_canv, ch_canv = d["bbox"]
            cat = d["category"]
            label = d["label"]
            conf = d["confidence"]
            dino_p = d["dino_probs"]
            dec_path = d.get("decision_path", "")

            # Match with accepted candidate details
            matched_cand = None
            for cand in accepted_cands:
                if cand["bbox_raw"] == [bx_raw, by_raw, bw_raw, bh_raw]:
                    matched_cand = cand
                    break

            # Metrics in ROI on canvas
            roi_sob_r = sob_r[cy_canv:cy_canv+ch_canv, cx_canv:cx_canv+cw_canv]
            roi_sob_ref = sob_ref[cy_canv:cy_canv+ch_canv, cx_canv:cx_canv+cw_canv]
            roi_d_sob = delta_sobel[cy_canv:cy_canv+ch_canv, cx_canv:cx_canv+cw_canv]

            mean_sob_r = float(np.mean(roi_sob_r)) if roi_sob_r.size > 0 else 0.0
            max_sob_r = float(np.max(roi_sob_r)) if roi_sob_r.size > 0 else 0.0
            mean_sob_ref = float(np.mean(roi_sob_ref)) if roi_sob_ref.size > 0 else 0.0
            max_sob_ref = float(np.max(roi_sob_ref)) if roi_sob_ref.size > 0 else 0.0
            max_d_sobel = float(np.max(roi_d_sob)) if roi_d_sob.size > 0 else 0.0

            dL_val = matched_cand.get("min_dL", 0.0) if matched_cand else 0.0
            dE_val = matched_cand.get("mean_dE", 0.0) if matched_cand else 0.0
            red_pur = matched_cand.get("max_red_purity", 0.0) if matched_cand else 0.0
            x_norm = d.get("x_norm", 0.5)
            y_norm = d.get("y_norm", 0.5)
            area_px = d.get("area_pixels", 0.0)
            aspect_ratio = matched_cand.get("aspect_ratio", 1.0) if matched_cand else 1.0

            # Crop raw image
            pad_raw = 10
            crop_y1 = max(0, by_raw - pad_raw)
            crop_y2 = min(raw_h, by_raw + bh_raw + pad_raw)
            crop_x1 = max(0, bx_raw - pad_raw)
            crop_x2 = min(raw_w, bx_raw + bw_raw + pad_raw)
            crop_raw = raw_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

            # Crop aligned reference on canvas
            crop_canv_ret = ret_bgr[max(0, cy_canv-10):min(1024, cy_canv+ch_canv+10), max(0, cx_canv-10):min(1024, cx_canv+cw_canv+10)]
            crop_canv_ref = ref_warped[max(0, cy_canv-10):min(1024, cy_canv+ch_canv+10), max(0, cx_canv-10):min(1024, cx_canv+cw_canv+10)]

            # Save comparison montage crop: [Return Image | Aligned Reference | Difference]
            h_comp = max(crop_canv_ret.shape[0], crop_canv_ref.shape[0])
            w_comp = max(crop_canv_ret.shape[1], crop_canv_ref.shape[1])
            if h_comp > 0 and w_comp > 0:
                ret_pad = cv2.resize(crop_canv_ret, (w_comp, h_comp))
                ref_pad = cv2.resize(crop_canv_ref, (w_comp, h_comp))
                diff_pad = cv2.absdiff(ret_pad, ref_pad)
                montage = np.hstack([ret_pad, ref_pad, diff_pad])
                # Add titles
                montage_vis = cv2.copyMakeBorder(montage, 25, 0, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
                cv2.putText(montage_vis, "Return", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(montage_vis, "Aligned Ref", (w_comp + 10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(montage_vis, "AbsDiff", (2*w_comp + 10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                crop_filename = f"{case_id}_fp_{fp_idx:02d}_{cat}.png"
                crop_path = os.path.join(out_crops_dir, crop_filename)
                cv2.imwrite(crop_path, montage_vis)
            else:
                crop_path = ""

            # Root Cause Evidence Categorization:
            # A: Vi sai do hoa văn men lam vốn có (Artwork differences)
            # B: Vi sai do Alignment không chính xác (Misalignment/warping error)
            # C: Vi sai tại biên vật thể hoặc vùng tiền xử lý (Boundary/segmentation sliver)
            # D: Candidate Generation tạo ứng viên từ nhiễu gradient hoặc nhiễu màu (Gradient/color noise)
            # E: Classifier phân loại sai một vùng không phải khuyết tật (Classifier error)
            causes = []

            # Check C: Boundary sliver
            if x_norm <= 0.06 or x_norm >= 0.94 or y_norm <= 0.05 or y_norm >= 0.95:
                causes.append("C_BOUNDARY_SILHOUETTE_SLIVER")

            # Check A vs B on artwork:
            # If reference already has high Sobel (artwork line)
            is_on_artwork = (max_sob_ref >= 150.0 or mean_sob_ref >= 80.0)
            if is_on_artwork:
                if max_d_sobel >= 240.0:
                    causes.append("A_MEN_LAM_ARTWORK_GRADIENT_MISMATCH")
                if mean_sob_r >= 120.0 and mean_sob_ref >= 120.0:
                    causes.append("B_ALIGNMENT_SUBPIXEL_SHEAR")

            # Check D: Noise specks / low dE
            if dE_val < 10.0 and max_d_sobel < 200.0:
                causes.append("D_CHROMATIC_NOISE_OR_GLARE")

            # Check E: Classifier error
            # When DINOv2 correctly said Normal (p_norm >= 0.50), but rules forced defect
            # OR when DINOv2 itself hallucinated defect class on normal patch
            if dino_p[0] >= 0.50:
                causes.append("E_RULE_OVERRIDE_OVER_NORMAL_DINO")
            elif max(dino_p[1:]) >= 0.50:
                causes.append("E_DINO_MISCLASSIFICATION_ON_NORMAL_ARTWORK")

            if not causes:
                causes.append("F_UNCLASSIFIED_OTHER")

            fp_record = {
                "case_id": case_id,
                "fp_index": fp_idx,
                "category": cat,
                "label": label,
                "confidence": conf,
                "decision_path": dec_path,
                "bbox_raw": [bx_raw, by_raw, bw_raw, bh_raw],
                "bbox_canvas": [cx_canv, cy_canv, cw_canv, ch_canv],
                "features": {
                    "area_px": area_px,
                    "aspect_ratio": aspect_ratio,
                    "min_dL": dL_val,
                    "mean_dE": dE_val,
                    "max_delta_sobel": round(max_d_sobel, 1),
                    "max_sobel_return": round(max_sob_r, 1),
                    "max_sobel_reference": round(max_sob_ref, 1),
                    "mean_sobel_reference": round(mean_sob_ref, 1),
                    "max_red_purity": round(red_pur, 3),
                    "x_norm": round(x_norm, 3),
                    "y_norm": round(y_norm, 3)
                },
                "dino_probs": {
                    "p_norm": dino_p[0],
                    "p_crack": dino_p[1],
                    "p_chip": dino_p[2],
                    "p_stain": dino_p[3]
                },
                "crop_montage_path": crop_path,
                "root_causes": causes
            }
            all_fp_records.append(fp_record)

            # Draw on full overlay
            cv2.rectangle(overlay_full, (bx_raw, by_raw), (bx_raw + bw_raw, by_raw + bh_raw), (0, 0, 255), 2)
            cv2.putText(overlay_full, f"FP#{fp_idx}:{label}", (bx_raw, max(15, by_raw - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        # Save full overlay image
        full_overlay_path = os.path.join(out_overlays_dir, f"{case_id}_all_fps_overlay.png")
        cv2.imwrite(full_overlay_path, overlay_full)
        print(f"Saved {case_id} full overlay with {len(defects)} FPs -> {full_overlay_path}")

    # Save complete JSON report
    out_audit_json = os.path.join(BASE_DIR, "data", "normal_fps_audit", "normal_fps_detailed_audit.json")
    with open(out_audit_json, "w", encoding="utf-8") as f:
        json.dump({
            "total_fps": len(all_fp_records),
            "summary_by_case": {
                "intact_01_B1_front": sum(1 for r in all_fp_records if r["case_id"] == "intact_01_B1_front"),
                "intact_02_B1_back": sum(1 for r in all_fp_records if r["case_id"] == "intact_02_B1_back"),
                "intact_05_B5_front": sum(1 for r in all_fp_records if r["case_id"] == "intact_05_B5_front"),
                "intact_09_B14_front": sum(1 for r in all_fp_records if r["case_id"] == "intact_09_B14_front"),
            },
            "records": all_fp_records
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Granular audit of {len(all_fp_records)} FPs saved to: {out_audit_json}")

if __name__ == "__main__":
    audit_normal_false_positives()
