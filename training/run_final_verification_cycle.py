import os
import sys
import cv2
import numpy as np
import json
import time
import torch

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.pipeline_v2 import ReferencePipelineV2, normalize_to_canvas_v2, canvas_bbox_to_raw

def main():
    print("=" * 80)
    print("VÒNG KIỂM CHỨNG CUỐI PIPELINE V2: SCRIPT THỰC NGHIỆM ĐỘC LẬP TOÀN DIỆN")
    print("=" * 80)

    pipe = ReferencePipelineV2()

    # Load Ground Truth
    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

    # Load 59 Audited Normal FPs
    path_59 = os.path.join(BASE_DIR, "data", "normal_fps_audit", "normal_fps_detailed_audit.json")
    with open(path_59, "r", encoding="utf-8") as f:
        audit_59_data = json.load(f)
    records_59 = audit_59_data["records"]

    # 19 benchmark cases
    test_cases = [
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "prof_id": "B1_01_front", "id": "intact_01_B1_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", "prof_id": "B1_02_back", "id": "intact_02_B1_back"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png", "prof_id": "B5_01_front", "id": "intact_05_B5_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png", "prof_id": "B14_01_front", "id": "intact_09_B14_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png", "prof_id": "B22_01_front", "id": "intact_17_B22_front"},
        {"type": "crack", "prof_id": "B1_01_front", "id": "B1_01_front_crack_00"},
        {"type": "crack", "prof_id": "B1_02_back", "id": "B1_02_back_crack_00"},
        {"type": "crack", "prof_id": "B5_01_front", "id": "B5_01_front_crack_00"},
        {"type": "crack", "prof_id": "B10_01_front", "id": "B10_01_front_crack_00"},
        {"type": "chip", "prof_id": "B1_01_front", "region": "rim", "id": "B1_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_03_left", "region": "rim", "id": "B1_03_left_chip_01"},
        {"type": "chip", "prof_id": "B1_01_front", "region": "body", "id": "B1_01_front_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "body", "id": "B10_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_02_back", "region": "base", "id": "B1_02_back_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "base", "id": "B10_01_front_chip_01"},
        {"type": "stain", "prof_id": "B1_01_front", "id": "B1_01_front_stain_00"},
        {"type": "stain", "prof_id": "B5_01_front", "id": "B5_01_front_stain_00"},
        {"type": "stain", "prof_id": "B14_01_front", "id": "B14_01_front_stain_00"},
        {"type": "stain", "prof_id": "B10_01_front", "id": "B10_01_front_stain_00"},
    ]

    print(f"Tổng số ca kiểm thử: {len(test_cases)} (5 Normal, 4 Crack, 6 Chip, 4 Stain)")

    # -------------------------------------------------------------
    # THỰC NGHIỆM TASK B: Context Expansion trên 59 FP và 14 GT
    # -------------------------------------------------------------
    print("\n--- TASK B: KIỂM CHỨNG CONTEXT EXPANSION TRÊN 59 NORMAL FP & 14 GT ---")
    
    # We will test DINOv2 narrow ROI vs expanded ROI (+2 patches = +28px context)
    # on all 59 FPs and all 14 GTs
    context_expansion_results = {
        "normal_fps": [],
        "defect_gts": []
    }

    # Helper to compute DINOv2 feature map for an image
    def get_delta_f(ret_bgr, ref_warped):
        rgb_ret = cv2.cvtColor(cv2.resize(ret_bgr, (448, 448)), cv2.COLOR_BGR2RGB)
        rgb_ref = cv2.cvtColor(cv2.resize(ref_warped, (448, 448)), cv2.COLOR_BGR2RGB)
        t_ret = pipe.transform(rgb_ret).unsqueeze(0).to(pipe.device)
        t_ref = pipe.transform(rgb_ref).unsqueeze(0).to(pipe.device)
        with torch.no_grad():
            f_ret = pipe.backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0)
            f_ref = pipe.backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
            f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True)
            f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
            delta_f = torch.abs(f_ret - f_ref)
        return delta_f

    def get_dino_probs(delta_f, bbox_canvas, pad_patches=0):
        x, y, w, h = bbox_canvas
        scale_448 = 448.0 / 1024.0
        c1 = max(0, min(31, int(x * scale_448 // 14)))
        c2 = max(0, min(31, int((x + w) * scale_448 // 14)))
        r1 = max(0, min(31, int(y * scale_448 // 14)))
        r2 = max(0, min(31, int((y + h) * scale_448 // 14)))
        
        c1 = max(0, c1 - pad_patches)
        c2 = min(31, c2 + pad_patches)
        r1 = max(0, r1 - pad_patches)
        r2 = min(31, r2 + pad_patches)

        p_idx = [pr * 32 + pc for pr in range(r1, r2 + 1) for pc in range(c1, c2 + 1)]
        if len(p_idx) == 0:
            return [0.25, 0.25, 0.25, 0.25]
        with torch.no_grad():
            vec = delta_f[p_idx].mean(dim=0, keepdim=True).to(pipe.device)
            probs = torch.softmax(pipe.defect_head(vec), dim=-1)[0]
            return [float(p.item()) for p in probs]

    # Pre-cache delta_f for all normal and defect images
    delta_f_cache = {}
    canvas_cache = {}

    for item in test_cases:
        cid = item["id"]
        gt_type = item["type"]
        prof_id = item["prof_id"]
        if gt_type == "normal":
            img_p = item["path"]
        else:
            img_p = gt_map[cid]["image_path"]

        prof = pipe._load_profile(prof_id)
        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]
        ret_bgr, ret_fg, t_info = normalize_to_canvas_v2(img_p, target_size=1024)

        # SIFT RANSAC Alignment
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
                    s = np.sqrt(M[0, 0]**2 + M[0, 1]**2)
                    theta_deg = abs(np.arctan2(M[1, 0], M[0, 0]) * 180.0 / np.pi)
                    if 0.85 <= s <= 1.18 and theta_deg <= 30.0:
                        M_align = M
        if M_align is None:
            ret_pts = np.argwhere(ret_fg > 0)
            ref_pts = np.argwhere(ref_fg > 0)
            y1_r, x1_r = ret_pts.min(axis=0); y2_r, x2_r = ret_pts.max(axis=0)
            y1_ref, x1_ref = ref_pts.min(axis=0); y2_ref, x2_ref = ref_pts.max(axis=0)
            h_ret, w_ret = max(10, y2_r - y1_r), max(10, x2_r - x1_r)
            h_ref, w_ref = max(10, y2_ref - y1_ref), max(10, x2_ref - x1_ref)
            scale_align = min(h_ret / float(h_ref), w_ret / float(w_ref))
            tx = (x1_r + w_ret / 2.0) - (x1_ref + w_ref / 2.0) * scale_align
            ty = (y1_r + h_ret / 2.0) - (y1_ref + h_ref / 2.0) * scale_align
            M_align = np.array([[scale_align, 0, tx], [0, scale_align, ty]], dtype=np.float32)

        ref_warped = cv2.warpAffine(ref_bgr, M_align, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_align, (1024, 1024), flags=cv2.INTER_NEAREST, borderValue=0)
        common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
        valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0

        # Photometric balance
        ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        off_L = np.median(ret_lab[valid_inspect_mask, 0]) - np.median(ref_lab[valid_inspect_mask, 0])
        off_a = np.median(ret_lab[valid_inspect_mask, 1]) - np.median(ref_lab[valid_inspect_mask, 1])
        off_b = np.median(ret_lab[valid_inspect_mask, 2]) - np.median(ref_lab[valid_inspect_mask, 2])
        ret_lab[..., 0] -= off_L
        ret_lab[..., 1] -= off_a
        ret_lab[..., 2] -= off_b

        # Min maps
        k_size = 7; pad = k_size // 2
        ref_lab_padded = cv2.copyMakeBorder(ref_lab, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        min_dL_map = np.full((1024, 1024), 999.0, dtype=np.float32)
        min_dE_map = np.full((1024, 1024), 999.0, dtype=np.float32)
        signed_dL_at_min = np.zeros((1024, 1024), dtype=np.float32)

        for dy in range(k_size):
            for dx in range(k_size):
                shifted = ref_lab_padded[dy:dy+1024, dx:dx+1024]
                dL_s = ret_lab[..., 0] - shifted[..., 0]
                da_s = ret_lab[..., 1] - shifted[..., 1]
                db_s = ret_lab[..., 2] - shifted[..., 2]
                dE_s = np.sqrt(dL_s**2 + da_s**2 + db_s**2)
                smaller = dE_s < min_dE_map
                min_dE_map[smaller] = dE_s[smaller]
                min_dL_map[smaller] = np.abs(dL_s)[smaller]
                signed_dL_at_min[smaller] = dL_s[smaller]

        min_dE_map[~valid_inspect_mask] = 0.0
        min_dL_map[~valid_inspect_mask] = 0.0

        # Sobel maps
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2GRAY)
        sob_rx = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        sob_ry = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_r = cv2.magnitude(sob_rx, sob_ry)
        sob_refx = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        sob_refy = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        sob_ref = cv2.magnitude(sob_refx, sob_refy)
        delta_sobel = np.abs(sob_r - sob_ref)

        ret_b = ret_bgr[:, :, 0].astype(np.float32)
        ret_g = ret_bgr[:, :, 1].astype(np.float32)
        ret_r = ret_bgr[:, :, 2].astype(np.float32)
        sum_rgb = ret_b + ret_g + ret_r + 1e-6
        red_purity = np.maximum(0.0, (ret_r - np.maximum(ret_g, ret_b)) / sum_rgb)

        df = get_delta_f(ret_bgr, ref_warped)
        delta_f_cache[cid] = df
        canvas_cache[cid] = {
            "ret_bgr": ret_bgr, "ref_warped": ref_warped, "t_info": t_info,
            "min_dE_map": min_dE_map, "min_dL_map": min_dL_map, "signed_dL_at_min": signed_dL_at_min,
            "delta_sobel": delta_sobel, "sob_r": sob_r, "sob_ref": sob_ref, "red_purity": red_purity,
            "valid_inspect_mask": valid_inspect_mask, "common_vase": common_vase
        }

    # B1: Test Context Expansion on 59 Normal FPs
    print("Testing Context Expansion on 59 Normal FPs...")
    classes = ["normal", "crack", "chip", "stain"]
    fp_changed_to_normal = 0
    fp_still_defect = 0
    fp_details = []

    for r in records_59:
        cid = r["case_id"]
        bbox_c = r["bbox_canvas"]
        df = delta_f_cache[cid]
        
        p_narrow = get_dino_probs(df, bbox_c, pad_patches=0)
        p_exp = get_dino_probs(df, bbox_c, pad_patches=2)

        pred_narrow = classes[int(np.argmax(p_narrow))]
        pred_exp = classes[int(np.argmax(p_exp))]

        changed = (pred_narrow != pred_exp)
        if pred_exp == "normal":
            fp_changed_to_normal += 1
        else:
            fp_still_defect += 1

        fp_details.append({
            "case_id": cid,
            "fp_index": r["fp_index"],
            "bbox_canvas": bbox_c,
            "original_assigned_category": r["category"],
            "decision_path": r["decision_path"],
            "p_narrow": [round(p, 4) for p in p_narrow],
            "pred_narrow": pred_narrow,
            "p_exp": [round(p, 4) for p in p_exp],
            "pred_exp": pred_exp,
            "status": "FLIPPED_TO_NORMAL" if (pred_narrow != "normal" and pred_exp == "normal") else ("KEPT_NORMAL" if pred_exp == "normal" else "STILL_DEFECT")
        })

    print(f"Normal 59 FPs with Context Expansion: {fp_changed_to_normal} resolved to Normal, {fp_still_defect} still Defect.")

    # B2: Test Context Expansion on 14 Defect GTs
    print("\nTesting Context Expansion on 14 Defect GTs...")
    gt_details = []
    gt_suppressed_to_normal = 0
    gt_preserved_as_defect = 0

    for item in test_cases:
        if item["type"] == "normal":
            continue
        cid = item["id"]
        gt_type = item["type"]
        gt_box_raw = gt_map[cid]["bbox_xywh"]
        t_info = canvas_cache[cid]["t_info"]
        
        # Transform raw GT bbox to canvas
        gx, gy, gw, gh = gt_box_raw
        x_min, y_min, _, _ = t_info["crop_box"]
        scale = t_info["scale"]
        x_off, y_off = t_info["canvas_offset"]
        cx = int(round((gx - x_min) * scale + x_off))
        cy = int(round((gy - y_min) * scale + y_off))
        cw = int(round(gw * scale))
        ch = int(round(gh * scale))
        bbox_c = [cx, cy, cw, ch]

        df = delta_f_cache[cid]
        p_narrow = get_dino_probs(df, bbox_c, pad_patches=0)
        p_exp = get_dino_probs(df, bbox_c, pad_patches=2)

        pred_narrow = classes[int(np.argmax(p_narrow))]
        pred_exp = classes[int(np.argmax(p_exp))]

        if pred_exp == "normal":
            gt_suppressed_to_normal += 1
        else:
            gt_preserved_as_defect += 1

        gt_details.append({
            "case_id": cid,
            "gt_type": gt_type,
            "bbox_raw": gt_box_raw,
            "bbox_canvas": bbox_c,
            "p_narrow": [round(p, 4) for p in p_narrow],
            "pred_narrow": pred_narrow,
            "p_exp": [round(p, 4) for p in p_exp],
            "pred_exp": pred_exp,
            "defect_preserved": (pred_exp != "normal"),
            "correct_class_narrow": (pred_narrow == gt_type),
            "correct_class_exp": (pred_exp == gt_type)
        })

    print(f"Defect 14 GTs with Context Expansion: {gt_preserved_as_defect} preserved as Defect, {gt_suppressed_to_normal} suppressed to Normal.")

    # -------------------------------------------------------------
    # THỰC NGHIỆM TASK C: Kiểm chứng Physical Crack Override
    # -------------------------------------------------------------
    print("\n--- TASK C: KIỂM CHỨNG PHYSICAL CRACK OVERRIDE ---")
    # Rule to check: delta_sobel >= 200 AND max_sobel_cand >= 200
    # Let's inspect which of the 59 FPs triggered this rule, their delta_L, pixel connected structure, and compare with 4 Crack GTs
    override_fp_analysis = []
    for r in records_59:
        cid = r["case_id"]
        c_cache = canvas_cache[cid]
        x, y, w, h = r["bbox_canvas"]
        
        roi_delta_sob = c_cache["delta_sobel"][y:y+h, x:x+w]
        roi_sob_r = c_cache["sob_r"][y:y+h, x:x+w]
        roi_sob_ref = c_cache["sob_ref"][y:y+h, x:x+w]
        roi_dL = c_cache["signed_dL_at_min"][y:y+h, x:x+w]
        roi_dE = c_cache["min_dE_map"][y:y+h, x:x+w]

        max_dsob = float(np.max(roi_delta_sob)) if roi_delta_sob.size > 0 else 0.0
        max_sobr = float(np.max(roi_sob_r)) if roi_sob_r.size > 0 else 0.0
        max_sobref = float(np.max(roi_sob_ref)) if roi_sob_ref.size > 0 else 0.0
        min_dL = float(np.min(roi_dL)) if roi_dL.size > 0 else 0.0
        p05_dL = float(np.percentile(roi_dL, 5)) if roi_dL.size > 0 else 0.0
        
        # Check if rule was triggered
        triggers_rule = (max_dsob >= 200.0 and max_sobr >= 200.0)
        
        # Check dark groove line continuity
        # A real crack has continuous pixels with dL <= -40 along a thin line
        dark_groove_mask = (roi_dL <= -30.0) & (roi_delta_sob >= 150.0)
        n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(dark_groove_mask.astype(np.uint8))
        max_groove_len = int(np.max(cc_stats[1:, cv2.CC_STAT_AREA])) if n_cc > 1 else 0

        override_fp_analysis.append({
            "case_id": cid,
            "fp_index": r["fp_index"],
            "bbox_canvas": [x, y, w, h],
            "assigned_cat": r["category"],
            "decision_path": r["decision_path"],
            "triggers_rule": triggers_rule,
            "max_delta_sobel": round(max_dsob, 1),
            "max_sobel_return": round(max_sobr, 1),
            "max_sobel_reference": round(max_sobref, 1),
            "min_dL": round(min_dL, 1),
            "p05_dL": round(p05_dL, 1),
            "max_groove_len": max_groove_len
        })

    # Compare with 4 Crack GTs
    override_crack_gt_analysis = []
    for item in test_cases:
        if item["type"] != "crack":
            continue
        cid = item["id"]
        c_cache = canvas_cache[cid]
        gt_box_raw = gt_map[cid]["bbox_xywh"]
        t_info = c_cache["t_info"]
        gx, gy, gw, gh = gt_box_raw
        x_min, y_min, _, _ = t_info["crop_box"]
        scale = t_info["scale"]
        x_off, y_off = t_info["canvas_offset"]
        cx = int(round((gx - x_min) * scale + x_off))
        cy = int(round((gy - y_min) * scale + y_off))
        cw = int(round(gw * scale))
        ch = int(round(gh * scale))

        roi_delta_sob = c_cache["delta_sobel"][cy:cy+ch, cx:cx+cw]
        roi_sob_r = c_cache["sob_r"][cy:cy+ch, cx:cx+cw]
        roi_sob_ref = c_cache["sob_ref"][cy:cy+ch, cx:cx+cw]
        roi_dL = c_cache["signed_dL_at_min"][cy:cy+ch, cx:cx+cw]

        max_dsob = float(np.max(roi_delta_sob)) if roi_delta_sob.size > 0 else 0.0
        max_sobr = float(np.max(roi_sob_r)) if roi_sob_r.size > 0 else 0.0
        max_sobref = float(np.max(roi_sob_ref)) if roi_sob_ref.size > 0 else 0.0
        min_dL = float(np.min(roi_dL)) if roi_dL.size > 0 else 0.0
        p05_dL = float(np.percentile(roi_dL, 5)) if roi_dL.size > 0 else 0.0

        dark_groove_mask = (roi_dL <= -30.0) & (roi_delta_sob >= 150.0)
        n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(dark_groove_mask.astype(np.uint8))
        max_groove_len = int(np.max(cc_stats[1:, cv2.CC_STAT_AREA])) if n_cc > 1 else 0

        override_crack_gt_analysis.append({
            "case_id": cid,
            "bbox_canvas": [cx, cy, cw, ch],
            "max_delta_sobel": round(max_dsob, 1),
            "max_sobel_return": round(max_sobr, 1),
            "max_sobel_reference": round(max_sobref, 1),
            "min_dL": round(min_dL, 1),
            "p05_dL": round(p05_dL, 1),
            "max_groove_len": max_groove_len
        })

    # -------------------------------------------------------------
    # THỰC NGHIỆM TASK D: 5 Cấu hình kết hợp có kiểm soát
    # -------------------------------------------------------------
    print("\n--- TASK D: THỰC NGHIỆM 5 CẤU HÌNH KẾT HỢP CÓ KIỂM SOÁT ---")
    # Configurations to evaluate:
    # 1. Baseline V2 (Strict 59 candidates threshold: area >= 25 or arc >= 30, max >= 14)
    # 2. Option E (Baseline + Multi-Signal Consensus)
    # 3. Option E + Context Expansion
    # 4. Option E + Verified Crack Override
    # 5. Option E + Context Expansion + Verified Crack Override

    configs = [
        "1_baseline_v2",
        "2_option_e",
        "3_option_e_plus_context_exp",
        "4_option_e_plus_verified_crack_override",
        "5_option_e_all_combined"
    ]

    def evaluate_configuration(config_name):
        print(f"\n--- Đang chạy cấu hình: {config_name} ---")
        stats = {
            "normal": {"total": 5, "tn": 0, "fp_images": 0, "total_fp_boxes": 0},
            "crack": {"total": 4, "tp_strict": 0, "tp_prox": 0, "fn": 0, "fp": 0, "misclassified": 0},
            "chip": {"total": 6, "tp_strict": 0, "tp_prox": 0, "fn": 0, "fp": 0, "misclassified": 0},
            "stain": {"total": 4, "tp_strict": 0, "tp_prox": 0, "fn": 0, "fp": 0, "misclassified": 0}
        }
        case_records = []

        for item in test_cases:
            cid = item["id"]
            gt_type = item["type"]
            prof_id = item["prof_id"]
            c_cache = canvas_cache[cid]
            df = delta_f_cache[cid]
            t_info = c_cache["t_info"]

            valid_inspect_mask = c_cache["valid_inspect_mask"]
            min_dL_map = c_cache["min_dL_map"]
            min_dE_map = c_cache["min_dE_map"]
            signed_dL_at_min = c_cache["signed_dL_at_min"]
            delta_sobel = c_cache["delta_sobel"]
            sob_ref = c_cache["sob_ref"]
            red_purity = c_cache["red_purity"]
            common_vase = c_cache["common_vase"]
            ys_v, xs_v = np.where(common_vase > 0)
            vx, vy, vw, vh = (int(xs_v.min()), int(ys_v.min()), int(xs_v.max() - xs_v.min()), int(ys_v.max() - ys_v.min())) if len(ys_v) > 0 else (0, 0, 1024, 1024)

            # Candidate Generation (Strict Pipeline V2 standard: area >= 25 or arc >= 30, max >= 14)
            salient_mechanical = (min_dL_map >= 15.0) & ((delta_sobel >= 120.0) | (signed_dL_at_min < -15.0))
            salient_chromatic = (min_dE_map >= 16.0) | (red_purity >= 0.18)
            salient_fracture = (delta_sobel >= 240.0) & (sob_ref < 180.0)
            binary_defect_signals = (salient_mechanical | salient_chromatic | salient_fracture) & valid_inspect_mask

            binary_closed = cv2.morphologyEx(
                binary_defect_signals.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )
            cnts, _ = cv2.findContours(binary_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            raw_candidates = []
            for c in cnts:
                area = float(cv2.contourArea(c))
                arc = float(cv2.arcLength(c, False))
                x, y, w, h = cv2.boundingRect(c)
                # Strict pipeline_v2 noise speck threshold
                if (area >= 25.0 or (arc >= 30.0 and max(w, h) >= 14)) and max(w, h) < 300:
                    raw_candidates.append({"contour": c, "bbox": (x, y, w, h), "area": area, "arc_len": arc})

            detected_defects = []
            for cand in raw_candidates:
                c = cand["contour"]
                x, y, w, h = cand["bbox"]
                area = cand["area"]
                arc = cand["arc_len"]

                roi_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(roi_mask, [c - np.array([x, y])], -1, 255, -1)
                pts_mask = roi_mask > 0

                roi_dL_signed = signed_dL_at_min[y:y+h, x:x+w][pts_mask]
                roi_dE = min_dE_map[y:y+h, x:x+w][pts_mask]
                roi_sobel = delta_sobel[y:y+h, x:x+w][pts_mask]
                roi_red = red_purity[y:y+h, x:x+w][pts_mask]

                min_dL = float(np.min(roi_dL_signed)) if len(roi_dL_signed) > 0 else 0.0
                p05_dL = float(np.percentile(roi_dL_signed, 5)) if len(roi_dL_signed) > 0 else 0.0
                mean_dE = float(np.mean(roi_dE)) if len(roi_dE) > 0 else 0.0
                max_sobel = float(np.max(roi_sobel)) if len(roi_sobel) > 0 else 0.0
                max_red_purity = float(np.max(roi_red)) if len(roi_red) > 0 else 0.0
                mean_red_purity = float(np.mean(roi_red)) if len(roi_red) > 0 else 0.0

                cx_cand = x + w / 2.0; cy_cand = y + h / 2.0
                x_norm = float(np.clip((cx_cand - vx) / float(max(1, vw)), 0.0, 1.0))
                y_norm = float(np.clip((cy_cand - vy) / float(max(1, vh)), 0.0, 1.0))
                aspect_ratio = max(w, h) / float(max(1, min(w, h)))
                solidity = area / float(max(1, w * h))

                bbox_c = [int(x), int(y), int(w), int(h)]
                p_narrow = get_dino_probs(df, bbox_c, pad_patches=0)
                p_exp = get_dino_probs(df, bbox_c, pad_patches=2)

                p_norm, p_crack, p_chip, p_stain = p_narrow
                p_norm_e, p_crack_e, p_chip_e, p_stain_e = p_exp

                # Common physical indicators
                is_rim_chip = (y_norm <= 0.08 and area >= 15.0 and max_sobel >= 100.0)
                is_deep_gouge = (min_dL <= -18.0 or p05_dL <= -12.0)
                is_elongated_fracture = (aspect_ratio >= 2.0 and min(w, h) <= 25 and max_sobel >= 200.0)

                # ==================== CONFIG FILTERING ====================
                if config_name == "1_baseline_v2":
                    if p_norm >= 0.55 and min_dL > -25.0 and max_sobel < 240.0 and mean_red_purity < 0.12:
                        continue
                    if min_dL >= -10.0 and max_sobel < 160.0 and p_norm > 0.45 and mean_red_purity < 0.10:
                        continue
                    if (x_norm <= 0.015 or x_norm >= 0.985) and area < 30.0 and max_sobel < 250.0:
                        continue

                elif config_name == "2_option_e":
                    # Option E: Multi-signal consensus without neural context expansion
                    # Energy floor
                    has_energy = (mean_dE >= 6.0) or (min_dL <= -16.0) or (is_rim_chip) or (is_elongated_fracture and max_sobel >= 240.0) or (mean_red_purity >= 0.15)
                    if not has_energy:
                        continue
                    # Baseline suppression
                    if p_norm >= 0.55 and min_dL > -25.0 and max_sobel < 240.0 and mean_red_purity < 0.12:
                        continue
                    if min_dL >= -10.0 and max_sobel < 160.0 and p_norm > 0.45 and mean_red_purity < 0.10:
                        continue
                    if (x_norm <= 0.015 or x_norm >= 0.985) and area < 30.0 and max_sobel < 250.0:
                        continue

                elif config_name == "3_option_e_plus_context_exp":
                    # Option E with Context Expansion
                    has_energy = (mean_dE >= 6.0) or (min_dL <= -16.0) or (is_rim_chip) or (is_elongated_fracture and max_sobel >= 240.0) or (mean_red_purity >= 0.15)
                    if not has_energy:
                        continue
                    # Context expanded suppression: if expanded context sees Normal with high confidence and no deep fracture
                    if p_norm_e >= 0.65 and min_dL > -35.0 and not is_rim_chip and mean_red_purity < 0.12:
                        continue
                    if p_norm >= 0.55 and min_dL > -25.0 and max_sobel < 240.0 and mean_red_purity < 0.12:
                        continue
                    if min_dL >= -10.0 and max_sobel < 160.0 and p_norm > 0.45 and mean_red_purity < 0.10:
                        continue
                    if (x_norm <= 0.015 or x_norm >= 0.985) and area < 30.0 and max_sobel < 250.0:
                        continue

                elif config_name == "4_option_e_plus_verified_crack_override":
                    has_energy = (mean_dE >= 6.0) or (min_dL <= -16.0) or (is_rim_chip) or (is_elongated_fracture and max_sobel >= 240.0) or (mean_red_purity >= 0.15)
                    if not has_energy:
                        continue
                    if p_norm >= 0.55 and min_dL > -25.0 and max_sobel < 240.0 and mean_red_purity < 0.12:
                        continue
                    if min_dL >= -10.0 and max_sobel < 160.0 and p_norm > 0.45 and mean_red_purity < 0.10:
                        continue
                    if (x_norm <= 0.015 or x_norm >= 0.985) and area < 30.0 and max_sobel < 250.0:
                        continue

                elif config_name == "5_option_e_all_combined":
                    has_energy = (mean_dE >= 6.0) or (min_dL <= -16.0) or (is_rim_chip) or (is_elongated_fracture and max_sobel >= 240.0) or (mean_red_purity >= 0.15)
                    if not has_energy:
                        continue
                    if p_norm_e >= 0.65 and min_dL > -35.0 and not is_rim_chip and mean_red_purity < 0.12:
                        continue
                    if p_norm >= 0.55 and min_dL > -25.0 and max_sobel < 240.0 and mean_red_purity < 0.12:
                        continue
                    if min_dL >= -10.0 and max_sobel < 160.0 and p_norm > 0.45 and mean_red_purity < 0.10:
                        continue
                    if (x_norm <= 0.015 or x_norm >= 0.985) and area < 30.0 and max_sobel < 250.0:
                        continue

                # ==================== CLASSIFICATION & OVERRIDE ====================
                # Use context expanded probabilities if enabled in config 3 & 5
                use_exp = config_name in ["3_option_e_plus_context_exp", "5_option_e_all_combined"]
                eval_p_norm = p_norm_e if (use_exp and p_norm_e >= 0.60) else p_norm
                eval_p_crack = p_crack_e if (use_exp and np.max([p_crack_e, p_chip_e, p_stain_e]) >= 0.60) else p_crack
                eval_p_chip = p_chip_e if (use_exp and np.max([p_crack_e, p_chip_e, p_stain_e]) >= 0.60) else p_chip
                eval_p_stain = p_stain_e if (use_exp and np.max([p_crack_e, p_chip_e, p_stain_e]) >= 0.60) else p_stain

                has_crack_features = (aspect_ratio >= 2.0 and min(w, h) <= 25 and max_sobel >= 200.0) or \
                                     (solidity <= 0.22 and max_sobel >= 200.0) or \
                                     (eval_p_crack >= 0.50 and aspect_ratio >= 1.5)
                has_chip_features = ((min_dL <= -16.0 or p05_dL <= -12.0) and aspect_ratio < 2.5 and max_sobel >= 120.0) or \
                                    (y_norm <= 0.08 and area >= 15.0 and max_sobel >= 100.0) or \
                                    (eval_p_chip >= 0.45 and aspect_ratio < 2.5)
                has_stain_features = (mean_red_purity >= 0.15) or \
                                     (mean_dE >= 15.0 and max_sobel < 220.0 and min_dL > -16.0) or \
                                     (eval_p_stain >= 0.55 and min_dL > -16.0)

                # Verified Crack Override:
                # In config 4 and 5, only allow physical crack override if there is real depth depression (min_dL <= -60.0 or groove continuity)
                # and not when on normal reference artwork without fracture depression
                verified_crack_override_ok = True
                if config_name in ["4_option_e_plus_verified_crack_override", "5_option_e_all_combined"]:
                    if has_crack_features and not (eval_p_crack >= 0.50):
                        # Pure physical rule trigger: check depth
                        if min_dL > -60.0 and not is_elongated_fracture:
                            verified_crack_override_ok = False

                defect_scores = [eval_p_crack, eval_p_chip, eval_p_stain]
                top_defect_idx = int(np.argmax(defect_scores))
                top_defect_prob = defect_scores[top_defect_idx]
                cat_map = ["crack", "chip", "stain"]

                assigned_cat = None
                assigned_conf = 0.0
                decision_path = ""

                if top_defect_prob >= 0.60:
                    pred_c = cat_map[top_defect_idx]
                    assigned_cat = pred_c
                    assigned_conf = float(top_defect_prob)
                    decision_path = f"DINO_HIGH_{pred_c.upper()}"
                elif has_crack_features and verified_crack_override_ok and not (has_chip_features and aspect_ratio < 1.6):
                    assigned_cat = "crack"
                    assigned_conf = max(eval_p_crack, 0.95)
                    decision_path = "PHYSICAL_CRACK"
                elif has_chip_features:
                    assigned_cat = "chip"
                    assigned_conf = max(eval_p_chip, 0.90)
                    decision_path = "PHYSICAL_CHIP"
                elif has_stain_features:
                    assigned_cat = "stain"
                    assigned_conf = max(eval_p_stain, 0.92)
                    decision_path = "PHYSICAL_STAIN"
                elif top_defect_prob >= 0.35:
                    assigned_cat = cat_map[top_defect_idx]
                    assigned_conf = float(top_defect_prob)
                    decision_path = "DINO_LOW"
                else:
                    continue

                bbox_raw = canvas_bbox_to_raw((x, y, w, h), t_info)
                detected_defects.append({
                    "category": assigned_cat,
                    "label": f"{assigned_cat.upper()} ({int(assigned_conf * 100)}%)",
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "bbox_raw": bbox_raw,
                    "area_pixels": float(area),
                    "confidence": round(assigned_conf, 4),
                    "decision_path": decision_path
                })

            final_defects = pipe._nms_defects(detected_defects, iou_thresh=0.30)
            is_dam = len(final_defects) > 0

            # Match against GT
            crec = {"id": cid, "gt_type": gt_type, "is_damaged": is_dam, "defects_count": len(final_defects)}

            if gt_type == "normal":
                if not is_dam:
                    stats["normal"]["tn"] += 1
                    crec["status"] = "TN"
                else:
                    stats["normal"]["fp_images"] += 1
                    stats["normal"]["total_fp_boxes"] += len(final_defects)
                    crec["status"] = f"FP ({len(final_defects)} boxes)"
                    for d in final_defects:
                        stats[d["category"]]["fp"] += 1
            else:
                gt_box = gt_map[cid]["bbox_xywh"]
                gx, gy, gw, gh = gt_box
                g_cx, g_cy = gx + gw / 2.0, gy + gh / 2.0

                matched = False
                matched_strict = False
                matched_prox = False
                best_iou = 0.0
                best_d = 999.0
                best_pred = None

                for d in final_defects:
                    bx, by, bw, bh = d["bbox_raw"]
                    d_cx, d_cy = bx + bw / 2.0, by + bh / 2.0

                    inter_x1 = max(gx, bx); inter_y1 = max(gy, by)
                    inter_x2 = min(gx + gw, bx + bw); inter_y2 = min(gy + gh, by + bh)
                    inter_w = max(0, inter_x2 - inter_x1); inter_h = max(0, inter_y2 - inter_y1)
                    inter_area = inter_w * inter_h
                    union_area = gw * gh + bw * bh - inter_area
                    iou = inter_area / float(union_area) if union_area > 0 else 0.0
                    dist = np.sqrt((g_cx - d_cx)**2 + (g_cy - d_cy)**2)

                    if iou > best_iou:
                        best_iou = iou
                    if dist < best_d:
                        best_d = dist
                        best_pred = d

                    # Strict IoU condition: IoU >= 0.20 (or IoU >= 0.10)
                    if iou >= 0.15:
                        matched_strict = True
                        matched = True
                        best_pred = d
                        break
                    elif dist <= 35.0:
                        matched_prox = True
                        matched = True

                if matched:
                    pred_cat = best_pred["category"]
                    if pred_cat == gt_type:
                        if matched_strict:
                            stats[gt_type]["tp_strict"] += 1
                            crec["status"] = f"TP_STRICT (IoU={best_iou:.3f}, d={best_d:.1f}px)"
                        else:
                            stats[gt_type]["tp_prox"] += 1
                            crec["status"] = f"TP_PROXIMITY_ONLY (IoU={best_iou:.3f}, d={best_d:.1f}px)"
                    else:
                        stats[gt_type]["misclassified"] += 1
                        crec["status"] = f"MISCLASSIFIED as {pred_cat} (IoU={best_iou:.3f}, d={best_d:.1f}px)"
                else:
                    stats[gt_type]["fn"] += 1
                    crec["status"] = "FN (MISSED)"

                # Accounting for other defect predictions on defective image as FPs
                for d in final_defects:
                    if d is not best_pred:
                        stats[d["category"]]["fp"] += 1

            case_records.append(crec)

        # Compute metrics
        normal_fpr = round((stats["normal"]["fp_images"] / float(stats["normal"]["total"])) * 100.0, 2)
        cat_metrics = {}
        macro_f1_strict = 0.0
        macro_f1_all_tp = 0.0

        for c in ["crack", "chip", "stain"]:
            tp_s = stats[c]["tp_strict"]
            tp_p = stats[c]["tp_prox"]
            tp_tot = tp_s + tp_p
            fp = stats[c]["fp"]
            fn = stats[c]["fn"] + stats[c]["misclassified"]
            tot_gt = stats[c]["total"]

            prec_s = round((tp_s / float(tp_s + fp)) * 100.0, 2) if (tp_s + fp) > 0 else 0.0
            rec_s = round((tp_s / float(tot_gt)) * 100.0, 2) if tot_gt > 0 else 0.0
            f1_s = round((2 * prec_s * rec_s / (prec_s + rec_s)) / 100.0, 4) if (prec_s + rec_s) > 0 else 0.0

            prec_tot = round((tp_tot / float(tp_tot + fp)) * 100.0, 2) if (tp_tot + fp) > 0 else 0.0
            rec_tot = round((tp_tot / float(tot_gt)) * 100.0, 2) if tot_gt > 0 else 0.0
            f1_tot = round((2 * prec_tot * rec_tot / (prec_tot + rec_tot)) / 100.0, 4) if (prec_tot + rec_tot) > 0 else 0.0

            cat_metrics[c] = {
                "tp_strict": tp_s,
                "tp_proximity_only": tp_p,
                "tp_total": tp_tot,
                "fp": fp,
                "fn": stats[c]["fn"],
                "misclassified": stats[c]["misclassified"],
                "strict": {"precision": prec_s, "recall": rec_s, "f1": f1_s},
                "total_tp": {"precision": prec_tot, "recall": rec_tot, "f1": f1_tot}
            }
            macro_f1_strict += f1_s / 3.0
            macro_f1_all_tp += f1_tot / 3.0

        print(f"[{config_name}] Normal FP boxes: {stats['normal']['total_fp_boxes']}, FPR: {normal_fpr}%")
        print(f"[{config_name}] Crack  - Strict TP: {stats['crack']['tp_strict']}, Prox TP: {stats['crack']['tp_prox']}, FN: {stats['crack']['fn']}, Misclass: {stats['crack']['misclassified']}, F1: {cat_metrics['crack']['strict']['f1']}")
        print(f"[{config_name}] Chip   - Strict TP: {stats['chip']['tp_strict']}, Prox TP: {stats['chip']['tp_prox']}, FN: {stats['chip']['fn']}, Misclass: {stats['chip']['misclassified']}, F1: {cat_metrics['chip']['strict']['f1']}")
        print(f"[{config_name}] Stain  - Strict TP: {stats['stain']['tp_strict']}, Prox TP: {stats['stain']['tp_prox']}, FN: {stats['stain']['fn']}, Misclass: {stats['stain']['misclassified']}, F1: {cat_metrics['stain']['strict']['f1']}")
        print(f"[{config_name}] Macro F1 (Strict): {macro_f1_strict:.4f} | Macro F1 (With Prox): {macro_f1_all_tp:.4f}")

        return {
            "config": config_name,
            "normal_stats": {
                "tn": stats["normal"]["tn"],
                "fp_images": stats["normal"]["fp_images"],
                "total_fp_boxes": stats["normal"]["total_fp_boxes"],
                "fpr": normal_fpr
            },
            "metrics": cat_metrics,
            "macro_f1_strict": round(macro_f1_strict, 4),
            "macro_f1_all_tp": round(macro_f1_all_tp, 4),
            "case_records": case_records
        }

    all_configs_results = {}
    for cfg in configs:
        all_configs_results[cfg] = evaluate_configuration(cfg)

    # -------------------------------------------------------------
    # GHI NHẬN KẾT QUẢ ĐỘC LẬP VÀO FILE JSON
    # -------------------------------------------------------------
    final_output = {
        "task_b_context_expansion": {
            "summary_fps": {
                "total_fps": len(records_59),
                "resolved_to_normal": fp_changed_to_normal,
                "still_defect": fp_still_defect
            },
            "summary_gts": {
                "total_gts": len(gt_details),
                "preserved_as_defect": gt_preserved_as_defect,
                "suppressed_to_normal": gt_suppressed_to_normal
            },
            "fp_details": fp_details,
            "gt_details": gt_details
        },
        "task_c_crack_override": {
            "fp_analysis": override_fp_analysis,
            "crack_gt_analysis": override_crack_gt_analysis
        },
        "task_d_controlled_combinations": all_configs_results
    }

    out_file = os.path.join(BASE_DIR, "data", "final_verification_cycle_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Đã lưu kết quả toàn diện vào: {out_file}")

if __name__ == "__main__":
    main()
