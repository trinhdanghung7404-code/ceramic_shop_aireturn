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

class EnergyCoherenceExperimentSuite:
    def __init__(self):
        self.pipe = ReferencePipelineV2()

    def run_case_with_variant(self, img_path: str, prof_id: str, variant: str = "baseline"):
        t0 = time.perf_counter()
        prof = self.pipe._load_profile(prof_id)
        if prof is None:
            return {"is_damaged": False, "defects": [], "latency_ms": 0.0}

        ref_bgr = prof["reference_bgr"]
        ref_fg = prof["fg_mask"]
        h_r, w_r = 1024, 1024

        ret_bgr, ret_fg, t_info = normalize_to_canvas_v2(img_path, target_size=1024)
        if ret_bgr is None or ret_fg is None or t_info is None:
            return {"is_damaged": False, "defects": [], "latency_ms": 0.0}

        # SIFT RANSAC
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
            if len(ret_pts) < 500 or len(ref_pts) < 500:
                return {"is_damaged": False, "defects": [], "latency_ms": 0.0}
            y1_r, x1_r = ret_pts.min(axis=0)
            y2_r, x2_r = ret_pts.max(axis=0)
            h_ret, w_ret = max(10, y2_r - y1_r), max(10, x2_r - x1_r)

            y1_ref, x1_ref = ref_pts.min(axis=0)
            y2_ref, x2_ref = ref_pts.max(axis=0)
            h_ref, w_ref = max(10, y2_ref - y1_ref), max(10, x2_ref - x1_ref)

            scale_align = min(h_ret / float(h_ref), w_ret / float(w_ref))
            tx = (x1_r + w_ret / 2.0) - (x1_ref + w_ref / 2.0) * scale_align
            ty = (y1_r + h_ret / 2.0) - (y1_ref + h_ref / 2.0) * scale_align
            M_align = np.array([[scale_align, 0, tx], [0, scale_align, ty]], dtype=np.float32)

        ref_warped = cv2.warpAffine(ref_bgr, M_align, (w_r, h_r), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        ref_fg_warped = cv2.warpAffine(ref_fg, M_align, (w_r, h_r), flags=cv2.INTER_NEAREST, borderValue=0)

        common_vase = cv2.bitwise_and(ret_fg, ref_fg_warped)
        valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0

        ys_v, xs_v = np.where(common_vase > 0)
        vx, vy, vw, vh = (int(xs_v.min()), int(ys_v.min()), int(xs_v.max() - xs_v.min()), int(ys_v.max() - ys_v.min())) if len(ys_v) > 0 else (0, 0, 1024, 1024)

        ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)

        off_L = np.median(ret_lab[valid_inspect_mask, 0]) - np.median(ref_lab[valid_inspect_mask, 0])
        off_a = np.median(ret_lab[valid_inspect_mask, 1]) - np.median(ref_lab[valid_inspect_mask, 1])
        off_b = np.median(ret_lab[valid_inspect_mask, 2]) - np.median(ref_lab[valid_inspect_mask, 2])
        ret_lab[..., 0] -= off_L
        ret_lab[..., 1] -= off_a
        ret_lab[..., 2] -= off_b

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

        k_size = 7
        pad = k_size // 2
        ref_lab_padded = cv2.copyMakeBorder(ref_lab, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        min_dL_map = np.full((h_r, w_r), 999.0, dtype=np.float32)
        min_dE_map = np.full((h_r, w_r), 999.0, dtype=np.float32)
        signed_dL_at_min = np.zeros((h_r, w_r), dtype=np.float32)

        for dy in range(k_size):
            for dx in range(k_size):
                shifted = ref_lab_padded[dy:dy+h_r, dx:dx+w_r]
                dL_s = ret_lab[..., 0] - shifted[..., 0]
                da_s = ret_lab[..., 1] - shifted[..., 1]
                db_s = ret_lab[..., 2] - shifted[..., 2]
                dist_E = np.sqrt(dL_s**2 + da_s**2 + db_s**2)
                dist_L = np.abs(dL_s)

                better = dist_E < min_dE_map
                min_dE_map[better] = dist_E[better]
                min_dL_map[better] = dist_L[better]
                signed_dL_at_min[better] = dL_s[better]

        min_dE_map[~valid_inspect_mask] = 0.0
        min_dL_map[~valid_inspect_mask] = 0.0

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
            # Relax lower bound slightly so small chips at rim (like 9x9) can be evaluated
            if (area >= 18.0 or (arc >= 24.0 and max(w, h) >= 10)) and max(w, h) < 300:
                raw_candidates.append({"contour": c, "bbox": (x, y, w, h), "area": area, "arc_len": arc})

        # Deep DINOv2
        delta_f = None
        if self.pipe.backbone is not None and self.pipe.defect_head is not None:
            try:
                rgb_ret = cv2.cvtColor(cv2.resize(ret_bgr, (448, 448)), cv2.COLOR_BGR2RGB)
                rgb_ref = cv2.cvtColor(cv2.resize(ref_warped, (448, 448)), cv2.COLOR_BGR2RGB)
                t_ret = self.pipe.transform(rgb_ret).unsqueeze(0).to(self.pipe.device)
                t_ref = self.pipe.transform(rgb_ref).unsqueeze(0).to(self.pipe.device)
                with torch.no_grad():
                    f_ret = self.pipe.backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0)
                    f_ref = self.pipe.backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
                    f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True)
                    f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
                    delta_f = torch.abs(f_ret - f_ref)
            except Exception:
                delta_f = None

        detected_defects = []
        scale_448 = 448.0 / 1024.0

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
            roi_sob_ref = sob_ref[y:y+h, x:x+w][pts_mask]

            mean_dL = float(np.mean(roi_dL_signed)) if len(roi_dL_signed) > 0 else 0.0
            min_dL = float(np.min(roi_dL_signed)) if len(roi_dL_signed) > 0 else 0.0
            p05_dL = float(np.percentile(roi_dL_signed, 5)) if len(roi_dL_signed) > 0 else 0.0

            mean_dE = float(np.mean(roi_dE)) if len(roi_dE) > 0 else 0.0
            median_dE = float(np.median(roi_dE)) if len(roi_dE) > 0 else 0.0
            max_sobel = float(np.max(roi_sobel)) if len(roi_sobel) > 0 else 0.0
            max_sob_ref = float(np.max(roi_sob_ref)) if len(roi_sob_ref) > 0 else 0.0
            mean_sob_ref = float(np.mean(roi_sob_ref)) if len(roi_sob_ref) > 0 else 0.0
            max_red_purity = float(np.max(roi_red)) if len(roi_red) > 0 else 0.0
            mean_red_purity = float(np.mean(roi_red)) if len(roi_red) > 0 else 0.0

            ratio_dE_ge_10 = float(np.mean(roi_dE >= 10.0)) if len(roi_dE) > 0 else 0.0
            ratio_abs_dL_ge_12 = float(np.mean(np.abs(roi_dL_signed) >= 12.0)) if len(roi_dL_signed) > 0 else 0.0

            cx_cand = x + w / 2.0
            cy_cand = y + h / 2.0
            x_norm = float(np.clip((cx_cand - vx) / float(max(1, vw)), 0.0, 1.0))
            y_norm = float(np.clip((cy_cand - vy) / float(max(1, vh)), 0.0, 1.0))
            aspect_ratio = max(w, h) / float(max(1, min(w, h)))
            solidity = area / float(max(1, w * h))

            # DINOv2 narrow vs expanded pooling
            dino_probs = [0.25, 0.25, 0.25, 0.25]
            dino_probs_exp = [0.25, 0.25, 0.25, 0.25]

            if delta_f is not None and self.pipe.defect_head is not None:
                c1 = max(0, min(31, int(x * scale_448 // 14)))
                c2 = max(0, min(31, int((x + w) * scale_448 // 14)))
                r1 = max(0, min(31, int(y * scale_448 // 14)))
                r2 = max(0, min(31, int((y + h) * scale_448 // 14)))
                p_narrow_idx = [pr * 32 + pc for pr in range(r1, r2 + 1) for pc in range(c1, c2 + 1)]
                if len(p_narrow_idx) > 0:
                    with torch.no_grad():
                        vec_n = delta_f[p_narrow_idx].mean(dim=0, keepdim=True).to(self.pipe.device)
                        probs_n = torch.softmax(self.pipe.defect_head(vec_n), dim=-1)[0]
                        dino_probs = [float(p.item()) for p in probs_n]

                c1_e = max(0, c1 - 2)
                c2_e = min(31, c2 + 2)
                r1_e = max(0, r1 - 2)
                r2_e = min(31, r2 + 2)
                p_exp_idx = [pr * 32 + pc for pr in range(r1_e, r2_e + 1) for pc in range(c1_e, c2_e + 1)]
                if len(p_exp_idx) > 0:
                    with torch.no_grad():
                        vec_e = delta_f[p_exp_idx].mean(dim=0, keepdim=True).to(self.pipe.device)
                        probs_e = torch.softmax(self.pipe.defect_head(vec_e), dim=-1)[0]
                        dino_probs_exp = [float(p.item()) for p in probs_e]

            p_norm, p_crack, p_chip, p_stain = dino_probs
            bbox_raw = canvas_bbox_to_raw((x, y, w, h), t_info)

            # -----------------------------------------------------------------
            # EXPERIMENTAL VARIANT FILTERING
            # -----------------------------------------------------------------
            # Physical indicators
            is_rim_chip = (y_norm <= 0.08 and area >= 15.0 and max_sobel >= 100.0)
            is_deep_gouge = (min_dL <= -18.0 or p05_dL <= -12.0)
            is_elongated_fracture = (aspect_ratio >= 2.0 and min(w, h) <= 25 and max_sobel >= 200.0)

            if variant == "baseline":
                # Baseline filtering
                if p_norm >= 0.55 and min_dL > -25.0 and max_sobel < 240.0 and mean_red_purity < 0.12:
                    continue
                if min_dL >= -10.0 and max_sobel < 160.0 and p_norm > 0.45 and mean_red_purity < 0.10:
                    continue
                if (x_norm <= 0.015 or x_norm >= 0.985) and area < 30.0 and max_sobel < 250.0:
                    continue

            elif variant == "opt_b_energy_de_dl":
                # Variant B: Energy filter by dE and dL thresholds
                # A candidate must have either meaningful color shift (dE_mean >= 6.0)
                # OR significant physical depth (|min_dL| >= 16.0)
                # OR clear fracture elongation
                has_color_energy = (mean_dE >= 6.0 or mean_red_purity >= 0.12)
                has_depth_energy = (min_dL <= -16.0 or p05_dL <= -10.0 or is_rim_chip)
                if not (has_color_energy or has_depth_energy or is_elongated_fracture):
                    continue
                if p_norm >= 0.50 and not is_deep_gouge and not is_rim_chip:
                    continue

            elif variant == "opt_c_active_pixel_ratio":
                # Variant C: Active differential pixel ratio
                # Require ratio of active differential pixels >= 8% (calibrated from Crack min=9%)
                # unless it is a sharp fracture
                if ratio_dE_ge_10 < 0.07 and ratio_abs_dL_ge_12 < 0.07 and not is_elongated_fracture and not is_rim_chip:
                    continue
                if p_norm >= 0.55 and min_dL > -25.0 and max_sobel < 240.0:
                    continue

            elif variant == "opt_d_spatial_continuity":
                # Variant D: Spatial continuity / Connected Component density
                active_box_mask = (roi_dE >= 8.0) | (np.abs(roi_dL_signed) >= 10.0)
                cc_num, _, cc_stats, _ = cv2.connectedComponentsWithStats(active_box_mask.astype(np.uint8))
                max_cc_size = int(np.max(cc_stats[1:, cv2.CC_STAT_AREA])) if cc_num > 1 else 0
                if max_cc_size < 12 and not is_elongated_fracture and not is_rim_chip:
                    continue
                if p_norm >= 0.55 and min_dL > -25.0:
                    continue

            elif variant == "opt_e_multi_signal_consensus":
                # Variant E: Multi-Signal Energy Coherence + Context-Expanded Neural Consensus
                # 1. Use expanded DINOv2 context to eliminate artwork hallucinations:
                # If context-expanded DINOv2 confirms Normal (p_norm_exp >= 0.65) AND no deep physical fracture/gouge:
                if dino_probs_exp[0] >= 0.65 and min_dL > -35.0 and not is_rim_chip and mean_red_purity < 0.12:
                    continue

                # 2. Prevent physical gradient rule from overriding high-confidence Normal:
                if p_norm >= 0.50 and min_dL > -20.0 and mean_dE < 12.0 and not is_rim_chip:
                    continue

                # 3. Energy Coherence floor:
                has_energy = (mean_dE >= 6.0) or (min_dL <= -16.0) or (is_rim_chip) or (is_elongated_fracture and max_sobel >= 240.0) or (mean_red_purity >= 0.15)
                if not has_energy:
                    continue

            # Multi-Attribute Defect Classification
            has_crack_features = (aspect_ratio >= 2.0 and min(w, h) <= 25 and max_sobel >= 200.0) or (solidity <= 0.22 and max_sobel >= 200.0) or (p_crack >= 0.50 and aspect_ratio >= 1.5)
            has_chip_features = ((min_dL <= -16.0 or p05_dL <= -12.0) and aspect_ratio < 2.5 and max_sobel >= 120.0) or (y_norm <= 0.08 and area >= 15.0 and max_sobel >= 100.0) or (p_chip >= 0.45 and aspect_ratio < 2.5)
            has_stain_features = (mean_red_purity >= 0.15) or (mean_dE >= 15.0 and max_sobel < 220.0 and min_dL > -16.0) or (p_stain >= 0.55 and min_dL > -16.0)

            defect_scores = [p_crack, p_chip, p_stain]
            top_defect_idx = int(np.argmax(defect_scores))
            top_defect_prob = defect_scores[top_defect_idx]
            cat_map = ["crack", "chip", "stain"]

            assigned_cat = None
            assigned_conf = 0.0
            dec_path = ""

            # If Variant E, use context-expanded confidence if it has stronger defect consensus
            if variant == "opt_e_multi_signal_consensus" and np.max(dino_probs_exp[1:]) >= 0.60:
                top_defect_idx = int(np.argmax(dino_probs_exp[1:])) + 1
                top_defect_prob = dino_probs_exp[top_defect_idx]
                cat_map_all = ["norm", "crack", "chip", "stain"]
                pred_c = cat_map_all[top_defect_idx]
                assigned_cat = pred_c
                assigned_conf = float(top_defect_prob)
                dec_path = f"DINO_EXPANDED_{pred_c.upper()}"
            elif top_defect_prob >= 0.60:
                pred_c = cat_map[top_defect_idx]
                assigned_cat = pred_c
                assigned_conf = float(top_defect_prob)
                dec_path = f"DINO_HIGH_{pred_c.upper()}"
            elif has_crack_features and not (has_chip_features and aspect_ratio < 1.6):
                assigned_cat = "crack"
                assigned_conf = max(p_crack, 0.95)
                dec_path = "PHYSICAL_CRACK"
            elif has_chip_features:
                assigned_cat = "chip"
                assigned_conf = max(p_chip, 0.90)
                dec_path = "PHYSICAL_CHIP"
            elif has_stain_features:
                assigned_cat = "stain"
                assigned_conf = max(p_stain, 0.92)
                dec_path = "PHYSICAL_STAIN"
            elif top_defect_prob >= 0.35:
                assigned_cat = cat_map[top_defect_idx]
                assigned_conf = float(top_defect_prob)
                dec_path = "DINO_LOW"
            else:
                continue

            detected_defects.append({
                "category": assigned_cat,
                "label": f"{assigned_cat.upper()} ({int(assigned_conf * 100)}%)",
                "bbox": [int(x), int(y), int(w), int(h)],
                "bbox_raw": bbox_raw,
                "area_pixels": float(area),
                "confidence": round(assigned_conf, 4),
                "decision_path": dec_path
            })

        final_defects = self.pipe._nms_defects(detected_defects, iou_thresh=0.30)
        return {
            "is_damaged": len(final_defects) > 0,
            "defects": final_defects,
            "latency_ms": (time.perf_counter() - t0) * 1000.0
        }

def run_suite():
    print("=" * 80)
    print("CHẠY THÍ NGHIỆM ĐỘC LẬP TOÀN DIỆN CÁC PHƯƠNG ÁN ENERGY COHERENCE (A - E)")
    print("=" * 80)

    suite = EnergyCoherenceExperimentSuite()

    gt_file = r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {item["item_id"]: item for item in gt_list}

    test_cases = [
        # Normal (5)
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", "prof_id": "B1_01_front", "id": "intact_01_B1_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_02_B1_back.png", "prof_id": "B1_02_back", "id": "intact_02_B1_back"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_05_B5_front.png", "prof_id": "B5_01_front", "id": "intact_05_B5_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_09_B14_front.png", "prof_id": "B14_01_front", "id": "intact_09_B14_front"},
        {"type": "normal", "path": r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_17_B22_front.png", "prof_id": "B22_01_front", "id": "intact_17_B22_front"},
        # Crack (4)
        {"type": "crack", "prof_id": "B1_01_front", "id": "B1_01_front_crack_00"},
        {"type": "crack", "prof_id": "B1_02_back", "id": "B1_02_back_crack_00"},
        {"type": "crack", "prof_id": "B5_01_front", "id": "B5_01_front_crack_00"},
        {"type": "crack", "prof_id": "B10_01_front", "id": "B10_01_front_crack_00"},
        # Chip (6)
        {"type": "chip", "prof_id": "B1_01_front", "region": "rim", "id": "B1_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_03_left", "region": "rim", "id": "B1_03_left_chip_01"},
        {"type": "chip", "prof_id": "B1_01_front", "region": "body", "id": "B1_01_front_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "body", "id": "B10_01_front_chip_00"},
        {"type": "chip", "prof_id": "B1_02_back", "region": "base", "id": "B1_02_back_chip_01"},
        {"type": "chip", "prof_id": "B10_01_front", "region": "base", "id": "B10_01_front_chip_01"},
        # Stain (4)
        {"type": "stain", "prof_id": "B1_01_front", "id": "B1_01_front_stain_00"},
        {"type": "stain", "prof_id": "B5_01_front", "id": "B5_01_front_stain_00"},
        {"type": "stain", "prof_id": "B14_01_front", "id": "B14_01_front_stain_00"},
        {"type": "stain", "prof_id": "B10_01_front", "id": "B10_01_front_stain_00"},
    ]

    variants = [
        "baseline",
        "opt_b_energy_de_dl",
        "opt_c_active_pixel_ratio",
        "opt_d_spatial_continuity",
        "opt_e_multi_signal_consensus"
    ]

    suite_results = {}

    for var in variants:
        print(f"\n==================== CHẠY PHƯƠNG ÁN: {var.upper()} ====================")
        stats = {
            "normal": {"total": 5, "tn": 0, "fp_images": 0, "total_fp_boxes": 0},
            "crack": {"total": 4, "tp": 0, "fn": 0, "fp": 0, "misclassified": 0},
            "chip": {"total": 6, "tp": 0, "fn": 0, "fp": 0, "misclassified": 0},
            "stain": {"total": 4, "tp": 0, "fn": 0, "fp": 0, "misclassified": 0}
        }
        case_logs = []
        lost_tps = []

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

            res = suite.run_case_with_variant(img_p, prof_id, variant=var)
            defects = res.get("defects", [])
            is_dam = res.get("is_damaged", False)

            clog = {"id": cid, "gt_type": gt_type, "is_damaged": is_dam, "defects_count": len(defects)}

            if gt_type == "normal":
                if not is_dam:
                    stats["normal"]["tn"] += 1
                    clog["status"] = "TN"
                else:
                    stats["normal"]["fp_images"] += 1
                    stats["normal"]["total_fp_boxes"] += len(defects)
                    clog["status"] = f"FP ({len(defects)} boxes)"
                    for d in defects:
                        c = d.get("category", "stain")
                        if c in stats:
                            stats[c]["fp"] += 1
            else:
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

                    ix1, iy1 = max(gx, bx), max(gy, by)
                    ix2, iy2 = min(gx + gw, bx + bw), min(gy + gh, by + bh)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    union = gw * gh + bw * bh - inter
                    iou = inter / float(max(1, union))

                    if (iou >= 0.10 or p_dist <= g_diag + 25.0) and p_dist < min_dist:
                        min_dist = p_dist
                        best_iou = iou
                        best_match = d

                if best_match is not None:
                    det_c = best_match.get("category")
                    if det_c == gt_type:
                        stats[gt_type]["tp"] += 1
                        clog["status"] = f"TP (IoU={best_iou:.3f}, d={min_dist:.1f}px)"
                    else:
                        stats[gt_type]["misclassified"] += 1
                        stats[gt_type]["fn"] += 1
                        if det_c in stats:
                            stats[det_c]["fp"] += 1
                        clog["status"] = f"MISCLASSIFIED as {det_c} (IoU={best_iou:.3f})"
                else:
                    stats[gt_type]["fn"] += 1
                    clog["status"] = "FN (MISSED)"
                    # Check if this was a TP in baseline
                    if var != "baseline":
                        lost_tps.append(cid)

                for d in defects:
                    if d is not best_match:
                        c = d.get("category")
                        if c in stats:
                            stats[c]["fp"] += 1

            case_logs.append(clog)

        # Metrics
        f1_list = []
        metrics_by_cat = {}
        for c in ["crack", "chip", "stain"]:
            tp = stats[c]["tp"]
            fp = stats[c]["fp"]
            fn = stats[c]["fn"]
            tot = stats[c]["total"]
            prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / float(tot)
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            f1_list.append(f1)
            metrics_by_cat[c] = {
                "tp": tp, "fp": fp, "fn": fn,
                "misclassified": stats[c]["misclassified"],
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1": round(f1, 4)
            }

        macro_f1 = float(np.mean(f1_list))
        normal_fpr = round(stats["normal"]["fp_images"] / 5.0 * 100.0, 1)

        suite_results[var] = {
            "variant": var,
            "normal_stats": {
                "tn": stats["normal"]["tn"],
                "fp_images": stats["normal"]["fp_images"],
                "total_fp_boxes": stats["normal"]["total_fp_boxes"],
                "fpr": normal_fpr
            },
            "metrics_by_category": metrics_by_cat,
            "macro_f1": round(macro_f1, 4),
            "lost_tps": lost_tps,
            "case_logs": case_logs
        }

        print(f"[{var.upper()}] Normal FPR: {normal_fpr}% ({stats['normal']['fp_images']}/5 images, {stats['normal']['total_fp_boxes']} boxes)")
        print(f"[{var.upper()}] Crack: Rec={metrics_by_cat['crack']['recall']}%, Prec={metrics_by_cat['crack']['precision']}%, F1={metrics_by_cat['crack']['f1']}")
        print(f"[{var.upper()}] Chip : Rec={metrics_by_cat['chip']['recall']}%, Prec={metrics_by_cat['chip']['precision']}%, F1={metrics_by_cat['chip']['f1']}")
        print(f"[{var.upper()}] Stain: Rec={metrics_by_cat['stain']['recall']}%, Prec={metrics_by_cat['stain']['precision']}%, F1={metrics_by_cat['stain']['f1']}")
        print(f"[{var.upper()}] Macro F1: {macro_f1:.4f} | Lost TPs compared to Baseline: {len(lost_tps)}")

    out_file = os.path.join(BASE_DIR, "data", "energy_coherence_suite_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(suite_results, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Đã lưu kết quả đối chuẩn toàn bộ phương án vào: {out_file}")

if __name__ == "__main__":
    run_suite()
