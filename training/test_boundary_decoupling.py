import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer, raw_bbox_to_canvas, canvas_bbox_to_raw
from v3.alignment.coarse_aligner import CoarseAffineAligner
from v3.proposal.energy_field import UnifiedAnomalyField

def compute_metrics(b_raw, g_raw):
    ix1 = max(b_raw[0], g_raw[0])
    iy1 = max(b_raw[1], g_raw[1])
    ix2 = min(b_raw[0] + b_raw[2], g_raw[0] + g_raw[2])
    iy2 = min(b_raw[1] + b_raw[3], g_raw[1] + g_raw[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    union = b_raw[2] * b_raw[3] + g_raw[2] * g_raw[3] - inter
    iou = inter / union if union > 0 else 0.0
    iog = inter / (g_raw[2] * g_raw[3]) if (g_raw[2] * g_raw[3]) > 0 else 0.0
    return iou, iog

def test_decoupling():
    norm = CanvasNormalizer()
    al = CoarseAffineAligner()
    ef = UnifiedAnomalyField()

    with open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json", "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {x["item_id"]: x for x in gt_list}

    target_ids = ["B1_01_front_chip_00", "B1_03_left_chip_01", "B10_01_front_chip_01"]

    for cid in target_ids:
        gt_info = gt_map[cid]
        prof_file = f"{gt_info['vase_id']}_{gt_info['view_name']}_profile.pt"
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_file}"
        img_path = gt_info["image_path"]

        ret_bgr, ret_mask, t_info, _ = norm.normalize(img_path)
        prof = torch.load(prof_path, map_location="cpu", weights_only=False)
        ref_w, ref_m_w, common_m, _ = al.align(prof["reference_bgr"], prof["fg_mask"], ret_bgr, ret_mask)
        a_field, comp, _ = ef.compute(ret_bgr, ref_w, common_m)

        g_raw = gt_info["bbox_xywh"]
        g_canv = raw_bbox_to_canvas(g_raw, t_info)

        print(f"\n==================== {cid} ====================")
        print(f"GT Raw: {g_raw} | GT Canvas: {g_canv}")

        # Compute distance transform from edge of common_mask
        dt = cv2.distanceTransform((common_m > 0).astype(np.uint8), cv2.DIST_L2, 3)

        for depth_cut in [1.5, 2.0, 2.5]:
            # Binary anomaly where depth > depth_cut (decoupling the outer 1-2px perimeter wire)
            abin = ((a_field > 1.0) & (dt > depth_cut)).astype(np.uint8) * 255
            # Morph close 3x3
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            abin_c = cv2.morphologyEx(abin, cv2.MORPH_CLOSE, kernel)

            n, lbl, st, cent = cv2.connectedComponentsWithStats(abin_c, connectivity=8)

            best_iou = 0.0
            best_iog = 0.0
            best_cand = None

            for i in range(1, n):
                bx = int(st[i, cv2.CC_STAT_LEFT])
                by = int(st[i, cv2.CC_STAT_TOP])
                bw = int(st[i, cv2.CC_STAT_WIDTH])
                bh = int(st[i, cv2.CC_STAT_HEIGHT])
                area = int(st[i, cv2.CC_STAT_AREA])

                if area < 4:
                    continue

                # Expand box by ceil(depth_cut) to restore original perimeter coverage
                exp = int(np.ceil(depth_cut))
                bx_e = max(0, bx - exp)
                by_e = max(0, by - exp)
                bw_e = min(1024 - bx_e, bw + 2 * exp)
                bh_e = min(1024 - by_e, bh + 2 * exp)

                b_raw = canvas_bbox_to_raw([bx_e, by_e, bw_e, bh_e], t_info)
                iou, iog = compute_metrics(b_raw, g_raw)

                if iou > best_iou:
                    best_iou = iou
                    best_iog = iog
                    best_cand = {
                        "bbox_raw": b_raw,
                        "area_px": area,
                        "dims": (bw_e, bh_e)
                    }

            print(f"Depth Cut: {depth_cut:.1f}px -> Max Cand Height in Image: {max(st[1:, cv2.CC_STAT_HEIGHT]) if n>1 else 0}")
            if best_cand:
                print(f"  Best IoU: {best_iou:.4f} | IoG: {best_iog:.4f} | Raw: {best_cand['bbox_raw']} | Canvas Dims: {best_cand['dims']}")
            else:
                print("  No candidate found!")

if __name__ == "__main__":
    test_decoupling()
