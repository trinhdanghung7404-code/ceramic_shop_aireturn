import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer, raw_bbox_to_canvas, canvas_bbox_to_raw
from v3.alignment.coarse_aligner import CoarseAffineAligner
from v3.proposal.energy_field import UnifiedAnomalyField

def audit_chip_loss():
    norm = CanvasNormalizer()
    al = CoarseAffineAligner()
    ef = UnifiedAnomalyField()

    with open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json", "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {x["item_id"]: x for x in gt_list}

    target_ids = ["B1_01_front_chip_00", "B1_03_left_chip_01"]

    for cid in target_ids:
        gt_info = gt_map[cid]
        prof_file = f"{gt_info['vase_id']}_{gt_info['view_name']}_profile.pt"
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_file}"
        img_path = gt_info["image_path"]

        ret_bgr, ret_mask, t_info, raw_bgr = norm.normalize(img_path)
        prof = torch.load(prof_path, map_location="cpu", weights_only=False)
        ref_w, ref_m_w, common_m, _ = al.align(prof["reference_bgr"], prof["fg_mask"], ret_bgr, ret_mask)
        a_field, comp, _ = ef.compute(ret_bgr, ref_w, common_m)

        g_raw = gt_info["bbox_xywh"]
        g_canv = raw_bbox_to_canvas(g_raw, t_info)
        gx, gy, gw, gh = g_canv

        print(f"\n==================== AUDIT: {cid} ====================")
        print(f"GT Canvas Box: {g_canv} (Width: {gw}, Height: {gh}, Total Area: {gw*gh} px)")

        roi_ref = ref_m_w[gy:gy+gh, gx:gx+gw]
        roi_ret = ret_mask[gy:gy+gh, gx:gx+gw]
        roi_cm = common_m[gy:gy+gh, gx:gx+gw]
        roi_a = a_field[gy:gy+gh, gx:gx+gw]

        # Geometric breakdown of GT box
        missing_silhouette = (roi_ref > 0) & (roi_ret == 0)
        retained_ceramic = (roi_ref > 0) & (roi_ret > 0)
        outside_both = (roi_ref == 0) & (roi_ret == 0)

        dt = cv2.distanceTransform((common_m > 0).astype(np.uint8), cv2.DIST_L2, 3)
        roi_dt = dt[gy:gy+gh, gx:gx+gw]

        dt_le_2 = (roi_dt <= 2.0) & (roi_cm > 0)
        dt_gt_2 = (roi_dt > 2.0) & (roi_cm > 0)

        print(f"1. GT Box Composition:")
        print(f"   - Missing silhouette (Ref=Vase, Ret=Background): {np.sum(missing_silhouette)} px ({np.sum(missing_silhouette)/(gw*gh)*100:.1f}%)")
        print(f"   - Retained ceramic surface (Inside both):        {np.sum(retained_ceramic)} px ({np.sum(retained_ceramic)/(gw*gh)*100:.1f}%)")
        print(f"   - Background (Outside both):                    {np.sum(outside_both)} px ({np.sum(outside_both)/(gw*gh)*100:.1f}%)")

        print(f"2. Retained Ceramic Surface Breakdown:")
        print(f"   - Decoupled boundary strip (depth <= 2.0px):     {np.sum(dt_le_2)} px ({np.sum(dt_le_2)/(gw*gh)*100:.1f}%)")
        print(f"   - Core interior defect region (depth > 2.0px):  {np.sum(dt_gt_2)} px ({np.sum(dt_gt_2)/(gw*gh)*100:.1f}%)")
        print(f"   - Core interior pixels with A > 1.0:            {np.sum(dt_gt_2 & (roi_a > 1.0))} px")
        print(f"   - Core interior max A_energy:                   {np.max(roi_a[dt_gt_2]):.2f}" if np.sum(dt_gt_2)>0 else "N/A")

if __name__ == "__main__":
    audit_chip_loss()
