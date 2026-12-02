import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer, raw_bbox_to_canvas
from v3.alignment.coarse_aligner import CoarseAffineAligner
from v3.proposal.energy_field import UnifiedAnomalyField

def debug_chips():
    norm = CanvasNormalizer()
    al = CoarseAffineAligner()
    ef = UnifiedAnomalyField()

    with open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json", "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {x["item_id"]: x for x in gt_list}

    for cid in ["B1_01_front_chip_00", "B1_03_left_chip_01", "B10_01_front_chip_01"]:
        gt_info = gt_map[cid]
        prof_file = f"{gt_info['vase_id']}_{gt_info['view_name']}_profile.pt"
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_file}"
        img_path = gt_info["image_path"]

        ret_bgr, ret_mask, t_info, _ = norm.normalize(img_path)
        prof = torch.load(prof_path, map_location="cpu", weights_only=False)
        ref_w, ref_m_w, common_m, _ = al.align(prof["reference_bgr"], prof["fg_mask"], ret_bgr, ret_mask)
        a_field, comp, _ = ef.compute(ret_bgr, ref_w, common_m)

        c_box = raw_bbox_to_canvas(gt_info["bbox_xywh"], t_info)
        x, y, w, h = c_box

        print(f"\n==================== {cid} ====================")
        print(f"Canvas GT BBox: {c_box}")
        roi_ret = ret_mask[y:y+h, x:x+w]
        roi_ref = ref_m_w[y:y+h, x:x+w]
        roi_a = a_field[y:y+h, x:x+w]

        missing_mat = (roi_ref > 0) & (roi_ret == 0)
        retained = (roi_ref > 0) & (roi_ret > 0)

        print(f"Total GT box pixels: {w*h}")
        print(f"Ref pixels: {np.sum(roi_ref > 0)} | Ret pixels: {np.sum(roi_ret > 0)}")
        print(f"Missing material pixels (Ref > 0 and Ret == 0): {np.sum(missing_mat)}")
        print(f"Common surface pixels (Ref > 0 and Ret > 0): {np.sum(retained)}")
        print(f"A_field max in GT box: {np.max(roi_a):.2f}, mean: {np.mean(roi_a):.2f}")
        print(f"Pixels in GT with A > 1.0: {np.sum(roi_a > 1.0)}")

if __name__ == "__main__":
    debug_chips()
