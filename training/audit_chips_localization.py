import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B

def audit_chips():
    pipeline = ReferencePipelineV3B()
    with open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json", "r", encoding="utf-8") as f:
        gt_list = json.load(f)
    gt_map = {x["item_id"]: x for x in gt_list}

    target_ids = ["B1_01_front_chip_00", "B1_03_left_chip_01", "B10_01_front_chip_01"]

    for cid in target_ids:
        gt_info = gt_map[cid]
        prof_file = f"{gt_info['vase_id']}_{gt_info['view_name']}_profile.pt"
        prof_path = f"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\data\\profiles\\{prof_file}"
        img_path = gt_info["image_path"]

        res = pipeline.inspect_return(img_path, prof_path)
        g_box = gt_info["bbox_xywh"]
        gt_area = g_box[2] * g_box[3]

        print(f"\n==================== {cid} ====================")
        print(f"GT BBox: {g_box} | GT Area: {gt_area} px")

        # Find overlapping candidates in Primary
        candidates = []
        for p in res["proposals"]["primary_proposals"]:
            bx = p["bbox_raw"]
            ax1, ay1, aw, ah = bx
            bx1, by1, bw, bh = g_box

            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax1 + aw, bx1 + bw)
            iy2 = min(ay1 + ah, by1 + bh)

            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            union = aw * ah + bw * bh - inter
            iou = inter / union if union > 0 else 0.0
            iog = inter / (bw * bh) if (bw * bh) > 0 else 0.0

            if inter > 0 or iog > 0.05:
                candidates.append({
                    "id": p["id"],
                    "tier": p.get("tier"),
                    "bbox_raw": bx,
                    "cand_area": aw * ah,
                    "inter": inter,
                    "union": union,
                    "iou": round(iou, 4),
                    "iog": round(iog, 4),
                    "A_total": p.get("A_total"),
                    "dx_inward": p.get("signed_inward_deficit_px")
                })

        # Sort by IoG descending then Cand Area
        candidates.sort(key=lambda x: (x["iog"], x["iou"]), reverse=True)
        print(f"Total overlapping Primary candidates: {len(candidates)}")
        for c in candidates[:5]:
            print(f"Cand {c['id']} | Tier: {c['tier']} | Raw: {c['bbox_raw']} | Area: {c['cand_area']} | IoU: {c['iou']} | IoG: {c['iog']} | dx: {c['dx_inward']} | A: {c['A_total']}")

if __name__ == "__main__":
    audit_chips()
