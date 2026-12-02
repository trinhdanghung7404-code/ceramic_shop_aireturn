import sys, json, torch, cv2, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B
from v3.proposal.quota_manager import NestedQuotaManager, compute_iou_bbox

def test_b14():
    p = ReferencePipelineV3B()

    # Define the general cascading allocate
    def cascading_allocate(self, raw_proposals, ref_mask):
        ref_ys = np.where(ref_mask > 0)[0]
        y_min_vase = int(ref_ys[0]) if len(ref_ys) > 0 else 0
        y_max_vase = int(ref_ys[-1]) if len(ref_ys) > 0 else ref_mask.shape[0] - 1

        tier1_candidates = []
        tier2_candidates = []

        for cand in raw_proposals:
            inward_def = cand.get("signed_inward_deficit_px", 0.0)
            groove_len = cand.get("groove_length_px", 0)
            max_dl_dep = cand.get("max_dL_depression", 0.0)
            max_de = cand.get("max_dE", 0.0)
            mean_ref_sobel = cand.get("mean_ref_sobel", 0.0)

            ref_context_pass = (mean_ref_sobel < self.ref_context_sobel_thresh)

            is_morphology = False
            if inward_def >= 3.0:
                is_morphology = True
            elif (groove_len >= 15 and max_dl_dep >= 60.0):
                is_morphology = True
            elif (max_de >= 25.0 and ref_context_pass):
                is_morphology = True

            if is_morphology:
                cand["tier"] = "TIER_1"
                cand["tier1_score"] = self.score_tier1_rank(cand)
                tier1_candidates.append(cand)
            else:
                cand["tier"] = "TIER_2"
                cand["zone"] = self.determine_zone(cand["bbox_canvas"], y_min_vase, y_max_vase)
                tier2_candidates.append(cand)

        # 1. Tier 1 Allocation (Top 35)
        tier1_candidates.sort(key=lambda c: c["tier1_score"], reverse=True)
        primary_tier1 = tier1_candidates[:self.max_tier1]
        overflow_tier1 = tier1_candidates[self.max_tier1:]

        for c in overflow_tier1:
            c["tier_flag"] = "TIER1_OVERFLOW"
            c["zone"] = self.determine_zone(c["bbox_canvas"], y_min_vase, y_max_vase)

        # 2. Tier 2 Allocation: Pool residual Tier 2 candidates WITH Tier 1 overflow by zone
        combined_tier2 = tier2_candidates + overflow_tier1

        rim_cands = [c for c in combined_tier2 if c["zone"] == "Rim"]
        body_cands = [c for c in combined_tier2 if c["zone"] == "Body"]
        base_cands = [c for c in combined_tier2 if c["zone"] == "Base"]

        # Rank by energy A_total within each zone
        rim_cands.sort(key=lambda c: c["A_total"], reverse=True)
        body_cands.sort(key=lambda c: c["A_total"], reverse=True)
        base_cands.sort(key=lambda c: c["A_total"], reverse=True)

        primary_rim = rim_cands[:self.quota_rim]
        primary_body = body_cands[:self.quota_body]
        primary_base = base_cands[:self.quota_base]

        residual_tier2 = (
            rim_cands[self.quota_rim:]
            + body_cands[self.quota_body:]
            + base_cands[self.quota_base:]
        )

        primary_proposals = primary_tier1 + primary_rim + primary_body + primary_base

        # Reserve Pool deduplication (IoU >= 0.30 against any Primary)
        reserve_pool = []
        for cand in residual_tier2:
            is_dup = False
            for pr in primary_proposals:
                if compute_iou_bbox(cand["bbox_canvas"], pr["bbox_canvas"]) >= self.reserve_iou_thresh:
                    is_dup = True
                    break
            if not is_dup:
                cand["score_recovery"] = self.score_recovery(cand)
                reserve_pool.append(cand)

        reserve_pool.sort(key=lambda c: c["score_recovery"], reverse=True)
        return primary_proposals, reserve_pool

    NestedQuotaManager.allocate = cascading_allocate

    res = p.inspect_return(
        r"E:\Ceramic_Defect_Benchmark\D1_Standard\B14_01_front_stain_00.png",
        r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B14_01_front_profile.pt"
    )

    pri = res["proposals"]["primary_proposals"]
    resv = res["proposals"]["reserve_pool"]
    print("New Primary Proposals Count:", len(pri))
    print("New Reserve Pool Count:", len(resv))

    gt = json.load(open(r"E:\Ceramic_Defect_Benchmark\ground_truth_D1.json"))
    gt_b14 = [x for x in gt if x["item_id"] == "B14_01_front_stain_00"][0]["bbox_xywh"]
    print("GT BBox:", gt_b14)

    matches = []
    for c in pri:
        bx = c["bbox_raw"]
        # IoU and distance
        ix1 = max(bx[0], gt_b14[0])
        iy1 = max(bx[1], gt_b14[1])
        ix2 = min(bx[0] + bx[2], gt_b14[0] + gt_b14[2])
        iy2 = min(bx[1] + bx[3], gt_b14[1] + gt_b14[3])
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih
        union = bx[2] * bx[3] + gt_b14[2] * gt_b14[3] - inter
        iou = inter / union if union > 0 else 0
        iog = inter / (gt_b14[2] * gt_b14[3]) if (gt_b14[2] * gt_b14[3]) > 0 else 0
        cx = bx[0] + bx[2] / 2.0
        cy = bx[1] + bx[3] / 2.0
        dist = np.sqrt((cx - (gt_b14[0] + gt_b14[2] / 2.0)) ** 2 + (cy - (gt_b14[1] + gt_b14[3] / 2.0)) ** 2)

        if iou > 0.10 or iog > 0.20 or dist < 40.0:
            matches.append((c, iou, iog, dist))

    print(f"Total Matches in Primary: {len(matches)}")
    for m, iou, iog, dist in matches:
        print(f"Cand {m['id']} | Tier: {m.get('tier')} | Flag: {m.get('tier_flag')} | Raw: {m['bbox_raw']} | IoU: {iou:.3f} | IoG: {iog:.3f} | Dist: {dist:.1f}px | A: {m.get('A_total')} | dE: {m.get('max_dE')}")

if __name__ == "__main__":
    test_b14()
