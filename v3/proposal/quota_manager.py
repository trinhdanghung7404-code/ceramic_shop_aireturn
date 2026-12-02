"""
Nested Quota Manager for V3 Architecture.
Enforces the 2-tier nested quota system:
  Tier 1: Morphology Priority Proposals (max 35) with Reference Context Gate.
  Tier 2: Zone-Allocated Residual Proposals (Rim <= 8, Body <= 12, Base <= 5, total <= 25).
  Primary Proposals total <= 60.
  Reserve Pool: IoU >= 0.30 deduplication, cluster grouping (d <= 30px), multi-condition recovery.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np


def compute_iou_bbox(box_a: List[int], box_b: List[int]) -> float:
    """
    Computes Intersection over Union (IoU) for two bboxes [x, y, w, h].
    """
    ax1, ay1, aw, ah = box_a
    ax2, ay2 = ax1 + aw, ay1 + ah

    bx1, by1, bw, bh = box_b
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = aw * ah
    area_b = bw * bh
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return float(inter_area / union_area)


class NestedQuotaManager:
    """
    2-Tier Nested Quota Manager with Spatial Continuity Clustering and Audit Reserve Pool.
    """

    def __init__(
        self,
        max_tier1: int = 35,
        quota_rim: int = 8,
        quota_body: int = 12,
        quota_base: int = 5,
        ref_context_sobel_thresh: float = 150.0,
        reserve_iou_thresh: float = 0.30,
        cluster_dist_thresh: float = 30.0
    ):
        self.max_tier1 = max_tier1
        self.quota_rim = quota_rim
        self.quota_body = quota_body
        self.quota_base = quota_base
        self.max_tier2 = quota_rim + quota_body + quota_base  # 25
        self.max_primary = self.max_tier1 + self.max_tier2     # 60
        self.ref_context_sobel_thresh = ref_context_sobel_thresh
        self.reserve_iou_thresh = reserve_iou_thresh
        self.cluster_dist_thresh = cluster_dist_thresh

    def determine_zone(
        self,
        bbox: List[int],
        y_min_vase: int,
        y_max_vase: int
    ) -> str:
        """
        Determines the physical zone (Rim, Body, Base) of a candidate.
        Uses maximal area overlap with edge-sensitive tie-breaking.
        """
        h_vase = max(1, y_max_vase - y_min_vase)
        y_rim_end = y_min_vase + 0.15 * h_vase
        y_base_start = y_min_vase + 0.85 * h_vase

        _, by, _, bh = bbox
        cand_y1 = by
        cand_y2 = by + bh

        # Overlap with Rim
        rim_overlap = max(0.0, min(cand_y2, y_rim_end) - max(cand_y1, float(y_min_vase)))
        # Overlap with Body
        body_overlap = max(0.0, min(cand_y2, y_base_start) - max(cand_y1, y_rim_end))
        # Overlap with Base
        base_overlap = max(0.0, min(cand_y2, float(y_max_vase)) - max(cand_y1, y_base_start))

        overlaps = {"Rim": rim_overlap, "Body": body_overlap, "Base": base_overlap}
        sorted_zones = sorted(overlaps.items(), key=lambda x: x[1], reverse=True)

        best_zone, best_val = sorted_zones[0]
        second_zone, second_val = sorted_zones[1]

        if best_val <= 0:
            # Fallback by centroid
            cy = by + bh / 2.0
            y_norm = (cy - y_min_vase) / h_vase
            if y_norm <= 0.15:
                return "Rim"
            elif y_norm >= 0.85:
                return "Base"
            return "Body"

        # Edge-sensitive tie breaker: if difference is < 10% of best
        if (best_val - second_val) / best_val < 0.10:
            pair = {best_zone, second_zone}
            if "Rim" in pair and "Body" in pair:
                return "Rim"
            if "Body" in pair and "Base" in pair:
                return "Base"

        return best_zone

    def score_tier1_rank(self, cand: Dict[str, Any]) -> float:
        """
        Morphology Severity Score for Tier-1 ranking:
        Score = 3.0 * (dx_inward / 5.0) + 2.0 * min(1.0, L_groove / 50.0) + 1.0 * min(1.0, dE / 30.0)
        """
        dx_inward = cand.get("signed_inward_deficit_px", 0.0)
        l_groove = cand.get("groove_length_px", 0)
        max_de = cand.get("max_dE", 0.0)

        score = (
            3.0 * (dx_inward / 5.0)
            + 2.0 * min(1.0, float(l_groove) / 50.0)
            + 1.0 * min(1.0, float(max_de) / 30.0)
        )
        return float(score)

    def score_recovery(self, cand: Dict[str, Any]) -> float:
        """
        Recovery Priority Score for Reserve Pool:
        Score = A_total + 3.0 * I(TIER1_OVERFLOW) + 2.0 * I(dx_inward >= 3.0) + 1.5 * I(L_groove >= 15)
        """
        a_total = cand.get("A_total", 0.0)
        is_tier1_overflow = 1.0 if cand.get("tier_flag") == "TIER1_OVERFLOW" else 0.0
        is_chip = 1.0 if cand.get("signed_inward_deficit_px", 0.0) >= 3.0 else 0.0
        is_crack = 1.0 if cand.get("groove_length_px", 0) >= 15 else 0.0

        score = a_total + 3.0 * is_tier1_overflow + 2.0 * is_chip + 1.5 * is_crack
        return float(score)

    def allocate(
        self,
        raw_proposals: List[Dict[str, Any]],
        ref_mask: np.ndarray
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Filters and allocates proposals into Primary (<= 60) and Reserve Pool.
        """
        # Determine product silhouette height range
        ref_ys = np.where(ref_mask > 0)[0]
        if len(ref_ys) > 0:
            y_min_vase = int(ref_ys[0])
            y_max_vase = int(ref_ys[-1])
        else:
            y_min_vase = 0
            y_max_vase = ref_mask.shape[0] - 1

        tier1_candidates = []
        tier2_candidates = []

        # 1. Tier 1 Morphology Classification with Reference Context Gate
        for cand in raw_proposals:
            inward_def = cand.get("signed_inward_deficit_px", 0.0)
            groove_len = cand.get("groove_length_px", 0)
            max_dl_dep = cand.get("max_dL_depression", 0.0)
            max_de = cand.get("max_dE", 0.0)
            mean_ref_sobel = cand.get("mean_ref_sobel", 0.0)

            # Reference Context Gate: Suppresses cobalt painting line misclassification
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

        # 2. Tier 1 Slot Allocation (Max 35) & Overflow handling
        tier1_candidates.sort(key=lambda c: c["tier1_score"], reverse=True)
        primary_tier1 = tier1_candidates[:self.max_tier1]
        overflow_tier1 = tier1_candidates[self.max_tier1:]

        for c in overflow_tier1:
            c["tier_flag"] = "TIER1_OVERFLOW"
            c["zone"] = self.determine_zone(c["bbox_canvas"], y_min_vase, y_max_vase)

        # 3. Tier 2 Zone Allocation (Rim <= 8, Body <= 12, Base <= 5)
        # Cascading quota: overflow Tier 1 candidates are pooled into their physical zones
        # and compete for residual Tier 2 slots strictly by energy A_total.
        combined_tier2 = tier2_candidates + overflow_tier1

        rim_cands = [c for c in combined_tier2 if c["zone"] == "Rim"]
        body_cands = [c for c in combined_tier2 if c["zone"] == "Body"]
        base_cands = [c for c in combined_tier2 if c["zone"] == "Base"]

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
        raw_reserve = residual_tier2

        # 4. Reserve Pool Deduplication (IoU >= 0.30 against any Primary)
        reserve_pool = []
        for cand in raw_reserve:
            is_dup = False
            for p in primary_proposals:
                if compute_iou_bbox(cand["bbox_canvas"], p["bbox_canvas"]) >= self.reserve_iou_thresh:
                    is_dup = True
                    break
            if not is_dup:
                cand["score_recovery"] = self.score_recovery(cand)
                reserve_pool.append(cand)

        # Sort Reserve Pool by recovery priority
        reserve_pool.sort(key=lambda c: c["score_recovery"], reverse=True)

        return primary_proposals, reserve_pool

    def check_recovery_trigger(
        self,
        primary_proposals: List[Dict[str, Any]],
        reserve_pool: List[Dict[str, Any]],
        alignment_status: str,
        a_field_max: float
    ) -> Tuple[bool, str]:
        """
        Evaluates the 3 multi-condition recovery trigger criteria.
        """
        if len(reserve_pool) == 0:
            return False, "NO_RESERVE_CANDIDATES"

        # Condition 1: Primary empty but interior drift warning or high field energy
        if len(primary_proposals) == 0:
            if alignment_status == "ALIGNMENT_INTERIOR_DRIFT" or a_field_max >= 0.80:
                return True, "TRIGGER_COND_1_EMPTY_PRIMARY_WITH_WARNING_OR_HIGH_ENERGY"

        # Condition 2: Primary has defects, but reserve has high-energy or TIER1_OVERFLOW or large chip
        has_high_energy = any(c.get("A_total", 0.0) >= 1.50 for c in reserve_pool)
        has_t1_overflow = any(c.get("tier_flag") == "TIER1_OVERFLOW" for c in reserve_pool)
        has_large_inward = any(c.get("signed_inward_deficit_px", 0.0) >= 4.0 for c in reserve_pool)

        if has_high_energy or has_t1_overflow or has_large_inward:
            return True, "TRIGGER_COND_2_HIGH_VALUE_RESERVE_DETECTED"

        # Condition 3: Spatial continuity clustering with existing Primary
        for p in primary_proposals:
            px, py = p["centroid"]
            for r in reserve_pool:
                rx, ry = r["centroid"]
                dist = np.sqrt((px - rx) ** 2 + (py - ry) ** 2)
                if dist <= self.cluster_dist_thresh:
                    return True, "TRIGGER_COND_3_SPATIAL_CLUSTER_EXTENSION"

        return False, "NO_TRIGGER"

    def get_recovery_proposals(
        self,
        reserve_pool: List[Dict[str, Any]],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieves Top-K recovery proposals ranked by Score_recovery.
        """
        sorted_reserve = sorted(reserve_pool, key=lambda c: c.get("score_recovery", 0.0), reverse=True)
        return sorted_reserve[:top_k]
