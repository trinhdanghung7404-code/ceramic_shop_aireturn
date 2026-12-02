"""
Stain Analysis Branch for V3 Ceramic Inspection System.
Evaluates CIE Lab chromatic shift, connected color blob fill,
and Morphological Flatness Gate (S_flat) to protect dark flat stains
while preventing sharp groove cracks from being misclassified as stains.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.3.C.
"""

from typing import Dict, Any, List, Tuple
import cv2
import numpy as np


class StainExpert:
    """
    Expert branch for chemical, food, or surface contamination/stain detection.
    Analyzes chromatic divergence in CIE Lab (a*, b*), connected blob density,
    and applies a morphological flatness gate based on the absence of crack grooves.
    """

    def __init__(
        self,
        omega1: float = 0.70,
        omega2: float = 0.30,
        tau_chroma_mid: float = 15.0,
        chroma_scale: float = 5.0,
        blob_chroma_thresh: float = 10.0
    ):
        self.omega1 = omega1
        self.omega2 = omega2
        self.tau_chroma_mid = tau_chroma_mid
        self.chroma_scale = chroma_scale
        self.blob_chroma_thresh = blob_chroma_thresh

    def compute_s_chroma(self, max_delta_e_chroma: float) -> float:
        """
        s_chroma = 1 / (1 + exp(-(Delta_E_chroma - 15.0) / 5.0))
        """
        val = (max_delta_e_chroma - self.tau_chroma_mid) / self.chroma_scale
        return float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

    def compute_s_fill(
        self,
        delta_e_chroma_roi: np.ndarray,
        valid_mask_roi: np.ndarray
    ) -> Tuple[float, int, int]:
        """
        Computes blob fill ratio: Area(ColorBlob) / BBoxArea.
        ColorBlob is the largest connected component of pixels where Delta_E_chroma >= blob_chroma_thresh.
        """
        h, w = delta_e_chroma_roi.shape[:2]
        bbox_area = max(1, h * w)

        chroma_bin = ((delta_e_chroma_roi >= self.blob_chroma_thresh) & (valid_mask_roi > 0)).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(chroma_bin, connectivity=8)

        if num_labels <= 1:
            return 0.0, 0, bbox_area

        # Find largest connected component (excluding background 0)
        max_blob_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
        s_fill = float(min(1.0, float(max_blob_area) / float(bbox_area)))
        return s_fill, max_blob_area, bbox_area

    def compute_s_flat(
        self,
        groove_len: int,
        skeleton_ratio: float
    ) -> Tuple[float, float, float]:
        """
        Morphological Flatness Gate:
        S_flat = 1.0 - min(1.0, Psi(L_groove) * Omega(skeleton_ratio))

        Protects dark flat stains (S_flat ~ 1.0) while extinguishing sharp crack grooves (S_flat -> 0.0).
        """
        # Psi: groove continuity score
        psi = float(min(1.0, float(groove_len) / 50.0))

        # Omega: skeleton elongation ratio score
        val = skeleton_ratio - 4.0
        omega = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

        s_flat = float(np.clip(1.0 - min(1.0, psi * omega), 0.0, 1.0))
        return s_flat, psi, omega

    def evaluate(
        self,
        candidate: Dict[str, Any],
        ret_lab: np.ndarray,
        ref_lab: np.ndarray,
        common_mask: np.ndarray,
        alignment_status: str = "ALIGNMENT_OPTIMAL"
    ) -> Dict[str, Any]:
        """
        Evaluates candidate for stain characteristics.
        """
        bx, by, bw, bh = candidate["bbox_canvas"]
        h_c, w_c = ret_lab.shape[:2]

        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w_c, bx + bw), min(h_c, by + bh)

        if x2 <= x1 or y2 <= y1:
            return {
                "expert": "STAIN",
                "score": 0.0,
                "evidence": {"error": "Invalid ROI bbox"}
            }

        # 1. Chromatic difference in CIE Lab (a*, b*)
        roi_ret = ret_lab[y1:y2, x1:x2]
        roi_ref = ref_lab[y1:y2, x1:x2]
        roi_mask = common_mask[y1:y2, x1:x2]

        da = roi_ret[:, :, 1] - roi_ref[:, :, 1]
        db = roi_ret[:, :, 2] - roi_ref[:, :, 2]
        delta_e_chroma = np.sqrt(da * da + db * db)
        delta_e_chroma[roi_mask == 0] = 0.0

        max_de_chroma = float(np.max(delta_e_chroma)) if delta_e_chroma.size > 0 else 0.0
        mean_de_chroma = float(np.mean(delta_e_chroma[roi_mask > 0])) if np.sum(roi_mask > 0) > 0 else 0.0

        # Fallback to candidate Delta E if chromatic difference is high in candidate metadata
        cand_de = float(candidate.get("mean_delta_E", 0.0))
        eval_chroma = max(max_de_chroma, cand_de)

        s_chroma = self.compute_s_chroma(eval_chroma)

        # 2. Blob fill ratio
        s_fill, blob_area, bbox_area = self.compute_s_fill(delta_e_chroma, roi_mask)

        # 3. Morphological Flatness Gate
        groove_len = int(candidate.get("groove_length_px", 0))
        skeleton_ratio = float(candidate.get("skeleton_ratio", 0.0))
        s_flat, psi, omega = self.compute_s_flat(groove_len, skeleton_ratio)

        # 4. Weighted combination
        raw_score = (self.omega1 * s_chroma + self.omega2 * s_fill) * s_flat

        # Minor penalty in degraded alignment if chromatic shift is low
        if alignment_status == "ALIGNMENT_DEGRADED" and eval_chroma < 20.0:
            raw_score *= 0.90

        final_score = float(np.clip(raw_score, 0.0, 1.0))

        return {
            "expert": "STAIN",
            "score": round(final_score, 4),
            "evidence": {
                "s_chroma": round(s_chroma, 4),
                "s_fill": round(s_fill, 4),
                "s_flat": round(s_flat, 4),
                "psi_groove": round(psi, 4),
                "omega_skeleton": round(omega, 4),
                "max_delta_e_chroma": round(max_de_chroma, 2),
                "mean_delta_e_chroma": round(mean_de_chroma, 2),
                "blob_area_px": blob_area,
                "bbox_area_px": bbox_area
            }
        }
