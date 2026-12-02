"""
Chip Analysis Branch for V3 Ceramic Inspection System.
Evaluates physical material loss, indentation deficit, edge tangent fracture,
surface roughness, and specular gloss loss.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.3.B.
"""

from typing import Dict, Any, List, Tuple
import cv2
import numpy as np


class ChipExpert:
    """
    Expert branch for physical chip / material loss detection.
    Analyzes silhouette deficit, boundary tangent discontinuity,
    ceramic body roughness (Laplacian variance), and specular loss.
    """

    def __init__(
        self,
        nu1: float = 0.40,
        nu2: float = 0.30,
        nu3: float = 0.15,
        nu4: float = 0.15,
        tau_deficit: float = 3.0,
        tau_tangent_deg: float = 45.0,
        laplacian_var_thresh: float = 100.0,
        laplacian_scale: float = 30.0,
        specular_p95_thresh: float = 50.0
    ):
        self.nu1 = nu1
        self.nu2 = nu2
        self.nu3 = nu3
        self.nu4 = nu4
        self.tau_deficit = tau_deficit
        self.tau_tangent_deg = tau_tangent_deg
        self.laplacian_var_thresh = laplacian_var_thresh
        self.laplacian_scale = laplacian_scale
        self.specular_p95_thresh = specular_p95_thresh

    def compute_s_deficit(self, inward_deficit_px: float) -> float:
        """
        s_deficit = 1 / (1 + exp(-(inward_deficit - 3.0) / 1.0))
        """
        val = (inward_deficit_px - self.tau_deficit) / 1.0
        return float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

    def compute_s_tangent(
        self,
        ret_mask: np.ndarray,
        ref_mask: np.ndarray,
        y_min: int,
        y_max: int,
        is_left_flank: bool
    ) -> float:
        """
        Measures max tangent angle discontinuity between return and ref contours
        in the height window [y_min - 10, y_max + 10].
        s_tangent = min(1.0, max_angle_diff / 45.0 deg)
        """
        h_canvas = ret_mask.shape[0]
        y1 = max(0, y_min - 10)
        y2 = min(h_canvas, y_max + 10)

        if y2 - y1 < 5:
            return 0.0

        ret_pts = []
        ref_pts = []

        for y in range(y1, y2):
            ret_row = np.where(ret_mask[y, :] > 0)[0]
            ref_row = np.where(ref_mask[y, :] > 0)[0]
            if len(ret_row) == 0 or len(ref_row) == 0:
                continue

            x_ret = ret_row[0] if is_left_flank else ret_row[-1]
            x_ref = ref_row[0] if is_left_flank else ref_row[-1]

            ret_pts.append((x_ret, y))
            ref_pts.append((x_ref, y))

        if len(ret_pts) < 5:
            return 0.0

        # Compute gradient dx/dy along contour
        max_angle_diff = 0.0
        for i in range(1, len(ret_pts) - 1):
            dx_ret = float(ret_pts[i+1][0] - ret_pts[i-1][0])
            dy_ret = float(ret_pts[i+1][1] - ret_pts[i-1][1])
            dx_ref = float(ref_pts[i+1][0] - ref_pts[i-1][0])
            dy_ref = float(ref_pts[i+1][1] - ref_pts[i-1][1])

            theta_ret = np.arctan2(dy_ret, dx_ret) * 180.0 / np.pi
            theta_ref = np.arctan2(dy_ref, dx_ref) * 180.0 / np.pi

            diff = abs(theta_ret - theta_ref)
            if diff > 180.0:
                diff = 360.0 - diff

            if diff > max_angle_diff:
                max_angle_diff = diff

        return float(min(1.0, max_angle_diff / self.tau_tangent_deg))

    def compute_s_rough(
        self,
        ret_gray_roi: np.ndarray,
        ref_gray_roi: np.ndarray,
        common_mask_roi: np.ndarray
    ) -> float:
        """
        s_rough = 1 / (1 + exp(-(Var(Delta Laplacian) - 100) / 30))
        Evaluated on core ROI (eroded 2px from outer border).
        """
        eroded_roi = cv2.erode(common_mask_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        valid_idx = np.where(eroded_roi > 0)

        if len(valid_idx[0]) < 10:
            return 0.0

        lap_ret = cv2.Laplacian(ret_gray_roi, cv2.CV_32F, ksize=3)
        lap_ref = cv2.Laplacian(ref_gray_roi, cv2.CV_32F, ksize=3)
        delta_lap = np.abs(lap_ret[valid_idx] - lap_ref[valid_idx])

        var_lap = float(np.var(delta_lap))
        val = (var_lap - self.laplacian_var_thresh) / self.laplacian_scale
        return float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

    def compute_s_specular(
        self,
        ret_gray_roi: np.ndarray,
        ref_gray_roi: np.ndarray,
        common_mask_roi: np.ndarray
    ) -> float:
        """
        s_specular = min(1.0, max(0, P95(ref) - P95(ret)) / 50.0)
        """
        valid_idx = np.where(common_mask_roi > 0)
        if len(valid_idx[0]) < 10:
            return 0.0

        vals_ret = ret_gray_roi[valid_idx]
        vals_ref = ref_gray_roi[valid_idx]

        p95_ret = float(np.percentile(vals_ret, 95))
        p95_ref = float(np.percentile(vals_ref, 95))

        spec_drop = max(0.0, p95_ref - p95_ret)
        return float(min(1.0, spec_drop / self.specular_p95_thresh))

    def evaluate(
        self,
        candidate: Dict[str, Any],
        canvas_bgr: np.ndarray,
        ref_canvas_bgr: np.ndarray,
        ret_mask: np.ndarray,
        ref_mask: np.ndarray,
        common_mask: np.ndarray,
        alignment_status: str = "ALIGNMENT_OPTIMAL"
    ) -> Dict[str, Any]:
        """
        Evaluates candidate for chip / material loss characteristics.
        """
        bx, by, bw, bh = candidate["bbox_canvas"]
        h_c, w_c = canvas_bgr.shape[:2]

        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w_c, bx + bw), min(h_c, by + bh)

        if x2 <= x1 or y2 <= y1:
            return {
                "expert": "CHIP",
                "score": 0.0,
                "evidence": {"error": "Invalid ROI bbox"}
            }

        # Retrieve signed inward deficit from candidate metadata
        inward_def = float(candidate.get("signed_inward_deficit_px", 0.0))

        # Check candidate position relative to vase center
        ref_ys = np.where(ref_mask[y1:y2, :] > 0)
        if len(ref_ys[1]) > 0:
            ref_mid_x = float(np.mean(ref_ys[1]))
        else:
            ref_mid_x = w_c / 2.0

        cx = bx + bw / 2.0
        is_left_flank = (cx < ref_mid_x)

        # 1. Deficit Score
        s_deficit = self.compute_s_deficit(inward_def)

        # 2. Tangent Discontinuity Score
        s_tangent = self.compute_s_tangent(ret_mask, ref_mask, y1, y2, is_left_flank)

        # ROI gray images
        roi_ret_gray = cv2.cvtColor(canvas_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        roi_ref_gray = cv2.cvtColor(ref_canvas_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        roi_common_mask = common_mask[y1:y2, x1:x2]

        # 3. Roughness Score (Laplacian variance)
        s_rough = self.compute_s_rough(roi_ret_gray, roi_ref_gray, roi_common_mask)

        # 4. Specular Drop Score
        s_specular = self.compute_s_specular(roi_ret_gray, roi_ref_gray, roi_common_mask)

        # Check if candidate is on border or body surface
        dt = cv2.distanceTransform((common_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
        roi_dt = dt[y1:y2, x1:x2]
        min_depth_to_border = float(np.min(roi_dt)) if roi_dt.size > 0 else 999.0
        is_border_candidate = (min_depth_to_border <= 8.0 or inward_def >= 2.0)

        if is_border_candidate:
            raw_score = (
                self.nu1 * s_deficit
                + self.nu2 * s_tangent
                + self.nu3 * s_rough
                + self.nu4 * s_specular
            )
            candidate_type = "BOUNDARY_CHIP"
        else:
            w_surface = self.nu3 + self.nu4
            raw_score = (self.nu3 / w_surface) * s_rough + (self.nu4 / w_surface) * s_specular
            candidate_type = "SURFACE_BODY_CHIP"

        # DEGRADED Alignment Fail-Safe: Chip deficit can be modulated if silhouette failed
        if alignment_status == "ALIGNMENT_DEGRADED" and inward_def < 3.0:
            raw_score *= 0.85

        final_score = float(np.clip(raw_score, 0.0, 1.0))

        return {
            "expert": "CHIP",
            "score": round(final_score, 4),
            "evidence": {
                "s_deficit": round(s_deficit, 4),
                "s_tangent": round(s_tangent, 4),
                "s_rough": round(s_rough, 4),
                "s_specular": round(s_specular, 4),
                "signed_inward_deficit_px": inward_def,
                "candidate_type": candidate_type,
                "is_border_candidate": is_border_candidate,
                "min_depth_to_border_px": round(min_depth_to_border, 1)
            }
        }
