"""
Alignment Quality Gate and State Machine for V3 Architecture.
Calculates Boundary Hausdorff Distance, Global NCC, and Local GDC.
Defines strictly bounded state machine: OPTIMAL (PASS), INTERIOR_DRIFT (WARNING), DEGRADED (FAIL).
"""

from enum import Enum
from typing import Dict, Any, Tuple
import cv2
import numpy as np
from scipy.spatial.distance import directed_hausdorff


class AlignmentStatus(str, Enum):
    OPTIMAL = "ALIGNMENT_OPTIMAL"              # PASS: Standard 4-expert inspection
    INTERIOR_DRIFT = "ALIGNMENT_INTERIOR_DRIFT" # WARNING: Silhouette ok, artwork drift. Keep candidates, kappa_drift=0.85
    DEGRADED = "ALIGNMENT_DEGRADED"            # FAIL: Silhouette or global correlation failed. Fail-Safe candidate preservation


class AlignmentQualityAssessor:
    def __init__(
        self,
        tau_hausdorff: float = 15.0,
        tau_ncc: float = 0.70,
        tau_gdc: float = 0.65,
        edge_mag_thresh: float = 20.0,
        gdc_cos_thresh: float = 0.85
    ):
        self.tau_hausdorff = tau_hausdorff
        self.tau_ncc = tau_ncc
        self.tau_gdc = tau_gdc
        self.edge_mag_thresh = edge_mag_thresh
        self.gdc_cos_thresh = gdc_cos_thresh

    def compute_boundary_hausdorff(self, mask_ret: np.ndarray, mask_ref: np.ndarray) -> float:
        """
        Computes maximum bidirectional Hausdorff distance between outer silhouette contours.
        """
        cnts_ret, _ = cv2.findContours(mask_ret, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts_ref, _ = cv2.findContours(mask_ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not cnts_ret or not cnts_ref:
            return 999.0

        c_ret = max(cnts_ret, key=cv2.contourArea).squeeze()
        c_ref = max(cnts_ref, key=cv2.contourArea).squeeze()

        if c_ret.ndim != 2 or c_ref.ndim != 2 or len(c_ret) < 10 or len(c_ref) < 10:
            return 999.0

        # Subsample boundary points to optimize latency (every 5th point)
        pts_ret = c_ret[::5]
        pts_ref = c_ref[::5]

        d1 = directed_hausdorff(pts_ret, pts_ref)[0]
        d2 = directed_hausdorff(pts_ref, pts_ret)[0]
        return float(max(d1, d2))

    def compute_ncc(self, img_ret_gray: np.ndarray, img_ref_gray: np.ndarray, mask: np.ndarray) -> float:
        """
        Computes Normalized Cross-Correlation on the common foreground body mask.
        """
        valid_idx = np.where(mask > 0)
        if len(valid_idx[0]) < 500:
            return 0.0

        v_ret = img_ret_gray[valid_idx].astype(np.float64)
        v_ref = img_ref_gray[valid_idx].astype(np.float64)

        mean_ret = np.mean(v_ret)
        mean_ref = np.mean(v_ref)

        dev_ret = v_ret - mean_ret
        dev_ref = v_ref - mean_ref

        var_ret = np.sum(dev_ret ** 2)
        var_ref = np.sum(dev_ref ** 2)

        if var_ret < 1e-6 or var_ref < 1e-6:
            return 1.0 if np.allclose(v_ret, v_ref, atol=2.0) else 0.0

        ncc = np.sum(dev_ret * dev_ref) / np.sqrt(var_ret * var_ref)
        return float(np.clip(ncc, -1.0, 1.0))

    def compute_gdc(self, img_ret_gray: np.ndarray, img_ref_gray: np.ndarray, mask: np.ndarray) -> Tuple[float, int]:
        """
        Computes Gradient Directional Coherence on artwork edge pixels.
        Returns:
            gdc_score: Proportion of edge pixels where cos(theta_ret - theta_ref) >= 0.85
            edge_count: Total edge pixels evaluated
        """
        sobel_ret_x = cv2.Sobel(img_ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_ret_y = cv2.Sobel(img_ret_gray, cv2.CV_32F, 0, 1, ksize=3)

        sobel_ref_x = cv2.Sobel(img_ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_ref_y = cv2.Sobel(img_ref_gray, cv2.CV_32F, 0, 1, ksize=3)

        mag_ref = cv2.magnitude(sobel_ref_x, sobel_ref_y)
        mag_ret = cv2.magnitude(sobel_ret_x, sobel_ret_y)

        # Focus strictly on artwork edges inside the valid foreground
        edge_mask = (mag_ref >= self.edge_mag_thresh) & (mag_ret >= self.edge_mag_thresh) & (mask > 0)
        edge_count = int(np.sum(edge_mask))

        if edge_count < 100:
            # Low texture / plain white glaze has naturally high coherence
            return 1.0, edge_count

        dot = sobel_ret_x[edge_mask] * sobel_ref_x[edge_mask] + sobel_ret_y[edge_mask] * sobel_ref_y[edge_mask]
        norm_prod = mag_ret[edge_mask] * mag_ref[edge_mask] + 1e-6
        cos_diff = dot / norm_prod

        coherent_count = np.sum(cos_diff >= self.gdc_cos_thresh)
        gdc = float(coherent_count / float(edge_count))
        return gdc, edge_count

    def evaluate(
        self,
        ret_bgr: np.ndarray,
        ret_mask: np.ndarray,
        ref_warped_bgr: np.ndarray,
        ref_warped_mask: np.ndarray,
        common_mask: np.ndarray
    ) -> Dict[str, Any]:
        """
        Evaluates the alignment quality across silhouette, global photometric, and local artwork.

        Guarantees:
        - Low GDC triggers WARNING only, never FAIL.
        - Low GDC does NOT drop candidates and does NOT disable the Crack branch.
        - FAIL (DEGRADED) is only triggered if silhouette (Hausdorff) or global correlation (NCC) fails.
        """
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_warped_bgr, cv2.COLOR_BGR2GRAY)

        h_dist = self.compute_boundary_hausdorff(ret_mask, ref_warped_mask)
        ncc = self.compute_ncc(ret_gray, ref_gray, common_mask)
        gdc, edge_count = self.compute_gdc(ret_gray, ref_gray, common_mask)

        # State Decision
        is_silhouette_pass = (h_dist <= self.tau_hausdorff)
        is_ncc_pass = (ncc >= self.tau_ncc)
        is_gdc_pass = (gdc >= self.tau_gdc)

        if not is_silhouette_pass or not is_ncc_pass:
            status = AlignmentStatus.DEGRADED
            fail_safe_active = True
            kappa_drift = 0.70
            action_desc = "FAIL: Silhouette or global photometric correlation failed. Fail-Safe activated (Preserve 100% candidates)."
        elif not is_gdc_pass:
            # Silhouette and NCC passed, but artwork gradient coherence is below threshold
            status = AlignmentStatus.INTERIOR_DRIFT
            fail_safe_active = False
            kappa_drift = 0.85
            action_desc = "WARNING: Local artwork gradient drift detected. Maintain 100% candidates; apply kappa_drift=0.85 to Crack confidence."
        else:
            status = AlignmentStatus.OPTIMAL
            fail_safe_active = False
            kappa_drift = 1.0
            action_desc = "PASS: Alignment optimal across silhouette, photometric, and gradient coherence."

        return {
            "status": status.value,
            "status_code": status.name,
            "metrics": {
                "hausdorff_dist_px": round(h_dist, 2),
                "ncc": round(ncc, 4),
                "gdc": round(gdc, 4),
                "edge_pixels_evaluated": edge_count
            },
            "thresholds": {
                "tau_hausdorff": self.tau_hausdorff,
                "tau_ncc": self.tau_ncc,
                "tau_gdc": self.tau_gdc
            },
            "flags": {
                "silhouette_pass": is_silhouette_pass,
                "ncc_pass": is_ncc_pass,
                "gdc_pass": is_gdc_pass,
                "fail_safe_active": fail_safe_active,
                "kappa_drift": kappa_drift
            },
            "action_desc": action_desc
        }
