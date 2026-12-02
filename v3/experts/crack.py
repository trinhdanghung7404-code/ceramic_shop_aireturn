"""
Crack Analysis Branch for V3 Ceramic Inspection System.
Evaluates physical crack evidence across 4 weighted components:
1. Photometric dark depression: Phi(Delta L_dep_core)
2. Geodesic dark groove continuity: Psi(L_groove)
3. Morphological skeleton ratio: Omega(skeleton_ratio)
4. Normal-orthogonal directional coherence: Theta(directional_coherence)
"""

from typing import Dict, Any, List, Tuple
import cv2
import numpy as np


class CrackExpert:
    """
    Expert branch for physical crack / fracture detection.
    Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.3.A.
    """

    def __init__(
        self,
        mu1: float = 0.35,
        mu2: float = 0.25,
        mu3: float = 0.25,
        mu4: float = 0.15,
        groove_dL_thresh: float = 25.0,
        gradient_mag_thresh: float = 20.0,
        min_groove_len: int = 15
    ):
        self.mu1 = mu1
        self.mu2 = mu2
        self.mu3 = mu3
        self.mu4 = mu4
        self.groove_dL_thresh = groove_dL_thresh
        self.gradient_mag_thresh = gradient_mag_thresh
        self.min_groove_len = min_groove_len

    def compute_phi_depression(self, max_dL_dep: float) -> float:
        """
        Phi(Delta L_dep_core) = 1 / (1 + exp(-(max_dL_dep - 60) / 20))
        """
        val = (max_dL_dep - 60.0) / 20.0
        return float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

    def compute_psi_groove(self, groove_length_px: int) -> float:
        """
        Psi(L_groove) = min(1.0, L_groove / 50.0)
        """
        return float(min(1.0, float(groove_length_px) / 50.0))

    def compute_omega_skeleton(
        self,
        groove_mask_roi: np.ndarray
    ) -> Tuple[float, int, float, float, np.ndarray]:
        """
        Extracts Zhang-Suen skeleton, computes L_skeleton, Area(crack_core),
        W_mean = Area / L_skeleton, Skeleton Ratio = L_skeleton^2 / Area,
        and Omega(Skeleton Ratio) = 1 / (1 + exp(-(Skeleton_Ratio - 4.0) / 1.0)).
        """
        area_crack_core = int(np.sum(groove_mask_roi > 0))
        if area_crack_core < 3:
            return 0.0, 0, 0.0, 0.0, np.zeros_like(groove_mask_roi)

        # Zhang-Suen morphological thinning
        skeleton = cv2.ximgproc.thinning(
            groove_mask_roi,
            thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
        )
        l_skeleton = int(np.sum(skeleton > 0))

        if l_skeleton == 0:
            return 0.0, 0, 0.0, 0.0, skeleton

        w_mean = float(area_crack_core / float(l_skeleton))
        skeleton_ratio = float((l_skeleton ** 2) / float(area_crack_core))

        omega = float(1.0 / (1.0 + np.exp(-np.clip(skeleton_ratio - 4.0, -15.0, 15.0))))
        return omega, l_skeleton, w_mean, skeleton_ratio, skeleton

    def compute_theta_coherence(
        self,
        skeleton_roi: np.ndarray,
        sobel_rx_roi: np.ndarray,
        sobel_ry_roi: np.ndarray
    ) -> float:
        """
        Computes directional coherence Theta along skeleton:
        Theta = (1 / N) * sum( max(0, - dot(g+, g-) / (|g+|*|g-| + eps)) )
        where g+ and g- are gradients 2px orthogonally away from the skeleton.
        """
        skel_pts = np.argwhere(skeleton_roi > 0)
        n_pts = len(skel_pts)
        if n_pts < 3:
            return 0.0

        h, w = skeleton_roi.shape[:2]
        coherence_sum = 0.0
        valid_eval_count = 0

        for y, x in skel_pts:
            # Find tangent by examining 3x3 local skeleton neighborhood
            y1, y2 = max(0, y - 1), min(h, y + 2)
            x1, x2 = max(0, x - 1), min(w, x + 2)
            neigh = np.argwhere(skeleton_roi[y1:y2, x1:x2] > 0)

            if len(neigh) < 2:
                continue

            # Principal direction via PCA/covariance of local skeleton points
            pts_local = neigh.astype(np.float32)
            pts_local[:, 0] += y1
            pts_local[:, 1] += x1

            dy = float(np.max(pts_local[:, 0]) - np.min(pts_local[:, 0]))
            dx = float(np.max(pts_local[:, 1]) - np.min(pts_local[:, 1]))
            mag_tan = np.sqrt(dx ** 2 + dy ** 2)

            if mag_tan < 1e-4:
                continue

            # Unit tangent and orthogonal normal
            tx, ty = dx / mag_tan, dy / mag_tan
            nx, ny = -ty, tx  # normal perpendicular to tangent

            # Sample opposing boundary points 2px away along the normal
            p_pos_x = int(round(x + 2.0 * nx))
            p_pos_y = int(round(y + 2.0 * ny))
            p_neg_x = int(round(x - 2.0 * nx))
            p_neg_y = int(round(y - 2.0 * ny))

            if not (0 <= p_pos_x < w and 0 <= p_pos_y < h and 0 <= p_neg_x < w and 0 <= p_neg_y < h):
                continue

            g_pos_x = sobel_rx_roi[p_pos_y, p_pos_x]
            g_pos_y = sobel_ry_roi[p_pos_y, p_pos_x]
            g_neg_x = sobel_rx_roi[p_neg_y, p_neg_x]
            g_neg_y = sobel_ry_roi[p_neg_y, p_neg_x]

            mag_pos = np.sqrt(g_pos_x ** 2 + g_pos_y ** 2)
            mag_neg = np.sqrt(g_neg_x ** 2 + g_neg_y ** 2)

            if mag_pos >= self.gradient_mag_thresh and mag_neg >= self.gradient_mag_thresh:
                dot = g_pos_x * g_neg_x + g_pos_y * g_neg_y
                cos_oppose = - (dot / (mag_pos * mag_neg + 1e-6))
                coherence_sum += max(0.0, float(cos_oppose))
                valid_eval_count += 1

        if valid_eval_count == 0:
            return 0.0

        return float(np.clip(coherence_sum / float(valid_eval_count), 0.0, 1.0))

    def evaluate(
        self,
        candidate: Dict[str, Any],
        canvas_bgr: np.ndarray,
        delta_L_dep_map: np.ndarray,
        common_mask: np.ndarray,
        alignment_status: str = "ALIGNMENT_OPTIMAL"
    ) -> Dict[str, Any]:
        """
        Evaluates candidate for crack characteristics.

        Returns:
            Dictionary with expert name, score S_crack in [0, 1], and comprehensive evidence trail.
        """
        bx, by, bw, bh = candidate["bbox_canvas"]
        h_c, w_c = canvas_bgr.shape[:2]

        x1 = max(0, bx)
        y1 = max(0, by)
        x2 = min(w_c, bx + bw)
        y2 = min(h_c, by + bh)

        if x2 <= x1 or y2 <= y1:
            return {
                "expert": "CRACK",
                "score": 0.0,
                "evidence": {"error": "Invalid ROI bbox"}
            }

        roi_dL_dep = delta_L_dep_map[y1:y2, x1:x2].copy()
        roi_mask = common_mask[y1:y2, x1:x2]
        roi_dL_dep[roi_mask == 0] = 0.0

        max_dL_dep = float(np.max(roi_dL_dep)) if roi_dL_dep.size > 0 else 0.0
        groove_len = int(candidate.get("groove_length_px", 0))

        # 1. Phi (Depression Score)
        phi = self.compute_phi_depression(max_dL_dep)

        # 2. Psi (Groove Continuity Score)
        psi = self.compute_psi_groove(groove_len)

        # Binary groove mask for skeleton analysis
        groove_bin = (roi_dL_dep >= self.groove_dL_thresh).astype(np.uint8) * 255

        # 3. Omega (Skeleton Ratio Score)
        omega, l_skel, w_mean, skel_ratio, skel_roi = self.compute_omega_skeleton(groove_bin)

        # 4. Theta (Directional Coherence)
        roi_bgr = canvas_bgr[y1:y2, x1:x2]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        sob_x = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
        sob_y = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)

        if l_skel > 0:
            theta = self.compute_theta_coherence(skel_roi, sob_x, sob_y)
        else:
            theta = 0.0

        # Safety Fallback: If no groove or no skeleton (length < min_groove_len), clamp morphology components to 0
        if l_skel < self.min_groove_len or groove_len < self.min_groove_len:
            psi = 0.0
            omega = 0.0
            theta = 0.0

        # Weighted combination
        raw_score = (
            self.mu1 * phi
            + self.mu2 * psi
            + self.mu3 * omega
            + self.mu4 * theta
        )

        # Alignment warning factor (kappa_drift = 0.85 when artwork drift detected)
        kappa_drift = 0.85 if alignment_status == "ALIGNMENT_INTERIOR_DRIFT" else 1.0
        final_score = float(np.clip(raw_score * kappa_drift, 0.0, 1.0))

        return {
            "expert": "CRACK",
            "score": round(final_score, 4),
            "evidence": {
                "phi_depression": round(phi, 4),
                "psi_groove": round(psi, 4),
                "omega_skeleton": round(omega, 4),
                "theta_coherence": round(theta, 4),
                "max_dL_dep": round(max_dL_dep, 2),
                "groove_length_px": groove_len,
                "skeleton_len_px": l_skel,
                "w_mean_px": round(w_mean, 2),
                "skeleton_ratio": round(skel_ratio, 2),
                "kappa_drift": kappa_drift
            }
        }
