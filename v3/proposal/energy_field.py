"""
Unified Anomaly Energy Field for V3 Architecture.
Calculates multi-cue physical signals:
- Optical depression index (Delta L_depression >= 0)
- Chroma shift (Delta E in CIE Lab)
- Improved Directional Gradient Anisotropy (non-vanishing at 0 and 180 degrees)
- Local variance normalization with floor clamping (anti-division-by-zero)
- Specular glare masking
"""

from typing import Tuple, Dict, Any
import cv2
import numpy as np


class UnifiedAnomalyField:
    def __init__(
        self,
        sigma_L_floor: float = 3.0,
        sigma_E_floor: float = 2.5,
        sigma_S_floor: float = 15.0,
        tau_smooth: float = 20.0,
        w_mag: float = 0.40,
        w_angle: float = 0.60
    ):
        self.sigma_L_floor = sigma_L_floor
        self.sigma_E_floor = sigma_E_floor
        self.sigma_S_floor = sigma_S_floor
        self.tau_smooth = tau_smooth
        self.w_mag = w_mag
        self.w_angle = w_angle

    def compute_local_std(self, image_gray_or_mag: np.ndarray, ksize: int = 7) -> np.ndarray:
        """
        Computes local standard deviation in a ksize x ksize window using box filter.
        std = sqrt(E[X^2] - (E[X])^2)
        """
        img_f = image_gray_or_mag.astype(np.float32)
        mean = cv2.boxFilter(img_f, -1, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
        mean_sq = cv2.boxFilter(img_f ** 2, -1, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
        variance = np.maximum(0.0, mean_sq - mean ** 2)
        return np.sqrt(variance)

    def compute(
        self,
        ret_bgr: np.ndarray,
        ref_warped_bgr: np.ndarray,
        common_mask: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Computes unified anomaly field A(x, y) and component maps.

        Returns:
            A_field: (H, W) float32 normalized anomaly field.
            component_maps: Dictionary containing:
                - delta_L_depression: (H, W) non-negative optical depression index.
                - delta_E: (H, W) CIE Lab color difference.
                - delta_sobel_aniso: (H, W) directional gradient anomaly.
                - glare_mask: (H, W) binary specular glare mask.
                - sobel_ref_mag: (H, W) reference gradient magnitude.
                - sobel_ret_mag: (H, W) return gradient magnitude.
            stats: Optical offset and summary metadata.
        """
        # 1. Optical Balancing via CIE Lab Median Offset
        ret_lab = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        valid_idx = np.where(common_mask > 0)
        if len(valid_idx[0]) > 500:
            offset_L = float(np.median(ret_lab[valid_idx[0], valid_idx[1], 0]) - np.median(ref_lab[valid_idx[0], valid_idx[1], 0]))
            offset_a = float(np.median(ret_lab[valid_idx[0], valid_idx[1], 1]) - np.median(ref_lab[valid_idx[0], valid_idx[1], 1]))
            offset_b = float(np.median(ret_lab[valid_idx[0], valid_idx[1], 2]) - np.median(ref_lab[valid_idx[0], valid_idx[1], 2]))
        else:
            offset_L, offset_a, offset_b = 0.0, 0.0, 0.0

        # Balance Return image
        ret_lab_balanced = ret_lab.copy()
        ret_lab_balanced[:, :, 0] = np.clip(ret_lab[:, :, 0] - offset_L, 0, 255)
        ret_lab_balanced[:, :, 1] = np.clip(ret_lab[:, :, 1] - offset_a, 0, 255)
        ret_lab_balanced[:, :, 2] = np.clip(ret_lab[:, :, 2] - offset_b, 0, 255)

        # 2. Photometric Depression Index: Delta L_depression = ReLU(L_ref - L_ret) >= 0
        L_ret = ret_lab_balanced[:, :, 0]
        L_ref = ref_lab[:, :, 0]
        delta_L_raw = L_ret - L_ref
        delta_L_dep = np.maximum(0.0, L_ref - L_ret)

        # 3. Color Difference: Delta E in CIE Lab
        diff_lab = ret_lab_balanced - ref_lab
        delta_E = np.sqrt(np.sum(diff_lab ** 2, axis=2))

        # 4. Improved Directional Gradient Anisotropy
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(ref_warped_bgr, cv2.COLOR_BGR2GRAY)

        sobel_ret_x = cv2.Sobel(ret_gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_ret_y = cv2.Sobel(ret_gray, cv2.CV_32F, 0, 1, ksize=3)

        sobel_ref_x = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_ref_y = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)

        mag_ret = cv2.magnitude(sobel_ret_x, sobel_ret_y)
        mag_ref = cv2.magnitude(sobel_ref_x, sobel_ref_y)

        # Dot product and angle difference
        dot = sobel_ret_x * sobel_ref_x + sobel_ret_y * sobel_ref_y
        norm_prod = mag_ret * mag_ref + 1e-6
        cos_theta = np.clip(dot / norm_prod, -1.0, 1.0)
        delta_theta = np.arccos(cos_theta)
        sin_delta_theta = np.sin(delta_theta)

        grad_diff_mag = cv2.magnitude(sobel_ret_x - sobel_ref_x, sobel_ret_y - sobel_ref_y)

        # Non-vanishing formula at 0 and 180 degrees
        # On smooth glaze (mag_ref <= tau_smooth), full magnitude is preserved.
        # On artwork (mag_ref > tau_smooth), weighted combination (w_mag + w_angle * sin(delta_theta)) ensures >= 40% signal.
        aniso_weight = self.w_mag + self.w_angle * sin_delta_theta
        delta_sobel_aniso = np.where(
            mag_ref <= self.tau_smooth,
            mag_ret,
            grad_diff_mag * aniso_weight
        )

        # 5. Local Standard Deviation Normalization with Floor Clamping
        sigma_L = np.maximum(self.sigma_L_floor, self.compute_local_std(L_ref, ksize=7))

        # Chroma vector Euclidean magnitude: ||C_ref||
        ref_chroma_mag = np.sqrt(np.sum(ref_lab ** 2, axis=2))
        sigma_E = np.maximum(self.sigma_E_floor, self.compute_local_std(ref_chroma_mag, ksize=7))

        sigma_S = np.maximum(self.sigma_S_floor, self.compute_local_std(mag_ref, ksize=7))

        # 6. Specular Glare Masking (Highlight Saturation)
        glare_mask = ((L_ret >= 250.0) & (mag_ret <= 10.0)).astype(np.float32)

        # 7. Unified Anomaly Field: A(x, y) = max(dL_dep / sigma_L, dE / sigma_E, dSobel / sigma_S) * (1 - Glare)
        norm_L = delta_L_dep / sigma_L
        norm_E = delta_E / sigma_E
        norm_S = delta_sobel_aniso / sigma_S

        A_field = np.maximum(norm_L, np.maximum(norm_E, norm_S)) * (1.0 - glare_mask)
        A_field[common_mask == 0] = 0.0

        component_maps = {
            "delta_L_raw": delta_L_raw,
            "delta_L_depression": delta_L_dep,
            "delta_E": delta_E,
            "delta_sobel_aniso": delta_sobel_aniso,
            "sobel_ref_mag": mag_ref,
            "sobel_ret_mag": mag_ret,
            "glare_mask": glare_mask,
            "sigma_L": sigma_L,
            "sigma_E": sigma_E,
            "sigma_S": sigma_S
        }

        stats = {
            "offset_L": round(offset_L, 2),
            "offset_a": round(offset_a, 2),
            "offset_b": round(offset_b, 2),
            "max_A": float(np.max(A_field)),
            "mean_A_on_vase": float(np.mean(A_field[common_mask > 0])) if len(valid_idx[0]) > 0 else 0.0
        }

        return A_field, component_maps, stats
