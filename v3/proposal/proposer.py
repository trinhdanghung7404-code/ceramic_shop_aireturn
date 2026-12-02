"""
Multi-Cue Anomaly Proposer for V3 Architecture.
Extracts connected anomaly regions from Unified Anomaly Field A(x, y) > 1.0.
Computes robust percentile-90 integrated energy A_total and candidate physical cues.
"""

from typing import List, Dict, Any
import cv2
import numpy as np


class MultiCueAnomalyProposer:
    def __init__(
        self,
        tau_anomaly: float = 1.0,
        min_pixels: int = 4,
        morph_close_ksize: int = 3,
        boundary_decouple_depth: float = 2.0
    ):
        self.tau_anomaly = tau_anomaly
        self.min_pixels = min_pixels
        self.morph_close_ksize = morph_close_ksize
        self.boundary_decouple_depth = boundary_decouple_depth

    def extract_groove_length(self, dL_dep_roi: np.ndarray, thresh: float = 25.0) -> int:
        """
        Computes maximum connected component length of continuous dark groove pixels.
        """
        groove_bin = (dL_dep_roi >= thresh).astype(np.uint8) * 255
        if np.sum(groove_bin) == 0:
            return 0

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(groove_bin, connectivity=8)
        if num_labels <= 1:
            return 0

        # Max bounding box diagonal or max pixel count of connected groove
        max_diag = 0.0
        for i in range(1, num_labels):
            gw = stats[i, cv2.CC_STAT_WIDTH]
            gh = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= 3:
                diag = np.sqrt(gw ** 2 + gh ** 2)
                if diag > max_diag:
                    max_diag = diag

        return int(round(max_diag))

    def compute_signed_inward_deficit(
        self,
        bbox: List[int],
        ret_mask: np.ndarray,
        ref_mask: np.ndarray
    ) -> Tuple[float, float]:
        """
        Computes signed inward deficit (material loss) within the candidate height range.
        Returns:
            max_inward_deficit_px: Maximum inwards displacement (material deficit).
            deficit_area_px: Integrated missing silhouette area.
        """
        bx, by, bw, bh = bbox
        y_min = max(0, by)
        y_max = min(ret_mask.shape[0], by + bh)

        if y_max <= y_min:
            return 0.0, 0.0

        max_inward = 0.0
        deficit_area = 0.0

        for y in range(y_min, y_max):
            ret_row = np.where(ret_mask[y, :] > 0)[0]
            ref_row = np.where(ref_mask[y, :] > 0)[0]

            if len(ref_row) == 0:
                continue

            ref_left = ref_row[0]
            ref_right = ref_row[-1]

            if len(ret_row) == 0:
                # Completely missing row where reference exists
                deficit = float(ref_right - ref_left)
                deficit_area += deficit
                if deficit > max_inward:
                    max_inward = deficit
                continue

            ret_left = ret_row[0]
            ret_right = ret_row[-1]

            # Inward deficit: Left boundary moving right (increasing x)
            inward_left = max(0.0, float(ret_left - ref_left))
            # Inward deficit: Right boundary moving left (decreasing x)
            inward_right = max(0.0, float(ref_right - ret_right))

            # Determine whether candidate is on the left or right flank
            mid_x = (ref_left + ref_right) / 2.0
            cx = bx + bw / 2.0

            if cx < mid_x:
                # Only attribute left boundary deficit if candidate overlaps the left boundary region
                left_min = min(ref_left, ret_left) - 10
                left_max = max(ref_left, ret_left) + 10
                if bx <= left_max and (bx + bw) >= left_min:
                    row_deficit = inward_left
                else:
                    row_deficit = 0.0
            else:
                # Only attribute right boundary deficit if candidate overlaps the right boundary region
                right_min = min(ref_right, ret_right) - 10
                right_max = max(ref_right, ret_right) + 10
                if bx <= right_max and (bx + bw) >= right_min:
                    row_deficit = inward_right
                else:
                    row_deficit = 0.0

            deficit_area += row_deficit
            if row_deficit > max_inward:
                max_inward = row_deficit

        return float(max_inward), float(deficit_area)

    def propose(
        self,
        A_field: np.ndarray,
        component_maps: Dict[str, np.ndarray],
        ret_mask: np.ndarray,
        ref_mask: np.ndarray,
        common_mask: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Generates general anomaly candidate proposals from A_field > tau_anomaly.
        """
        # 1. Binarize with boundary decoupling to prevent runaway silhouette components
        if self.boundary_decouple_depth > 0:
            dt_common = cv2.distanceTransform((common_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
            anomaly_bin = ((A_field > self.tau_anomaly) & (dt_common > self.boundary_decouple_depth)).astype(np.uint8) * 255
        else:
            anomaly_bin = (A_field > self.tau_anomaly).astype(np.uint8) * 255
            anomaly_bin[common_mask == 0] = 0

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.morph_close_ksize, self.morph_close_ksize)
        )
        anomaly_bin = cv2.morphologyEx(anomaly_bin, cv2.MORPH_CLOSE, kernel)

        # 2. Extract Connected Components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            anomaly_bin, connectivity=8
        )

        proposals = []
        glare_mask = component_maps["glare_mask"]
        delta_L_dep = component_maps["delta_L_depression"]
        delta_E = component_maps["delta_E"]
        sobel_ref = component_maps["sobel_ref_mag"]
        exp = int(np.ceil(self.boundary_decouple_depth)) if self.boundary_decouple_depth > 0 else 0

        for label_id in range(1, num_labels):
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < self.min_pixels:
                continue

            bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            bx = int(stats[label_id, cv2.CC_STAT_LEFT])
            by = int(stats[label_id, cv2.CC_STAT_TOP])

            # Expand bounding box by exp to preserve original edge coverage
            if exp > 0:
                x = max(0, bx - exp)
                y = max(0, by - exp)
                w = min(A_field.shape[1] - x, bw + 2 * exp)
                h = min(A_field.shape[0] - y, bh + 2 * exp)
            else:
                x, y, w, h = bx, by, bw, bh

            # Extract component pixel coordinates
            comp_pixels = np.where(labels == label_id)
            comp_A = A_field[comp_pixels]
            comp_glare = glare_mask[comp_pixels]

            # 3. Robust Percentile-90 Energy Calculation (Handling empty set safely)
            core_A = comp_A[(comp_A > 0.50) & (comp_glare == 0)]
            if len(core_A) >= 4:
                A_total = float(np.percentile(core_A, 90))
            elif len(core_A) >= 1:
                A_total = float(np.mean(core_A))
            else:
                A_total = 0.0

            # 4. Extract Physical and Morphological Cues
            roi_dL_dep = delta_L_dep[y:y+h, x:x+w]
            max_dL_dep = float(np.max(delta_L_dep[comp_pixels])) if len(comp_pixels[0]) > 0 else 0.0
            groove_len = self.extract_groove_length(roi_dL_dep, thresh=25.0)

            comp_dE = delta_E[comp_pixels]
            max_dE = float(np.max(comp_dE)) if len(comp_dE) > 0 else 0.0
            mean_dE = float(np.mean(comp_dE)) if len(comp_dE) > 0 else 0.0

            comp_ref_sobel = sobel_ref[comp_pixels]
            mean_ref_sobel = float(np.mean(comp_ref_sobel)) if len(comp_ref_sobel) > 0 else 0.0

            # Signed inward deficit for silhouette chip detection
            max_inward_def, def_area = self.compute_signed_inward_deficit(
                [x, y, w, h], ret_mask, ref_mask
            )

            proposal = {
                "id": f"PROP_{label_id:04d}",
                "bbox_canvas": [x, y, w, h],
                "centroid": [float(centroids[label_id][0]), float(centroids[label_id][1])],
                "area_px": int(area),
                "A_total": round(A_total, 3),
                "max_dL_depression": round(max_dL_dep, 2),
                "groove_length_px": groove_len,
                "max_dE": round(max_dE, 2),
                "mean_dE": round(mean_dE, 2),
                "mean_ref_sobel": round(mean_ref_sobel, 2),
                "signed_inward_deficit_px": round(max_inward_def, 2),
                "deficit_area_px": round(def_area, 2)
            }
            proposals.append(proposal)

        return proposals
