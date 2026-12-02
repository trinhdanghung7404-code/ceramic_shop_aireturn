"""
Coarse Affine 2D Aligner for V3 Ceramic Inspection System.
Aligns Reference onto Return space using SIFT feature matching with RANSAC.
"""

from typing import Tuple, Optional, Dict, Any
import cv2
import numpy as np


class CoarseAffineAligner:
    def __init__(
        self,
        nfeatures: int = 2500,
        ransac_thresh: float = 5.0,
        min_inliers: int = 8,
        min_scale: float = 0.85,
        max_scale: float = 1.18,
        max_rotation_deg: float = 30.0
    ):
        self.nfeatures = nfeatures
        self.ransac_thresh = ransac_thresh
        self.min_inliers = min_inliers
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.max_rotation_deg = max_rotation_deg

    def align(
        self,
        ref_bgr: np.ndarray,
        ref_mask: np.ndarray,
        ret_bgr: np.ndarray,
        ret_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Aligns reference image to match the return image on the 1024x1024 canvas.

        Returns:
            ref_warped: (1024, 1024, 3) aligned reference image in return coordinate space.
            ref_mask_warped: (1024, 1024) aligned reference mask.
            common_mask: (1024, 1024) intersection of return mask and warped reference mask.
            align_meta: Dictionary containing alignment matrix M, inliers, scale, rotation, fallback status.
        """
        h_canvas, w_canvas = ret_bgr.shape[:2]
        M_align = None
        inliers_count = 0
        scale = 1.0
        theta_deg = 0.0
        method = "SIFT_RANSAC"

        # 1. SIFT Feature Extraction
        sift = cv2.SIFT_create(nfeatures=self.nfeatures)
        ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        ret_gray = cv2.cvtColor(ret_bgr, cv2.COLOR_BGR2GRAY)

        kp_ref, des_ref = sift.detectAndCompute(ref_gray, mask=ref_mask)
        kp_ret, des_ret = sift.detectAndCompute(ret_gray, mask=ret_mask)

        # 2. BFMatcher & RANSAC Affine Partial 2D (4 DoF: scale, rotation, translation)
        if des_ref is not None and des_ret is not None and len(des_ref) >= 4 and len(des_ret) >= 4:
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            matches = sorted(bf.match(des_ref, des_ret), key=lambda x: x.distance)

            if len(matches) >= self.min_inliers:
                src_pts = np.float32([kp_ref[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_ret[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

                M, inliers = cv2.estimateAffinePartial2D(
                    src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh
                )
                inliers_count = int(inliers.sum()) if inliers is not None else 0

                if M is not None and inliers_count >= self.min_inliers:
                    s = float(np.sqrt(M[0, 0]**2 + M[0, 1]**2))
                    rot = float(abs(np.arctan2(M[1, 0], M[0, 0]) * 180.0 / np.pi))

                    if self.min_scale <= s <= self.max_scale and rot <= self.max_rotation_deg:
                        M_align = M
                        scale = s
                        theta_deg = rot

        # 3. Silhouette Bounding Box Fallback if SIFT Fails
        if M_align is None:
            method = "SILHOUETTE_FALLBACK"
            ret_pts = np.argwhere(ret_mask > 0)
            ref_pts = np.argwhere(ref_mask > 0)

            if len(ret_pts) >= 100 and len(ref_pts) >= 100:
                y1_ret, x1_ret = ret_pts.min(axis=0)
                y2_ret, x2_ret = ret_pts.max(axis=0)
                h_ret, w_ret = max(10, y2_ret - y1_ret), max(10, x2_ret - x1_ret)

                y1_ref, x1_ref = ref_pts.min(axis=0)
                y2_ref, x2_ref = ref_pts.max(axis=0)
                h_ref, w_ref = max(10, y2_ref - y1_ref), max(10, x2_ref - x1_ref)

                scale_align = min(h_ret / float(h_ref), w_ret / float(w_ref))
                tx = (x1_ret + w_ret / 2.0) - (x1_ref + w_ref / 2.0) * scale_align
                ty = (y1_ret + h_ret / 2.0) - (y1_ref + h_ref / 2.0) * scale_align
                M_align = np.array([[scale_align, 0.0, tx], [0.0, scale_align, ty]], dtype=np.float32)
                scale = float(scale_align)
                theta_deg = 0.0
            else:
                # Identity fallback
                M_align = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                scale = 1.0
                theta_deg = 0.0

        # 4. Warp Reference Image and Mask
        ref_warped = cv2.warpAffine(
            ref_bgr, M_align, (w_canvas, h_canvas),
            flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
        )
        ref_mask_warped = cv2.warpAffine(
            ref_mask, M_align, (w_canvas, h_canvas),
            flags=cv2.INTER_NEAREST, borderValue=0
        )

        common_mask = cv2.bitwise_and(ret_mask, ref_mask_warped)

        align_meta: Dict[str, Any] = {
            "M": M_align.tolist(),
            "inliers": inliers_count,
            "scale": scale,
            "rotation_deg": theta_deg,
            "method": method,
            "common_pixels": int((common_mask > 0).sum())
        }

        return ref_warped, ref_mask_warped, common_mask, align_meta
