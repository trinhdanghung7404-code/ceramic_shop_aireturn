"""
Reference Pipeline V3-B: Foundational Preprocessing, Alignment, and Proposal Engine.
Phase V3-B implementation adhering strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md.

Pipeline Flow:
1. Canonical Canvas Normalization (1024x1024, padding 48, exact coordinate mapping)
2. Coarse SIFT RANSAC Affine Partial 2D Alignment (with bounding box silhouette fallback)
3. Alignment Quality Gate State Machine (OPTIMAL, INTERIOR_DRIFT, DEGRADED)
4. Unified Anomaly Energy Field A(x, y) with optical balancing and anisotropic gradient
5. Multi-Cue Anomaly Proposer (connected components on A > 1.0, percentile-90 A_total)
6. 2-Tier Nested Quota Manager (Tier 1 <= 35, Tier 2 <= 25, Primary <= 60, Reserve Pool)
7. Multi-Condition Recovery Evaluation and Raw Coordinate Projection
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import cv2
import numpy as np
import torch

from .preprocess.normalizer import CanvasNormalizer, canvas_bbox_to_raw
from .alignment.coarse_aligner import CoarseAffineAligner
from .alignment.quality_gate import AlignmentQualityAssessor, AlignmentStatus
from .proposal.energy_field import UnifiedAnomalyField
from .proposal.proposer import MultiCueAnomalyProposer
from .proposal.quota_manager import NestedQuotaManager


class ReferencePipelineV3B:
    """
    Phase V3-B Inspection Pipeline: Preprocess + Align + Propose + Quota.
    Does NOT include classification branches (Crack, Chip, Stain) or DINOv2 (deferred to V3-C).
    """

    def __init__(
        self,
        profiles_dir: Optional[str] = None,
        canvas_size: int = 1024,
        canvas_padding: int = 48,
        sift_nfeatures: int = 2500,
        tau_hausdorff: float = 15.0,
        tau_ncc: float = 0.70,
        tau_gdc: float = 0.65,
        tau_anomaly: float = 1.0,
        max_tier1_quota: int = 35,
        quota_rim: int = 8,
        quota_body: int = 12,
        quota_base: int = 5
    ):
        self.profiles_dir = Path(profiles_dir) if profiles_dir else Path("data/profiles")
        self.profiles_cache: Dict[str, Dict[str, Any]] = {}

        # 1. Preprocessor
        self.normalizer = CanvasNormalizer(
            target_size=canvas_size,
            padding=canvas_padding
        )

        # 2. Aligner & Quality Gate
        self.aligner = CoarseAffineAligner(
            nfeatures=sift_nfeatures,
            ransac_thresh=5.0,
            min_inliers=8
        )
        self.quality_assessor = AlignmentQualityAssessor(
            tau_hausdorff=tau_hausdorff,
            tau_ncc=tau_ncc,
            tau_gdc=tau_gdc
        )

        # 3. Energy Field & Proposer
        self.energy_field = UnifiedAnomalyField(
            sigma_L_floor=3.0,
            sigma_E_floor=2.5,
            sigma_S_floor=15.0,
            tau_smooth=20.0,
            w_mag=0.40,
            w_angle=0.60
        )
        self.proposer = MultiCueAnomalyProposer(
            tau_anomaly=tau_anomaly,
            min_pixels=4,
            morph_close_ksize=3
        )

        # 4. Quota Manager
        self.quota_manager = NestedQuotaManager(
            max_tier1=max_tier1_quota,
            quota_rim=quota_rim,
            quota_body=quota_body,
            quota_base=quota_base,
            ref_context_sobel_thresh=150.0,
            reserve_iou_thresh=0.30,
            cluster_dist_thresh=30.0
        )

    def load_profile(self, profile_id_or_path: Union[str, Path, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Loads and caches reference profile."""
        if isinstance(profile_id_or_path, dict):
            return profile_id_or_path

        key = str(profile_id_or_path)
        if key in self.profiles_cache:
            return self.profiles_cache[key]

        target_path = Path(profile_id_or_path)
        if not target_path.exists():
            candidate = self.profiles_dir / f"{key}_profile.pt"
            if candidate.exists():
                target_path = candidate
            else:
                candidate2 = self.profiles_dir / key
                if candidate2.exists():
                    target_path = candidate2

        if not target_path.exists():
            return None

        try:
            profile = torch.load(str(target_path), map_location="cpu", weights_only=False)
            self.profiles_cache[key] = profile
            return profile
        except Exception as e:
            print(f"[V3-B ERROR] Failed to load profile {target_path}: {e}")
            return None

    def inspect_return(
        self,
        return_img_or_path: Union[str, Path, np.ndarray],
        profile_or_id: Union[str, Path, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Runs the V3-B Inspection Pipeline.

        Returns:
            Dictionary with alignment status, quality metrics, anomaly energy statistics,
            primary proposals (<= 60), reserve pool proposals, and raw image bbox mappings.
        """
        # Step 1: Preprocessing & Canvas Normalization
        ret_canvas, ret_mask, transform_meta, raw_bgr = self.normalizer.normalize(return_img_or_path)
        if ret_canvas is None:
            raise ValueError(f"Failed to normalize input image: {return_img_or_path}")

        # Step 2: Load Reference Profile
        profile = self.load_profile(profile_or_id)
        if profile is None:
            raise FileNotFoundError(f"Reference profile not found for '{profile_or_id}'.")

        ref_canvas = profile["reference_bgr"]
        ref_mask = profile["fg_mask"]

        # Step 3: Coarse Alignment (SIFT RANSAC with Fallback)
        ref_warped, ref_mask_warped, common_mask, align_meta = self.aligner.align(
            ref_canvas, ref_mask, ret_canvas, ret_mask
        )

        # Step 4: Alignment Quality Gate State Machine
        quality_eval = self.quality_assessor.evaluate(
            ret_canvas, ret_mask, ref_warped, ref_mask_warped, common_mask
        )

        # Step 5: Unified Anomaly Energy Field
        A_field, component_maps, field_stats = self.energy_field.compute(
            ret_canvas, ref_warped, common_mask
        )

        # Step 6: Multi-Cue Anomaly Candidate Proposal
        raw_proposals = self.proposer.propose(
            A_field, component_maps, ret_mask, ref_mask_warped, common_mask
        )

        # Step 7: 2-Tier Nested Quota Manager & Reserve Pool Allocation
        primary_proposals, reserve_pool = self.quota_manager.allocate(
            raw_proposals, ref_mask_warped
        )

        # Step 8: Multi-Condition Recovery Trigger Check (Deactivated for Audit)
        a_field_max = float(np.max(A_field[common_mask > 0])) if np.any(common_mask > 0) else 0.0
        # Audit mode: Reserve recovery is temporarily disabled from injecting candidates into pipeline
        recovery_triggered = False
        recovery_reason = "RECOVERY_AUTOMATIC_TRIGGER_DISABLED_FOR_AUDIT"
        top_recovery_proposals = []

        # Step 9: Project Bounding Boxes from Canvas (1024x1024) back to Raw Image
        for p in primary_proposals:
            p["bbox_raw"] = canvas_bbox_to_raw(p["bbox_canvas"], transform_meta)

        for r in reserve_pool:
            r["bbox_raw"] = canvas_bbox_to_raw(r["bbox_canvas"], transform_meta)

        for tr in top_recovery_proposals:
            tr["bbox_raw"] = canvas_bbox_to_raw(tr["bbox_canvas"], transform_meta)

        # Step 10: Compile Structured Result
        return {
            "pipeline_version": "V3-B",
            "product_id": profile.get("product_id", "UNKNOWN"),
            "transform_meta": transform_meta,
            "alignment": {
                "status": quality_eval["status"],
                "status_code": quality_eval["status_code"],
                "metrics": quality_eval["metrics"],
                "flags": quality_eval["flags"],
                "align_meta": align_meta,
                "action_desc": quality_eval["action_desc"]
            },
            "anomaly_field_stats": {
                "max_energy": round(a_field_max, 4),
                "optical_offsets": {
                    "L": field_stats.get("offset_L", 0.0),
                    "a": field_stats.get("offset_a", 0.0),
                    "b": field_stats.get("offset_b", 0.0),
                },
                "glare_pixels": int(np.sum(component_maps["glare_mask"]))
            },
            "proposals": {
                "total_raw_proposals": len(raw_proposals),
                "primary_count": len(primary_proposals),
                "reserve_count": len(reserve_pool),
                "primary_proposals": primary_proposals,
                "reserve_pool": reserve_pool
            },
            "recovery_status": {
                "triggered": recovery_triggered,
                "reason": recovery_reason,
                "top_recovery_count": len(top_recovery_proposals),
                "top_recovery_proposals": top_recovery_proposals
            }
        }
