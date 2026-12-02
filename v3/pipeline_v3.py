"""
Reference Pipeline V3: Complete Multimodal Ceramic Surface Inspection Architecture.
Integrates V3-B (Normalization, Alignment, Anomaly Field, Proposals, Quota)
with V3-C (4 Independent Experts: Crack, Chip, Stain, Other + WMAEF Consensus Engine).
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md.
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import cv2
import numpy as np
import torch

from .pipeline_v3_b import ReferencePipelineV3B
from .experts.crack import CrackExpert
from .experts.chip import ChipExpert
from .experts.stain import StainExpert
from .experts.other import OtherExpert
from .fusion.consensus import EvidenceConsensusEngine


class ReferencePipelineV3:
    """
    Phase V3 Full Production Pipeline:
    - Preprocessing & Canvas Normalization (1024x1024)
    - Coarse SIFT RANSAC Alignment & Alignment Quality Gate
    - Unified Anomaly Energy Field A(x, y)
    - Multi-Cue Proposal & 2-Tier Nested Quota Manager
    - 4 Independent Parallel Experts (Crack, Chip, Stain, Other)
    - Anti-Veto Platt-Scaled WMAEF Evidence Consensus Engine
    - 7-Level Strict Precedence Hierarchy Conflict Resolution
    - Complete Explainable Audit Trail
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
        quota_base: int = 5,
        lambda_platt: float = 6.0,
        gamma_platt: float = -3.0,
        beta_dino: float = 0.20
    ):
        # 1. Base Proposal Engine (V3-B)
        self.base_pipeline = ReferencePipelineV3B(
            profiles_dir=profiles_dir,
            canvas_size=canvas_size,
            canvas_padding=canvas_padding,
            sift_nfeatures=sift_nfeatures,
            tau_hausdorff=tau_hausdorff,
            tau_ncc=tau_ncc,
            tau_gdc=tau_gdc,
            tau_anomaly=tau_anomaly,
            max_tier1_quota=max_tier1_quota,
            quota_rim=quota_rim,
            quota_body=quota_body,
            quota_base=quota_base
        )

        # 2. Four Independent Domain Experts
        self.crack_expert = CrackExpert()
        self.chip_expert = ChipExpert()
        self.stain_expert = StainExpert()
        self.other_expert = OtherExpert()

        # 3. Consensus Engine
        self.consensus_engine = EvidenceConsensusEngine(
            lambda_k=lambda_platt,
            gamma_k=gamma_platt,
            beta_dino=beta_dino
        )

    def load_profile(self, profile_id_or_path: Union[str, Path, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Delegates profile loading to base pipeline."""
        return self.base_pipeline.load_profile(profile_id_or_path)

    def inspect_return(
        self,
        return_img_or_path: Union[str, Path, np.ndarray],
        profile_or_id: Union[str, Path, Dict[str, Any]],
        dino_probs_map: Optional[Dict[str, Dict[str, float]]] = None
    ) -> Dict[str, Any]:
        """
        Executes end-to-end V3 inspection pipeline.

        Args:
            return_img_or_path: Path or BGR array of return ceramic product.
            profile_or_id: Path or ID of reference profile.
            dino_probs_map: Optional dict mapping candidate ID to DINOv2 class probabilities.

        Returns:
            Structured inspection report conforming to Section 5.5 of design specification.
        """
        # Step 1: Preprocessing, Alignment, Anomaly Field, Proposals, and Quota (V3-B)
        v3_b_result = self.base_pipeline.inspect_return(return_img_or_path, profile_or_id)

        # Retrieve intermediate canvas representations
        ret_canvas, ret_mask, transform_meta, _ = self.base_pipeline.normalizer.normalize(return_img_or_path)
        profile = self.base_pipeline.load_profile(profile_or_id)
        ref_canvas = profile["reference_bgr"]
        ref_mask = profile["fg_mask"]

        ref_warped, ref_mask_warped, common_mask, _ = self.base_pipeline.aligner.align(
            ref_canvas, ref_mask, ret_canvas, ret_mask
        )

        alignment_status = v3_b_result["alignment"]["status"]

        # Optical representations in CIE Lab
        ret_lab = cv2.cvtColor(ret_canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(ref_warped, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta_L_dep = np.maximum(0.0, ref_lab[:, :, 0] - ret_lab[:, :, 0])

        primary_proposals = v3_b_result["proposals"]["primary_proposals"]

        # Step 2: Parallel Independent Expert Evaluation & WMAEF Consensus
        candidate_decisions = []

        for cand in primary_proposals:
            cand_id = cand["id"]

            # Expert 1: Crack
            crack_eval = self.crack_expert.evaluate(
                candidate=cand,
                canvas_bgr=ret_canvas,
                delta_L_dep_map=delta_L_dep,
                common_mask=common_mask,
                alignment_status=alignment_status
            )

            # Expert 2: Chip
            chip_eval = self.chip_expert.evaluate(
                candidate=cand,
                canvas_bgr=ret_canvas,
                ref_canvas_bgr=ref_warped,
                ret_mask=ret_mask,
                ref_mask=ref_mask_warped,
                common_mask=common_mask,
                alignment_status=alignment_status
            )

            # Expert 3: Stain
            stain_eval = self.stain_expert.evaluate(
                candidate=cand,
                ret_lab=ret_lab,
                ref_lab=ref_lab,
                common_mask=common_mask,
                alignment_status=alignment_status
            )

            # Expert 4: Other Anomaly
            other_eval = self.other_expert.evaluate(
                candidate=cand,
                score_crack=crack_eval["score"],
                score_chip=chip_eval["score"],
                score_stain=stain_eval["score"]
            )

            expert_results = {
                "CRACK": crack_eval,
                "CHIP": chip_eval,
                "STAIN": stain_eval,
                "OTHER": other_eval
            }

            # Optional DINOv2 probabilities
            cand_dino = dino_probs_map.get(cand_id) if dino_probs_map else None

            # Evidence Consensus Engine (WMAEF + 7-Level Conflict Resolution + Alignment Fail-Safe)
            decision = self.consensus_engine.fuse_and_resolve(
                candidate=cand,
                expert_results=expert_results,
                dino_probs=cand_dino,
                alignment_status=alignment_status
            )

            candidate_decisions.append(decision)

        # Step 3: Partition Decisions by Decision Status
        confirmed_defects = [d for d in candidate_decisions if d["status"] == "CONFIRMED_DEFECT"]
        human_review_items = [d for d in candidate_decisions if d["status"] == "NEEDS_HUMAN_REVIEW"]
        normal_candidates = [d for d in candidate_decisions if d["status"] == "NORMAL"]

        # Step 4: Overall Product Inspection Verdict
        if len(confirmed_defects) > 0:
            product_verdict = "FAIL"
            primary_reason = f"Detected {len(confirmed_defects)} confirmed defect(s)"
        elif alignment_status == "ALIGNMENT_DEGRADED":
            product_verdict = "NEEDS_HUMAN_REVIEW"
            primary_reason = f"Alignment degraded ({alignment_status}): Held for manual inspection ({len(human_review_items)} item(s) flagged)"
        elif len(human_review_items) > 0:
            product_verdict = "NEEDS_HUMAN_REVIEW"
            primary_reason = f"Flagged {len(human_review_items)} item(s) for human inspection"
        else:
            product_verdict = "PASS"
            primary_reason = "No confirmed defects or suspicious anomalies detected"

        # Step 5: Format Explainable Audit Report
        return {
            "pipeline_version": "V3-C",
            "product_id": v3_b_result["product_id"],
            "inspection_verdict": product_verdict,
            "verdict_reason": primary_reason,
            "summary_counts": {
                "primary_proposals_total": len(primary_proposals),
                "confirmed_defects": len(confirmed_defects),
                "needs_human_review": len(human_review_items),
                "normal_candidates": len(normal_candidates),
                "reserve_pool_count": v3_b_result["proposals"]["reserve_count"]
            },
            "alignment": v3_b_result["alignment"],
            "anomaly_field_stats": v3_b_result["anomaly_field_stats"],
            "confirmed_defects": confirmed_defects,
            "needs_human_review_items": human_review_items,
            "normal_candidates": normal_candidates,
            "transform_meta": transform_meta
        }
