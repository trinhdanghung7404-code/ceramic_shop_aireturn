"""
Evidence Consensus Engine for V3 Ceramic Inspection System.
Implements Weighted Multi-Aspect Evidence Fusion (WMAEF) with Platt scaling,
anti-veto bounded DINOv2 integration, and strict 7-level conflict resolution hierarchy.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.4.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np


class EvidenceConsensusEngine:
    """
    Consensus engine fusing raw evidence scores from Crack, Chip, Stain, and Other experts,
    augmented with non-negative DINOv2 probabilities without veto power,
    and resolving ambiguous or multi-defect classifications through a 7-level hierarchy.
    """

    def __init__(
        self,
        lambda_k: float = 6.0,
        gamma_k: float = -3.0,
        beta_dino: float = 0.20
    ):
        """
        Initializes consensus engine with uncalibrated default Platt scaling parameters.
        lambda_k = 6.0, gamma_k = -3.0 guarantees neutrality (S_hat = 0.50 when S_raw = 0.50).
        """
        self.lambda_k = lambda_k
        self.gamma_k = gamma_k
        self.beta_dino = beta_dino

    def platt_scale(self, raw_score: float) -> float:
        """
        Logistic Platt scaling normalization:
        S_hat = 1 / (1 + exp(-(lambda_k * S_raw + gamma_k)))
        """
        val = self.lambda_k * raw_score + self.gamma_k
        return float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

    def compute_dino_bonus(
        self,
        s_hat: float,
        p_dino_class: float,
        p_dino_normal: float
    ) -> float:
        """
        Bounded Non-Negative Bonus from DINOv2 (Anti-Veto formulation):
        Delta_dino(c) = beta_c * (1.0 - S_hat_c) * max(0, P_dino(c) - P_dino(normal)) >= 0
        """
        dino_margin = max(0.0, float(p_dino_class - p_dino_normal))
        bonus = self.beta_dino * (1.0 - s_hat) * dino_margin
        return float(np.clip(bonus, 0.0, self.beta_dino))

    def fuse_and_resolve(
        self,
        candidate: Dict[str, Any],
        expert_results: Dict[str, Dict[str, Any]],
        dino_probs: Optional[Dict[str, float]] = None,
        alignment_status: str = "ALIGNMENT_OPTIMAL"
    ) -> Dict[str, Any]:
        """
        Fuses expert scores with DINOv2 bonus and applies 7-level conflict resolution.

        Args:
            candidate: Candidate metadata dictionary (must contain A_total, bbox_canvas, etc.)
            expert_results: Dict with keys 'CRACK', 'CHIP', 'STAIN', 'OTHER' containing expert outputs.
            dino_probs: Optional dict of class probabilities from DINOv2 (keys: 'crack', 'chip', 'stain', 'normal').

        Returns:
            Inspection decision dictionary including assigned_category, confidence_score,
            status ('CONFIRMED_DEFECT', 'NEEDS_HUMAN_REVIEW', 'NORMAL'), and full audit trail.
        """
        raw_scores = {
            "crack": float(expert_results.get("CRACK", {}).get("score", 0.0)),
            "chip": float(expert_results.get("CHIP", {}).get("score", 0.0)),
            "stain": float(expert_results.get("STAIN", {}).get("score", 0.0)),
            "other": float(expert_results.get("OTHER", {}).get("score", 0.0))
        }

        # 1. Platt scaling
        s_hat = {k: self.platt_scale(raw_scores[k]) for k in raw_scores}

        # 2. DINOv2 non-negative additive bonus
        dino_bonus = {"crack": 0.0, "chip": 0.0, "stain": 0.0, "other": 0.0}
        if dino_probs is not None:
            p_norm = float(dino_probs.get("normal", 0.0))
            for c in ["crack", "chip", "stain"]:
                p_c = float(dino_probs.get(c, 0.0))
                dino_bonus[c] = self.compute_dino_bonus(s_hat[c], p_c, p_norm)

        # 3. Final fused scores
        fused_scores = {
            k: float(np.clip(s_hat[k] + dino_bonus[k], 0.0, 1.0))
            for k in raw_scores
        }

        # 4. Conflict Resolution Hierarchy (Strict 7-Level Precedence)
        a_total = float(candidate.get("A_total", 0.0))
        phys_classes = ["crack", "chip", "stain"]

        # Sort all scores
        sorted_all = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        top1_name, top1_score = sorted_all[0]
        top2_name, top2_score = sorted_all[1]
        score_gap = top1_score - top2_score

        # Check high branches (>= 0.50)
        high_branches = [k for k, v in fused_scores.items() if v >= 0.50]
        high_phys_branches = [k for k in phys_classes if fused_scores[k] >= 0.60]

        assigned_category = "UNKNOWN"
        status = "NEEDS_HUMAN_REVIEW"
        rule_triggered = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"
        note = ""

        # LEVEL 1: Complex Multi-Defect (>= 3 branches >= 0.50)
        if len(high_branches) >= 3:
            assigned_category = "COMPLEX_MULTI_DEFECT"
            status = "NEEDS_HUMAN_REVIEW"
            rule_triggered = "LEVEL_1_COMPLEX_MULTI_DEFECT"

        # LEVEL 2: Valid Dual Physical Labels (>= 2 physical branches >= 0.60)
        elif len(high_phys_branches) >= 2:
            status = "CONFIRMED_DEFECT"
            if "crack" in high_phys_branches and "chip" in high_phys_branches:
                assigned_category = "CHIP_WITH_FRACTURE"
                rule_triggered = "LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP"
            elif "crack" in high_phys_branches and "stain" in high_phys_branches:
                assigned_category = "DISCOLORED_CRACK"
                rule_triggered = "LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN"
            elif "chip" in high_phys_branches and "stain" in high_phys_branches:
                assigned_category = "CONTAMINATED_CHIP"
                rule_triggered = "LEVEL_2_DUAL_PHYSICAL_CHIP_STAIN"

        # LEVEL 3: Physical + Other (Physical >= 0.50 AND Other >= 0.50)
        elif any(fused_scores[c] >= 0.50 for c in phys_classes) and fused_scores["other"] >= 0.50:
            best_phys = max(phys_classes, key=lambda c: fused_scores[c])
            assigned_category = best_phys.upper()
            status = "CONFIRMED_DEFECT"
            note = "WITH_SURFACE_ANOMALY"
            rule_triggered = "LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY"

        # LEVEL 4: Ambiguous Score Contradiction (|Score_1 - Score_2| < 0.15 AND Score_1 >= 0.40)
        elif score_gap < 0.15 and top1_score >= 0.40:
            assigned_category = "AMBIGUOUS_EVIDENCE"
            status = "NEEDS_HUMAN_REVIEW"
            rule_triggered = "LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION"

        # LEVEL 5: Dominant Single Defect (Score(top1) >= 0.50 AND Gap >= 0.15 AND top1 in phys)
        elif top1_score >= 0.50 and score_gap >= 0.15 and top1_name in phys_classes:
            assigned_category = top1_name.upper()
            status = "CONFIRMED_DEFECT"
            rule_triggered = "LEVEL_5_DOMINANT_SINGLE_DEFECT"

        # LEVEL 6: Isolated High Other (Score(other) >= 0.60 AND max_phys < 0.35)
        elif fused_scores["other"] >= 0.60 and max(fused_scores[c] for c in phys_classes) < 0.35:
            assigned_category = "UNKNOWN_HIGH_ANOMALY"
            status = "NEEDS_HUMAN_REVIEW"
            rule_triggered = "LEVEL_6_ISOLATED_HIGH_OTHER"

        # LEVEL 7A: Fallback - Uncertain Low Confidence (A_total >= 0.35 OR max_Score >= 0.35)
        elif a_total >= 0.35 or top1_score >= 0.35:
            assigned_category = "UNCERTAIN_LOW_CONFIDENCE"
            status = "NEEDS_HUMAN_REVIEW"
            rule_triggered = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"

        # LEVEL 7B: Normal Surface (A_total < 0.35 AND all scores < 0.35)
        else:
            assigned_category = "NORMAL"
            status = "NORMAL"
            rule_triggered = "LEVEL_7B_NORMAL_SURFACE"

        # FAIL-SAFE: Alignment Degraded Enforcement
        # When alignment quality has degraded, no candidate may be automatically confirmed as defect.
        # Suspected defects are preserved with all evidence but downgraded to NEEDS_HUMAN_REVIEW.
        if alignment_status == "ALIGNMENT_DEGRADED" and status == "CONFIRMED_DEFECT":
            status = "NEEDS_HUMAN_REVIEW"
            note = f"{note} [ALIGNMENT_DEGRADED_DOWNGRADE]".strip()
            rule_triggered = f"{rule_triggered}_DEGRADED_HOLD"

        confidence_score = float(top1_score)

        return {
            "candidate_id": candidate.get("id", "UNKNOWN"),
            "assigned_category": assigned_category,
            "confidence_score": round(confidence_score, 4),
            "status": status,
            "note": note,
            "rule_triggered": rule_triggered,
            "bbox_canvas": candidate.get("bbox_canvas", [0, 0, 0, 0]),
            "bbox_raw": candidate.get("bbox_raw", [0, 0, 0, 0]),
            "tier": candidate.get("tier", "TIER_2"),
            "A_total": round(a_total, 4),
            "fused_scores": {k: round(v, 4) for k, v in fused_scores.items()},
            "platt_scores": {k: round(v, 4) for k, v in s_hat.items()},
            "dino_bonus": {k: round(v, 4) for k, v in dino_bonus.items()},
            "raw_scores": {k: round(v, 4) for k, v in raw_scores.items()},
            "expert_evidence": expert_results
        }
