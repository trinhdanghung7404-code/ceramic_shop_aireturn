"""
Other Anomaly Analysis Branch for V3 Ceramic Inspection System.
Detects unassigned anomalies: captures high anomaly energy (A_total >= 0.70)
that does not match known physical models of Crack, Chip, or Stain.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.3.D.
"""

from typing import Dict, Any, List
import numpy as np


class OtherExpert:
    """
    Expert branch for unassigned surface anomalies, foreign inclusions,
    glaze irregularities, or atypical blemishes.
    Scores high only when candidate energy is significant AND specialized
    physical branches (Crack, Chip, Stain) report low evidence.
    """

    def __init__(
        self,
        tau_energy_mid: float = 0.70,
        energy_scale: float = 4.0
    ):
        self.tau_energy_mid = tau_energy_mid
        self.energy_scale = energy_scale

    def evaluate(
        self,
        candidate: Dict[str, Any],
        score_crack: float,
        score_chip: float,
        score_stain: float
    ) -> Dict[str, Any]:
        """
        Evaluates candidate for unassigned anomaly score:
        S_other = (1 / (1 + exp(-4.0 * (A_total - 0.70)))) * prod_{c in {crack, chip, stain}} (1.0 - S_c)
        """
        a_total = float(candidate.get("A_total", 0.0))

        # Energy factor
        val = self.energy_scale * (a_total - self.tau_energy_mid)
        energy_factor = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))

        # Physical suppression product
        s_cr = float(np.clip(score_crack, 0.0, 1.0))
        s_ch = float(np.clip(score_chip, 0.0, 1.0))
        s_st = float(np.clip(score_stain, 0.0, 1.0))

        suppression_product = float((1.0 - s_cr) * (1.0 - s_ch) * (1.0 - s_st))

        raw_score = energy_factor * suppression_product
        final_score = float(np.clip(raw_score, 0.0, 1.0))

        return {
            "expert": "OTHER",
            "score": round(final_score, 4),
            "evidence": {
                "energy_factor": round(energy_factor, 4),
                "suppression_product": round(suppression_product, 4),
                "A_total": round(a_total, 4),
                "score_crack_suppressor": round(s_cr, 4),
                "score_chip_suppressor": round(s_ch, 4),
                "score_stain_suppressor": round(s_st, 4)
            }
        }
