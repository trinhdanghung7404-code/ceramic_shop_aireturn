"""
Unit test for OtherExpert.
Tests high unassigned anomaly detection, suppression by physical experts, and low energy behavior.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.3.D.
"""

import sys, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.experts.other import OtherExpert

def test_other_expert():
    other_expert = OtherExpert()

    # 1. High energy anomaly not matching crack, chip, stain
    cand_unassigned = {"id": "PROP_UNKNOWN", "A_total": 2.50}
    eval1 = other_expert.evaluate(cand_unassigned, score_crack=0.05, score_chip=0.08, score_stain=0.05)
    print("=== 1. Testing High Unassigned Anomaly ===")
    print("Score:", eval1["score"])
    print("Evidence:", eval1["evidence"])
    assert eval1["score"] >= 0.70, f"Expected high other score >= 0.70, got {eval1['score']}"

    # 2. High energy anomaly but matching Crack (Suppression check)
    cand_crack = {"id": "PROP_CRACK", "A_total": 4.50}
    eval2 = other_expert.evaluate(cand_crack, score_crack=0.96, score_chip=0.10, score_stain=0.05)
    print("\n=== 2. Testing Suppression by Physical Crack ===")
    print("Score:", eval2["score"])
    print("Evidence:", eval2["evidence"])
    assert eval2["score"] < 0.10, f"Expected suppressed other score < 0.10, got {eval2['score']}"

    # 3. Low energy candidate (Normal surface noise)
    cand_noise = {"id": "PROP_NOISE", "A_total": 0.25}
    eval3 = other_expert.evaluate(cand_noise, score_crack=0.02, score_chip=0.05, score_stain=0.03)
    print("\n=== 3. Testing Low Energy Surface Noise ===")
    print("Score:", eval3["score"])
    print("Evidence:", eval3["evidence"])
    assert eval3["score"] < 0.20, f"Expected low other score < 0.20, got {eval3['score']}"

    print("\n>>> OtherExpert Unit Test: ALL CHECKS PASSED! <<<")

if __name__ == "__main__":
    test_other_expert()
