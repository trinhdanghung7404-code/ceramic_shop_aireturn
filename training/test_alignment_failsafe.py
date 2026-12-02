"""
Unit test for ALIGNMENT_DEGRADED Fail-Safe mechanism in EvidenceConsensusEngine.
Verifies that degraded alignment downgrades potential CONFIRMED_DEFECTs to NEEDS_HUMAN_REVIEW
without mutating scores/evidence, while preserving normal behavior under ALIGNMENT_OPTIMAL.
"""

import sys
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.fusion.consensus import EvidenceConsensusEngine

def test_alignment_failsafe():
    engine = EvidenceConsensusEngine()

    c_strong = {"id": "C_STRONG", "A_total": 3.5}

    # Case 1: High Crack Score under ALIGNMENT_DEGRADED
    exp_crack = {
        "CRACK": {"score": 0.95},
        "CHIP": {"score": 0.10},
        "STAIN": {"score": 0.05},
        "OTHER": {"score": 0.05}
    }
    r1 = engine.fuse_and_resolve(c_strong, exp_crack, alignment_status="ALIGNMENT_DEGRADED")
    print("=== 1. Strong Crack under ALIGNMENT_DEGRADED ===")
    print("Category:", r1["assigned_category"], "| Status:", r1["status"], "| Rule:", r1["rule_triggered"], "| Note:", r1["note"])
    assert r1["status"] == "NEEDS_HUMAN_REVIEW", f"Expected NEEDS_HUMAN_REVIEW, got {r1['status']}"
    assert "DEGRADED_HOLD" in r1["rule_triggered"]
    assert r1["assigned_category"] == "CRACK"
    assert r1["fused_scores"]["crack"] >= 0.90, "Scores must not be mutated"

    # Case 2: High Chip Score under ALIGNMENT_DEGRADED
    exp_chip = {
        "CRACK": {"score": 0.05},
        "CHIP": {"score": 0.88},
        "STAIN": {"score": 0.05},
        "OTHER": {"score": 0.05}
    }
    r2 = engine.fuse_and_resolve(c_strong, exp_chip, alignment_status="ALIGNMENT_DEGRADED")
    print("\n=== 2. Strong Chip under ALIGNMENT_DEGRADED ===")
    print("Category:", r2["assigned_category"], "| Status:", r2["status"], "| Rule:", r2["rule_triggered"])
    assert r2["status"] == "NEEDS_HUMAN_REVIEW"
    assert r2["assigned_category"] == "CHIP"

    # Case 3: Dual Physical Defect under ALIGNMENT_DEGRADED
    exp_dual = {
        "CRACK": {"score": 0.85},
        "CHIP": {"score": 0.82},
        "STAIN": {"score": 0.05},
        "OTHER": {"score": 0.05}
    }
    r3 = engine.fuse_and_resolve(c_strong, exp_dual, alignment_status="ALIGNMENT_DEGRADED")
    print("\n=== 3. Dual Defect under ALIGNMENT_DEGRADED ===")
    print("Category:", r3["assigned_category"], "| Status:", r3["status"], "| Rule:", r3["rule_triggered"])
    assert r3["status"] == "NEEDS_HUMAN_REVIEW"
    assert r3["assigned_category"] == "CHIP_WITH_FRACTURE"

    # Case 4: Strong Crack under ALIGNMENT_OPTIMAL (Baseline Preservation)
    r4 = engine.fuse_and_resolve(c_strong, exp_crack, alignment_status="ALIGNMENT_OPTIMAL")
    print("\n=== 4. Strong Crack under ALIGNMENT_OPTIMAL ===")
    print("Category:", r4["assigned_category"], "| Status:", r4["status"], "| Rule:", r4["rule_triggered"])
    assert r4["status"] == "CONFIRMED_DEFECT", f"Expected CONFIRMED_DEFECT under optimal alignment, got {r4['status']}"
    assert r4["assigned_category"] == "CRACK"

    # Case 5: Normal Surface under ALIGNMENT_OPTIMAL (Baseline Preservation)
    c_norm = {"id": "C_NORM", "A_total": 0.15}
    exp_norm = {
        "CRACK": {"score": 0.05},
        "CHIP": {"score": 0.05},
        "STAIN": {"score": 0.05},
        "OTHER": {"score": 0.05}
    }
    r5 = engine.fuse_and_resolve(c_norm, exp_norm, alignment_status="ALIGNMENT_OPTIMAL")
    print("\n=== 5. Normal Surface under ALIGNMENT_OPTIMAL ===")
    print("Category:", r5["assigned_category"], "| Status:", r5["status"], "| Rule:", r5["rule_triggered"])
    assert r5["status"] == "NORMAL"
    assert r5["assigned_category"] == "NORMAL"

    print("\n>>> ALIGNMENT_DEGRADED Fail-Safe Unit Test: ALL 5 CHECKS PASSED! <<<")

if __name__ == "__main__":
    test_alignment_failsafe()
