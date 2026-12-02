"""
Unit test for EvidenceConsensusEngine.
Verifies all 7 levels of Conflict Resolution and Anti-Veto behavior for DINOv2.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md Section 5.4.
"""

import sys, numpy as np
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.fusion.consensus import EvidenceConsensusEngine

def test_consensus_engine():
    engine = EvidenceConsensusEngine()

    # 1. Level 1: Complex Multi-Defect (>= 3 branches >= 0.50)
    c1 = {"id": "C1", "A_total": 3.0}
    exp1 = {
        "CRACK": {"score": 0.85},
        "CHIP": {"score": 0.80},
        "STAIN": {"score": 0.75},
        "OTHER": {"score": 0.10}
    }
    r1 = engine.fuse_and_resolve(c1, exp1)
    print("=== Level 1: Complex Multi-Defect ===")
    print("Category:", r1["assigned_category"], "| Status:", r1["status"], "| Rule:", r1["rule_triggered"])
    assert r1["assigned_category"] == "COMPLEX_MULTI_DEFECT"
    assert r1["status"] == "NEEDS_HUMAN_REVIEW"
    assert r1["rule_triggered"] == "LEVEL_1_COMPLEX_MULTI_DEFECT"

    # 2. Level 2: Dual Physical Labels (Crack + Chip >= 0.60)
    c2 = {"id": "C2", "A_total": 2.5}
    exp2 = {
        "CRACK": {"score": 0.90},
        "CHIP": {"score": 0.82},
        "STAIN": {"score": 0.10},
        "OTHER": {"score": 0.05}
    }
    r2 = engine.fuse_and_resolve(c2, exp2)
    print("\n=== Level 2: Dual Physical Crack + Chip ===")
    print("Category:", r2["assigned_category"], "| Status:", r2["status"], "| Rule:", r2["rule_triggered"])
    assert r2["assigned_category"] == "CHIP_WITH_FRACTURE"
    assert r2["status"] == "CONFIRMED_DEFECT"
    assert r2["rule_triggered"] == "LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP"

    # 3. Level 3: Physical + Other (Crack >= 0.50 AND Other >= 0.50)
    c3 = {"id": "C3", "A_total": 2.0}
    exp3 = {
        "CRACK": {"score": 0.75},
        "CHIP": {"score": 0.10},
        "STAIN": {"score": 0.10},
        "OTHER": {"score": 0.65}
    }
    r3 = engine.fuse_and_resolve(c3, exp3)
    print("\n=== Level 3: Physical + Other ===")
    print("Category:", r3["assigned_category"], "| Note:", r3["note"], "| Rule:", r3["rule_triggered"])
    assert r3["assigned_category"] == "CRACK"
    assert r3["note"] == "WITH_SURFACE_ANOMALY"
    assert r3["rule_triggered"] == "LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY"

    # 4. Level 4: Ambiguous Score Contradiction (Crack=0.62, Chip=0.55, gap < 0.15)
    c4 = {"id": "C4", "A_total": 1.5}
    exp4 = {
        "CRACK": {"score": 0.52},
        "CHIP": {"score": 0.50},
        "STAIN": {"score": 0.10},
        "OTHER": {"score": 0.05}
    }
    r4 = engine.fuse_and_resolve(c4, exp4)
    print("\n=== Level 4: Ambiguous Contradiction ===")
    print("Category:", r4["assigned_category"], "| Status:", r4["status"], "| Rule:", r4["rule_triggered"])
    assert r4["assigned_category"] == "AMBIGUOUS_EVIDENCE"
    assert r4["status"] == "NEEDS_HUMAN_REVIEW"
    assert r4["rule_triggered"] == "LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION"

    # 5. Level 5: Dominant Single Defect (Stain=0.88, gap >= 0.15)
    c5 = {"id": "C5", "A_total": 2.2}
    exp5 = {
        "CRACK": {"score": 0.10},
        "CHIP": {"score": 0.15},
        "STAIN": {"score": 0.88},
        "OTHER": {"score": 0.05}
    }
    r5 = engine.fuse_and_resolve(c5, exp5)
    print("\n=== Level 5: Dominant Single Stain ===")
    print("Category:", r5["assigned_category"], "| Status:", r5["status"], "| Rule:", r5["rule_triggered"])
    assert r5["assigned_category"] == "STAIN"
    assert r5["status"] == "CONFIRMED_DEFECT"
    assert r5["rule_triggered"] == "LEVEL_5_DOMINANT_SINGLE_DEFECT"

    # 6. Level 6: Isolated High Other (Other=0.75, phys < 0.35)
    c6 = {"id": "C6", "A_total": 2.0}
    exp6 = {
        "CRACK": {"score": 0.10},
        "CHIP": {"score": 0.15},
        "STAIN": {"score": 0.10},
        "OTHER": {"score": 0.75}
    }
    r6 = engine.fuse_and_resolve(c6, exp6)
    print("\n=== Level 6: Isolated High Other ===")
    print("Category:", r6["assigned_category"], "| Status:", r6["status"], "| Rule:", r6["rule_triggered"])
    assert r6["assigned_category"] == "UNKNOWN_HIGH_ANOMALY"
    assert r6["status"] == "NEEDS_HUMAN_REVIEW"
    assert r6["rule_triggered"] == "LEVEL_6_ISOLATED_HIGH_OTHER"

    # 7. Level 7A: Uncertain Low Confidence (A_total=0.60, max_score < 0.35)
    c7a = {"id": "C7A", "A_total": 0.60}
    exp7a = {
        "CRACK": {"score": 0.20},
        "CHIP": {"score": 0.15},
        "STAIN": {"score": 0.10},
        "OTHER": {"score": 0.10}
    }
    r7a = engine.fuse_and_resolve(c7a, exp7a)
    print("\n=== Level 7A: Uncertain Low Confidence ===")
    print("Category:", r7a["assigned_category"], "| Status:", r7a["status"], "| Rule:", r7a["rule_triggered"])
    assert r7a["assigned_category"] == "UNCERTAIN_LOW_CONFIDENCE"
    assert r7a["status"] == "NEEDS_HUMAN_REVIEW"
    assert r7a["rule_triggered"] == "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"

    # 8. Level 7B: Normal Surface (A_total=0.15, all scores < 0.35)
    c7b = {"id": "C7B", "A_total": 0.15}
    exp7b = {
        "CRACK": {"score": 0.10},
        "CHIP": {"score": 0.05},
        "STAIN": {"score": 0.08},
        "OTHER": {"score": 0.05}
    }
    r7b = engine.fuse_and_resolve(c7b, exp7b)
    print("\n=== Level 7B: Normal Surface ===")
    print("Category:", r7b["assigned_category"], "| Status:", r7b["status"], "| Rule:", r7b["rule_triggered"])
    assert r7b["assigned_category"] == "NORMAL"
    assert r7b["status"] == "NORMAL"
    assert r7b["rule_triggered"] == "LEVEL_7B_NORMAL_SURFACE"

    # 9. Anti-Veto Test: DINO predicts Normal=0.99, Crack=0.01
    # Physical expert has strong Crack (0.95). DINO cannot veto it!
    c_veto = {"id": "C_VETO", "A_total": 5.0}
    exp_veto = {
        "CRACK": {"score": 0.95},
        "CHIP": {"score": 0.05},
        "STAIN": {"score": 0.05},
        "OTHER": {"score": 0.01}
    }
    dino_veto = {"crack": 0.01, "chip": 0.0, "stain": 0.0, "normal": 0.99}
    r_veto = engine.fuse_and_resolve(c_veto, exp_veto, dino_probs=dino_veto)
    print("\n=== Anti-Veto Test: DINO predicts 99% Normal ===")
    print("Crack Score:", r_veto["fused_scores"]["crack"], "| Category:", r_veto["assigned_category"])
    assert r_veto["assigned_category"] == "CRACK"
    assert r_veto["fused_scores"]["crack"] >= 0.90, f"Expected high crack score, got {r_veto['fused_scores']['crack']}"

    print("\n>>> EvidenceConsensusEngine Unit Test: ALL 7 LEVELS + ANTI-VETO PASSED! <<<")

if __name__ == "__main__":
    test_consensus_engine()
