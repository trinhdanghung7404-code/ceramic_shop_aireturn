"""
Unit test for V3-B Inspection Pipeline.
Tests end-to-end execution on sample defect and intact images.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3 import ReferencePipelineV3B

def test_pipeline_v3_b():
    pipeline = ReferencePipelineV3B(
        profiles_dir=r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles"
    )

    test_cases = [
        {
            "img": r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png",
            "prof": r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt",
            "name": "B1_01_front_crack_00"
        },
        {
            "img": r"E:\Ceramic_Defect_Benchmark\D1_Standard\B10_01_front_chip_00.png",
            "prof": r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B10_01_front_profile.pt",
            "name": "B10_01_front_chip_00"
        }
    ]

    for tc in test_cases:
        print(f"\n--- Testing Pipeline V3-B on {tc['name']} ---")
        res = pipeline.inspect_return(tc["img"], tc["prof"])

        print("Alignment Status:", res["alignment"]["status"])
        print("Metrics:", res["alignment"]["metrics"])
        print("Anomaly Field Max Energy:", res["anomaly_field_stats"]["max_energy"])
        print("Total Raw Proposals:", res["proposals"]["total_raw_proposals"])
        print("Primary Proposals Count:", res["proposals"]["primary_count"])
        print("Reserve Pool Count:", res["proposals"]["reserve_count"])
        print("Recovery Triggered:", res["recovery_status"]["triggered"])

        assert res["proposals"]["primary_count"] <= 60, "Primary quota overflowed 60!"
        assert res["alignment"]["status"] in [
            "ALIGNMENT_OPTIMAL", "ALIGNMENT_INTERIOR_DRIFT", "ALIGNMENT_DEGRADED"
        ]

        # Verify raw bbox projection
        for p in res["proposals"]["primary_proposals"]:
            assert "bbox_raw" in p
            assert len(p["bbox_raw"]) == 4

        print(f"Sample Primary Proposal [0]:", res["proposals"]["primary_proposals"][0] if res["proposals"]["primary_count"] > 0 else "None")

    print("\n>>> Pipeline V3-B Integration Test: ALL CHECKS PASSED! <<<")

if __name__ == "__main__":
    test_pipeline_v3_b()
