"""
training/experiments_v3d/build_freeze_manifest_v3d.py
=====================================================
Builds cryptographic freeze manifest for V3-D Alignment Foundation.
"""

import os
import sys
import hashlib
import json
import time
import subprocess

def sha256_file(p):
    if not os.path.exists(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=r"C:\Users\Admin\Documents\Module4_AIReturn"
        ).decode().strip()
    except Exception:
        git_hash = "N/A"

    manifest = {
        "manifest_name": "V3-D Alignment Foundation Freeze Manifest",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_hash,
        "alignment_foundation_specification": {
            "method": "Method A (Unified Preprocessing Normalizer + Similarity 4-DoF Transform)",
            "normalizer": {
                "class": "UnifiedNormalizer",
                "rules": "identical foreground segmentation (gray < 250), tight bbox crop, proportional aspect-ratio preserving scaling, canvas centering",
                "canvas_size": 1024,
                "padding": 48
            },
            "aligner": {
                "class": "align_similarity_4dof",
                "engine": "cv2.estimateAffinePartial2D (4-DoF isotropic scale, rotation, translation)",
                "ransacReprojThreshold": 5.0,
                "min_inliers": 8
            },
            "quality_gate": {
                "class": "AlignmentQualityAssessor",
                "tau_hausdorff": 15.0
            }
        },
        "source_code_hashes": {
            "training/experiments_v3d/test_alignment_methods.py": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\training\experiments_v3d\test_alignment_methods.py"),
            "training/experiments_v3d/deep_dive_b17_proposals.py": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\training\experiments_v3d\deep_dive_b17_proposals.py"),
            "training/experiments_v3d/audit_4_discrepancies.py": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\training\experiments_v3d\audit_4_discrepancies.py")
        },
        "frozen_one_shot_baseline_hashes": {
            "training/run_blind_test_v3c.py": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\training\run_blind_test_v3c.py"),
            "eval_results/blind_test_v3c_final_summary.json": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\blind_test_v3c_final_summary.json"),
            "eval_results/freeze_manifest_v3c_config4.json": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\freeze_manifest_v3c_config4.json")
        },
        "output_results_hashes": {
            "eval_results/v3d_alignment_research_results.json": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3d_alignment_research_results.json"),
            "eval_results/b17_proposals_forensic.json": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\b17_proposals_forensic.json"),
            "eval_results/reconciliation_4_cases.json": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\reconciliation_4_cases.json")
        },
        "reference_assets_hashes": {
            "B13": {
                "front": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B13\front.png"),
                "back": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B13\back.png"),
                "left": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B13\left.png"),
                "right": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B13\right.png")
            },
            "B15": {
                "front": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B15\front.png"),
                "back": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B15\back.png"),
                "left": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B15\left.png"),
                "right": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B15\right.png")
            },
            "B17": {
                "front": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B17\front.png"),
                "back": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B17\back.png"),
                "left": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B17\left.png"),
                "right": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B17\right.png")
            },
            "B19": {
                "front": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B19\front.png"),
                "back": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B19\back.png"),
                "left": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B19\left.png"),
                "right": sha256_file(r"C:\Users\Admin\Documents\Module4_AIReturn\data\ghost_overlays\B19\right.png")
            }
        },
        "replication_command": "& \"C:\\Users\\Admin\\Documents\\Module4-main\\.venv\\Scripts\\python.exe\" \"C:\\Users\\Admin\\Documents\\Module4_AIReturn\\training\\experiments_v3d\\test_alignment_methods.py\""
    }

    out_p = r"C:\Users\Admin\Documents\Module4_AIReturn\eval_results\freeze_manifest_v3d_alignment_foundation.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    manifest_sha = sha256_file(out_p)
    print(f"Manifest written successfully to: {out_p}")
    print(f"Manifest SHA256: {manifest_sha}")

if __name__ == "__main__":
    main()
