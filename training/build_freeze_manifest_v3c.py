"""
training/build_freeze_manifest_v3c.py
=====================================
Builds comprehensive cryptographic SHA256 Freeze Manifest for V3-C Config 4.
Collects hashes of all pipeline components, experts, configs, profiles, manifests,
inference results, and execution environment specs.
"""

import os
import sys
import json
import hashlib
import platform
import torch
import cv2
import numpy as np

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"

def sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    manifest = {
        "metadata": {
            "title": "Phase V3-C Config 4 Formal Freeze Manifest",
            "date": "2026-11-17",
            "scope": "Research Freeze Candidate - Reference Inspection Pipeline",
            "status": "FROZEN_ONE_SHOT"
        },
        "environment": {
            "os": platform.platform(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "python_executable": sys.executable,
            "cpu_count": os.cpu_count()
        },
        "execution_command": (
            r'& "C:\Users\Admin\Documents\Module4-main\.venv\Scripts\python.exe" '
            r'C:\Users\Admin\Documents\Module4_AIReturn\training\run_blind_test_v3c.py'
        ),
        "source_code_modules": {},
        "runner_scripts": {},
        "config_parameters": {
            "name": "Config 4",
            "canvas_size": 1024,
            "canvas_padding": 48,
            "sift_nfeatures": 2500,
            "tau_hausdorff": 15.0,
            "tau_ncc": 0.70,
            "tau_gdc": 0.65,
            "quota_tier1_max": 35,
            "quota_rim": 8,
            "quota_body": 12,
            "quota_base": 5,
            "crack_weights": {"mu1_dep": 0.35, "mu2_groove": 0.25, "mu3_skel": 0.25, "mu4_theta": 0.15},
            "chip_weights_boundary": {"nu1_deficit": 0.40, "nu2_tangent": 0.30, "nu3_rough": 0.15, "nu4_spec": 0.15},
            "chip_formula_surface": "min(0.20, 0.20 * s_rough + 0.20 * s_specular)",
            "other_expert_mode": "Standby (S_other = 0.0526)",
            "platt_parameters": {"lambda_k": 6.0, "gamma_k": -3.0},
            "consensus_mode": "Decoupled (Level 7B Normal triggers when top1 < 0.35 and align == OPTIMAL)",
            "alignment_fail_safe": "Active (downgrades CONFIRMED to REVIEW when ALIGNMENT_DEGRADED)"
        },
        "profiles": {},
        "reference_images": {},
        "manifests": {},
        "inference_and_eval_artifacts": {}
    }

    # 1. Source code modules
    modules = [
        "v3/__init__.py",
        "v3/pipeline_v3.py",
        "v3/pipeline_v3_b.py",
        "v3/alignment/__init__.py",
        "v3/alignment/coarse_aligner.py",
        "v3/alignment/quality_gate.py",
        "v3/preprocess/__init__.py",
        "v3/preprocess/normalizer.py",
        "v3/proposal/__init__.py",
        "v3/proposal/energy_field.py",
        "v3/proposal/proposer.py",
        "v3/proposal/quota_manager.py",
        "v3/experts/__init__.py",
        "v3/experts/crack.py",
        "v3/experts/chip.py",
        "v3/experts/stain.py",
        "v3/experts/other.py",
        "v3/fusion/__init__.py",
        "v3/fusion/consensus.py"
    ]
    for m in modules:
        fp = os.path.join(BASE_DIR, m)
        manifest["source_code_modules"][m] = sha256(fp)

    # 2. Runner scripts
    runners = [
        "training/run_blind_test_v3c.py",
        "training/clean_freeze_simulation_v3c.py"
    ]
    for r in runners:
        fp = os.path.join(BASE_DIR, r)
        manifest["runner_scripts"][r] = sha256(fp)

    # 3. Profiles & Reference images for 4 Blind SKUs
    for sku in ["B13", "B15", "B17", "B19"]:
        manifest["profiles"][sku] = {}
        manifest["reference_images"][sku] = {}
        for num, view in [("01", "front"), ("02", "back"), ("03", "left"), ("04", "right")]:
            prof_file = f"data/profiles/{sku}_{num}_{view}_profile.pt"
            ref_file = f"data/ghost_overlays/{sku}/{view}.png"
            manifest["profiles"][sku][f"{num}_{view}"] = sha256(os.path.join(BASE_DIR, prof_file))
            manifest["reference_images"][sku][view] = sha256(os.path.join(BASE_DIR, ref_file))

    # 4. Manifest files
    manifest_files = [
        "eval_results/profile_verification_manifest.json",
        "eval_results/blind_test_input_manifest.json",
        "eval_results/blind_test_gt_key.json"
    ]
    for mf in manifest_files:
        fp = os.path.join(BASE_DIR, mf)
        manifest["manifests"][mf] = sha256(fp)

    # 5. Inference & Eval Artifacts
    eval_files = [
        "eval_results/clean_freeze_simulation_v3c.json",
        "eval_results/blind_test_raw_predictions.json",
        "eval_results/auxiliary_tier2_normal_raw_predictions.json",
        "eval_results/blind_test_v3c_final_summary.json"
    ]
    for ef in eval_files:
        fp = os.path.join(BASE_DIR, ef)
        manifest["inference_and_eval_artifacts"][ef] = sha256(fp)

    out_path = os.path.join(BASE_DIR, "eval_results", "freeze_manifest_v3c_config4.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved complete Freeze Manifest to: {out_path}")
    print(f"Freeze Manifest SHA256: {sha256(out_path)}")

if __name__ == "__main__":
    main()
