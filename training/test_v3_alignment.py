import sys, os, torch, cv2
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer
from v3.alignment.coarse_aligner import CoarseAffineAligner
from v3.alignment.quality_gate import AlignmentQualityAssessor

normalizer = CanvasNormalizer(target_size=1024, padding=48)
aligner = CoarseAffineAligner()
assessor = AlignmentQualityAssessor()

# Load Return
ret_path = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png"
ret_bgr, ret_mask, t_info, _ = normalizer.normalize(ret_path)

# Load Reference from profile
prof_path = r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
prof = torch.load(prof_path, map_location="cpu", weights_only=False)
ref_bgr = prof["reference_bgr"]
ref_mask = prof["fg_mask"]

# Align
ref_warped, ref_mask_warped, common_mask, align_meta = aligner.align(
    ref_bgr, ref_mask, ret_bgr, ret_mask
)
print("Alignment Method:", align_meta["method"])
print("Scale:", align_meta["scale"], "Rotation deg:", align_meta["rotation_deg"], "Inliers:", align_meta["inliers"])
print("Common pixels:", align_meta["common_pixels"])

# Evaluate Quality Gate
eval_res = assessor.evaluate(ret_bgr, ret_mask, ref_warped, ref_mask_warped, common_mask)
print("Quality Gate Status:", eval_res["status"])
print("Metrics:", eval_res["metrics"])
print("Flags:", eval_res["flags"])
assert eval_res["metrics"]["hausdorff_dist_px"] < 50.0
assert eval_res["metrics"]["ncc"] > 0.50
print("Alignment Module Test: PASSED!")
