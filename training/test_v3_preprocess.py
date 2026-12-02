import sys, os
sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from v3.preprocess.normalizer import CanvasNormalizer, canvas_bbox_to_raw, raw_bbox_to_canvas

normalizer = CanvasNormalizer(target_size=1024, padding=48)
test_img_path = r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png"

canvas_bgr, canvas_mask, t_info, raw_bgr = normalizer.normalize(test_img_path)
print("Normalized success:", canvas_bgr is not None)
print("Canvas BGR shape:", canvas_bgr.shape, "dtype:", canvas_bgr.dtype)
print("Canvas Mask shape:", canvas_mask.shape, "Nonzero pixels:", (canvas_mask > 0).sum())
print("t_info:", t_info)

# Test coordinate reversibility
test_raw_box = [150, 200, 80, 120]
can_box = raw_bbox_to_canvas(test_raw_box, t_info)
rev_box = canvas_bbox_to_raw(can_box, t_info)
print("Original Raw Box:", test_raw_box)
print("Canvas Box:      ", can_box)
print("Reversed Raw Box:", rev_box)
assert abs(test_raw_box[0] - rev_box[0]) <= 1 and abs(test_raw_box[1] - rev_box[1]) <= 1
print("Coordinate Reversibility Test: PASSED!")
