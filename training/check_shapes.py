import cv2
im1 = cv2.imread("data/ghost_overlays/B1/front.png")
im2 = cv2.imread("E:/Ceramic_Defect_Benchmark/D1_Standard/B1_01_front_crack_00.png")
print("Ref shape:", im1.shape if im1 is not None else None)
print("Test shape:", im2.shape if im2 is not None else None)
