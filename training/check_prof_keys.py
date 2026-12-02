import cv2

ref_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\references\B1\front.png"
img = cv2.imread(ref_p, cv2.IMREAD_UNCHANGED)
print("front.png shape:", img.shape if img is not None else None)
