import subprocess
import cv2

cmd = "git show HEAD:data/ghost_overlays/B1/truoc_nb.png"
res = subprocess.run(cmd, shell=True, capture_output=True, cwd=r"C:\Users\Admin\Documents\Module4_AIReturn")
with open("test_git_truoc_nb.png", "wb") as f:
    f.write(res.stdout)

im = cv2.imread("test_git_truoc_nb.png", cv2.IMREAD_UNCHANGED)
print("Git HEAD truoc_nb shape:", im.shape if im is not None else None)
