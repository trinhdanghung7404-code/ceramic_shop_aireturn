import os
import sys
import cv2
import numpy as np
import torch
from torchvision import transforms

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.classifier import CeramicDefectHead

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = os.path.join(BASE_DIR, "models", "defect_head.pt")
head = CeramicDefectHead(in_features=384, num_classes=4)
head.load_weights(model_path, device=str(device))
head.to(device).eval()

# Load DINOv2
backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

img_path = os.path.join(BASE_DIR, "uploads", "66379f44", "customer_front_processed.png")
im = cv2.imread(img_path)
prof = torch.load(os.path.join(BASE_DIR, "data", "profiles", "B22_01_front_profile.pt"), map_location="cpu", weights_only=False)
ref = cv2.resize(prof["reference_bgr"], (im.shape[1], im.shape[0]))

rgb_ret = cv2.cvtColor(cv2.resize(im, (448, 448)), cv2.COLOR_BGR2RGB)
rgb_ref = cv2.cvtColor(cv2.resize(ref, (448, 448)), cv2.COLOR_BGR2RGB)

with torch.no_grad():
    t_ret = tf(rgb_ret).unsqueeze(0).to(device)
    t_ref = tf(rgb_ref).unsqueeze(0).to(device)
    f_ret = backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0)
    f_ref = backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
    f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True)
    f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
    delta_f = torch.abs(f_ret - f_ref) # (1024, 384)

# Bounding box of red thread in 1024x1024: [254..792, 623..921]
# Map to 32x32 patches:
# x: 254/1024*32 ~ 8, 792/1024*32 ~ 24.
# y: 623/1024*32 ~ 19, 921/1024*32 ~ 28.
print("=== CD-MLP PREDICTIONS ON RED THREAD PATCHES ===")
classes = ["Normal", "Crack", "Chip", "Stain"]

thread_patches = []
for r in range(19, 29):
    for c in range(8, 25):
        p_idx = r * 32 + c
        vec = delta_f[p_idx].unsqueeze(0)
        with torch.no_grad():
            logits = head(vec)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            pred = np.argmax(probs)
            if probs[0] < 0.5: # Anomaly / Defect
                thread_patches.append((r, c, pred, probs))

print(f"Total patches evaluated in thread region: {10*17} = 170")
print(f"Patches detected as DEFECT (P_Normal < 0.5): {len(thread_patches)}/{170}")
counts = {0: 0, 1: 0, 2: 0, 3: 0}
for r, c, pred, probs in thread_patches:
    counts[pred] += 1
print(f"Defect class distribution: Crack={counts[1]}, Chip={counts[2]}, Stain={counts[3]}")
