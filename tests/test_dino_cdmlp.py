import torch
import cv2
import numpy as np
import sys

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.classifier import CeramicDefectHead
from torchvision import transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()

ref = cv2.imread(r"C:\Users\Admin\.gemini\antigravity\brain\0be54c72-c011-48ac-8bc0-05b3b2dece32\ref_aligned_rigid.png")
ret = cv2.imread(r"C:\Users\Admin\.gemini\antigravity\brain\0be54c72-c011-48ac-8bc0-05b3b2dece32\truoc_rembg_clean.png")

rgb_ref = cv2.cvtColor(cv2.resize(ref, (448, 448)), cv2.COLOR_BGR2RGB)
rgb_ret = cv2.cvtColor(cv2.resize(ret, (448, 448)), cv2.COLOR_BGR2RGB)

tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

t_ref = tf(rgb_ref).unsqueeze(0).to(device)
t_ret = tf(rgb_ret).unsqueeze(0).to(device)

with torch.no_grad():
    f_ref = backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
    f_ret = backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0)
    f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
    f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True)
    cos_dist = 1.0 - (f_ref * f_ret).sum(dim=-1)

print(f"Cosine distance stats across 1024 patches: min={cos_dist.min().item():.3f}, mean={cos_dist.mean().item():.3f}, max={cos_dist.max().item():.3f}")

head = CeramicDefectHead(384, 4)
head.load_weights(r"C:\Users\Admin\Documents\Module4_AIReturn\models\defect_head.pt", device=device)
head.eval()

delta_f = torch.abs(f_ret - f_ref)
with torch.no_grad():
    logits = head(delta_f)
    probs = torch.softmax(logits, dim=-1)
    preds = torch.argmax(probs, dim=-1)

names = ["Normal", "Crack", "Chip", "Stain"]
print("CD-MLP predictions on all 1024 patches:")
for c in range(4):
    cnt = (preds == c).sum().item()
    print(f"  Class {c} ({names[c]}): count={cnt}")
