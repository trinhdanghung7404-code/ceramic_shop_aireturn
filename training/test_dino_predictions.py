import os
import sys
import torch
import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.classifier import CeramicDefectHead
from core.preprocessor import clean_rembg_image

head = CeramicDefectHead()
head.load_weights(r"C:\Users\Admin\Documents\Module4_AIReturn\models\defect_head.pt")
head.eval()

# Load DINOv2 backbone
os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"
backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github")
backbone.eval()

from torchvision import transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

prof_p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\profiles\B1_01_front_profile.pt"
prof = torch.load(prof_p, map_location="cpu", weights_only=False)
ref_bgr = prof["reference_bgr"]

test_cases = [
    ("Crack", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_crack_00.png", [311, 4, 54, 181]),
    ("Chip_Rim", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_00.png", [358, 5, 44, 34]),
    ("Chip_Body", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_chip_01.png", [395, 495, 45, 35]),
    ("Stain", r"E:\Ceramic_Defect_Benchmark\D1_Standard\B1_01_front_stain_00.png", [266, 680, 52, 60]),
    ("Normal", r"C:\Users\Admin\Documents\Module4_AIReturn\data\intact_30_benchmark\intact_01_B1_front.png", None)
]

for name, p, gt_box in test_cases:
    ret_bgr = clean_rembg_image(p, target_size=1024)
    # Resize to 448x448
    rgb_ret = cv2.cvtColor(cv2.resize(ret_bgr, (448, 448)), cv2.COLOR_BGR2RGB)
    rgb_ref = cv2.cvtColor(cv2.resize(ref_bgr, (448, 448)), cv2.COLOR_BGR2RGB)
    
    t_ret = transform(rgb_ret).unsqueeze(0)
    t_ref = transform(rgb_ref).unsqueeze(0)
    
    with torch.no_grad():
        f_ret = backbone.get_intermediate_layers(t_ret, n=1)[0].squeeze(0) # (1024, 384)
        f_ref = backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
        f_ret = f_ret / f_ret.norm(dim=-1, keepdim=True)
        f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
        delta_f = torch.abs(f_ret - f_ref) # (1024, 384)
        
        logits = head(delta_f) # (1024, 4)
        probs = torch.softmax(logits, dim=-1) # (1024, 4)
        
    print(f"\n--- Case: {name} ---")
    # Check max probability of defect classes across all patches
    max_crack_prob = float(probs[:, 1].max())
    max_chip_prob = float(probs[:, 2].max())
    max_stain_prob = float(probs[:, 3].max())
    print(f"Max probs across canvas: Crack={max_crack_prob:.3f}, Chip={max_chip_prob:.3f}, Stain={max_stain_prob:.3f}")
    
    # If GT box exists, check probability specifically inside GT patch
    if gt_box:
        gx, gy, gw, gh = gt_box
        # Map 628x924 to 448x448 approximately (scaled to 1024 canvas then to 448)
        # vase bbox in 1024 is around [197, 48, 629, 926]
        cx_448 = int((197 + gx + gw/2.0) * (448.0 / 1024.0))
        cy_448 = int((48 + gy + gh/2.0) * (448.0 / 1024.0))
        c_idx = max(0, min(31, cx_448 // 14))
        r_idx = max(0, min(31, cy_448 // 14))
        p_idx = r_idx * 32 + c_idx
        
        gt_probs = [round(float(x), 4) for x in probs[p_idx]]
        pred_c = int(torch.argmax(probs[p_idx]))
        print(f"GT Patch ({r_idx}, {c_idx}) Probs [Norm, Crack, Chip, Stain]: {gt_probs} -> Pred: {pred_c} ({head.num_classes})")
