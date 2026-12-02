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

# Let's inspect test images
# 1. Crack: B1_01_front_crack_00
# 2. Chip (Rim): B1_01_front_chip_00
# 3. Chip (Body): B1_01_front_chip_01
# 4. Stain: B1_01_front_stain_00
# 5. Normal: intact_01_B1_front.png

print("=== CHECKING CHECKPOINT DEFECT_HEAD ===")
print("Classes:", {0: "Normal", 1: "Crack", 2: "Chip", 3: "Stain"})
print("Total parameters:", head.count_parameters())
