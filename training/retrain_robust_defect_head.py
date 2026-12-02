"""
training/retrain_robust_defect_head.py
======================================
Retrains CeramicDefectHead (CD-MLP) with realistic camera-invariance for Class 0 (Normal).
Resolves false positive defect detection on intact ceramics by training the model on:
1. Physical defect vectors (Classes 1: Crack, 2: Chip, 3: Stain) preserved from dataset_features.pt.
2. Realistic camera capture variations for Class 0: Normal (slight sub-pixel / multi-pixel shifts,
   sensor noise, natural illumination shifts across diverse ceramic styles).
"""

import os
import sys
import random
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
sys.path.insert(0, BASE_DIR)
from core.classifier import CeramicDefectHead, CLASS_NAMES

def generate_robust_dataset():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EXTRACT] Initializing DINOv2 backbone on {device}...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
    
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 1. Load existing high-quality physical defect vectors (Classes 1, 2, 3)
    orig_dataset_path = os.path.join(BASE_DIR, "training", "dataset_features.pt")
    orig_data = torch.load(orig_dataset_path, weights_only=False)
    orig_feats = orig_data["features"]
    orig_labels = orig_data["labels"]
    
    defect_mask = orig_labels > 0
    defect_feats = orig_feats[defect_mask]
    defect_labels = orig_labels[defect_mask]
    num_defects = len(defect_labels)
    print(f"[DATA] Loaded {num_defects} existing defect vectors (Classes 1, 2, 3).")
    
    # 2. Extract realistic Normal vectors (Class 0) from reference vases with camera-invariance augmentations
    ghost_dir = os.path.join(BASE_DIR, "data", "ghost_overlays")
    products = [d for d in os.listdir(ghost_dir) if os.path.isdir(os.path.join(ghost_dir, d))]
    
    normal_vectors = []
    print(f"[DATA] Generating camera-invariant Normal samples from {len(products)} vase profiles...")
    
    views = ["front.png", "back.png", "left.png", "right.png"]
    for prod in products:
        prod_dir = os.path.join(ghost_dir, prod)
        for v in views:
            v_path = os.path.join(prod_dir, v)
            if not os.path.exists(v_path):
                continue
            
            im = cv2.imread(v_path, cv2.IMREAD_UNCHANGED)
            if im is None:
                continue
            
            # Prepare base RGBA / BGR
            if len(im.shape) == 3 and im.shape[2] == 4:
                alpha = im[:, :, 3]
                bgr = im[:, :, :3]
            else:
                bgr = im
                alpha = np.any(bgr < 250, axis=2).astype(np.uint8) * 255
            
            clean_ref = bgr.copy()
            clean_ref[alpha < 128] = [255, 255, 255]
            
            # Resize clean reference to 448x448
            ref_448 = cv2.resize(clean_ref, (448, 448), interpolation=cv2.INTER_AREA)
            alpha_448 = cv2.resize(alpha, (448, 448), interpolation=cv2.INTER_NEAREST)
            grid_alpha = cv2.resize(alpha_448, (32, 32), interpolation=cv2.INTER_AREA).flatten()
            valid_patches = [i for i in range(1024) if grid_alpha[i] > 180]
            if not valid_patches:
                continue
            
            # Generate 3 realistic smartphone variations per view:
            # Augmentation A: Sub-pixel translation + slight brightness jitter
            # Augmentation B: 1-2px shift + slight contrast change
            # Augmentation C: Slight sensor noise + subtle color temperature offset
            for aug_type in range(3):
                aug_bgr = clean_ref.copy().astype(np.float32)
                h, w = clean_ref.shape[:2]
                
                if aug_type == 0:
                    # Spatial shift +/- 2 to 4 px
                    dx = random.uniform(-3.0, 3.0)
                    dy = random.uniform(-3.0, 3.0)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    aug_bgr = cv2.warpAffine(aug_bgr, M, (w, h), borderValue=(255, 255, 255))
                    aug_bgr = np.clip(aug_bgr * random.uniform(0.92, 1.08), 0, 255)
                elif aug_type == 1:
                    # Slight rotation +/- 0.8 deg + contrast
                    ang = random.uniform(-0.8, 0.8)
                    M = cv2.getRotationMatrix2D((w/2, h/2), ang, random.uniform(0.98, 1.02))
                    aug_bgr = cv2.warpAffine(aug_bgr, M, (w, h), borderValue=(255, 255, 255))
                    mean_val = np.mean(aug_bgr)
                    aug_bgr = np.clip((aug_bgr - mean_val) * random.uniform(0.94, 1.06) + mean_val, 0, 255)
                else:
                    # Sensor noise + slight white balance shift
                    noise = np.random.normal(0, random.uniform(2.0, 5.0), aug_bgr.shape).astype(np.float32)
                    aug_bgr = np.clip(aug_bgr + noise, 0, 255)
                    # Warm / cool tint
                    aug_bgr[..., 0] = np.clip(aug_bgr[..., 0] * random.uniform(0.96, 1.04), 0, 255)
                    aug_bgr[..., 2] = np.clip(aug_bgr[..., 2] * random.uniform(0.96, 1.04), 0, 255)
                
                aug_448 = cv2.resize(aug_bgr.astype(np.uint8), (448, 448), interpolation=cv2.INTER_AREA)
                
                # Extract DINOv2 feature difference
                rgb_ref = cv2.cvtColor(ref_448, cv2.COLOR_BGR2RGB)
                rgb_aug = cv2.cvtColor(aug_448, cv2.COLOR_BGR2RGB)
                
                t_ref = tf(rgb_ref).unsqueeze(0).to(device)
                t_aug = tf(rgb_aug).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    f_ref = backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
                    f_aug = backbone.get_intermediate_layers(t_aug, n=1)[0].squeeze(0)
                    f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
                    f_aug = f_aug / f_aug.norm(dim=-1, keepdim=True)
                    delta = torch.abs(f_aug - f_ref).cpu()
                
                # Sample 8-12 patches per variation from valid vase area
                sample_k = min(10, len(valid_patches))
                sampled_idxs = random.sample(valid_patches, sample_k)
                for s_idx in sampled_idxs:
                    normal_vectors.append(delta[s_idx])
    
    print(f"[DATA] Extracted {len(normal_vectors)} realistic Normal feature vectors.")
    
    # 3. Add actual clean B22 return patches from cce7ffe0
    b22_clean_path = os.path.join(BASE_DIR, "uploads", "cce7ffe0", "customer_front_processed.png")
    b22_ref_path = os.path.join(BASE_DIR, "data", "references", "B22", "front.png")
    if os.path.exists(b22_clean_path) and os.path.exists(b22_ref_path):
        b22_ret = cv2.imread(b22_clean_path)
        b22_ref = cv2.imread(b22_ref_path)
        if b22_ret is not None and b22_ref is not None:
            rgb_b22_ret = cv2.cvtColor(cv2.resize(b22_ret, (448, 448)), cv2.COLOR_BGR2RGB)
            rgb_b22_ref = cv2.cvtColor(cv2.resize(b22_ref, (448, 448)), cv2.COLOR_BGR2RGB)
            with torch.no_grad():
                f1 = backbone.get_intermediate_layers(tf(rgb_b22_ret).unsqueeze(0).to(device), n=1)[0].squeeze(0)
                f2 = backbone.get_intermediate_layers(tf(rgb_b22_ref).unsqueeze(0).to(device), n=1)[0].squeeze(0)
                f1 = f1 / f1.norm(dim=-1, keepdim=True)
                f2 = f2 / f2.norm(dim=-1, keepdim=True)
                d_b22 = torch.abs(f1 - f2).cpu()
                # Sample 100 patches from B22 clean return
                for p_i in random.sample(range(1024), 100):
                    normal_vectors.append(d_b22[p_i])
    
    # Balance Normal samples to match total defect count (~1822)
    random.shuffle(normal_vectors)
    target_norm_count = num_defects // 3  # ~608 samples per class to maintain 1:1:1:1 balance
    normal_vectors = normal_vectors[:target_norm_count]
    
    norm_tensor = torch.stack(normal_vectors, dim=0)
    norm_labels = torch.zeros(len(normal_vectors), dtype=torch.long)
    print(f"[DATA] Final balanced dataset: Normal={len(norm_labels)}, Defects={len(defect_labels)}")
    
    final_feats = torch.cat([norm_tensor, defect_feats], dim=0)
    final_labels = torch.cat([norm_labels, defect_labels], dim=0)
    
    return final_feats, final_labels

def train_model(features, labels, output_paths, epochs=30, batch_size=32, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_samples = len(labels)
    indices = np.arange(num_samples)
    
    train_indices = []
    val_indices = []
    for c in range(4):
        c_idxs = indices[labels.numpy() == c]
        np.random.shuffle(c_idxs)
        n_train = int(len(c_idxs) * 0.8)
        train_indices.extend(c_idxs[:n_train])
        val_indices.extend(c_idxs[n_train:])
        
    np.random.shuffle(train_indices)
    np.random.shuffle(val_indices)
    
    train_loader = DataLoader(TensorDataset(features[train_indices], labels[train_indices]), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(features[val_indices], labels[val_indices]), batch_size=batch_size, shuffle=False)
    
    model = CeramicDefectHead(in_features=384, num_classes=4, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    print("\n[TRAIN] Training CeramicDefectHead (CD-MLP)...")
    best_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            correct += (out.argmax(dim=-1) == y).sum().item()
            total += len(y)
        
        scheduler.step()
        train_acc = correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                val_loss += loss.item() * len(y)
                v_correct += (out.argmax(dim=-1) == y).sum().item()
                v_total += len(y)
        val_acc = v_correct / v_total
        
        if val_acc > best_acc:
            best_acc = val_acc
            for p in output_paths:
                model.save_weights(p)
                
        if ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs} | Train Loss: {train_loss/total:.4f} Acc: {train_acc*100:.1f}% | Val Loss: {val_loss/v_total:.4f} Acc: {val_acc*100:.1f}% | Best Val: {best_acc*100:.1f}%")

    print(f"\n[DONE] Retraining complete! Best Val Accuracy: {best_acc*100:.2f}%")
    print(f"[SAVED] Updated model saved to: {output_paths}")

if __name__ == "__main__":
    t0 = time.time()
    feats, labels = generate_robust_dataset()
    out_models = [
        os.path.join(BASE_DIR, "models", "defect_head.pt"),
        os.path.join(BASE_DIR, "training", "defect_head.pt")
    ]
    train_model(feats, labels, out_models, epochs=30)
    print(f"[TIME] Total elapsed: {time.time() - t0:.1f}s")
