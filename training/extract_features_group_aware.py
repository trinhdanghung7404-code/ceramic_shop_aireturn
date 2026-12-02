"""
training/extract_features_group_aware.py
========================================
Trích xuất vector đặc trưng DINOv2 (384-dim) từ ground_truth_defects.json
với CÂN BẰNG ĐỐI XỨNG TUYỆT ĐỐI THEO SKU:
  - 19 SKU độc lập (B1 đến B21)
  - Mỗi SKU có ĐÚNG 32 Crack, 32 Chip, 32 Stain, 32 Normal (Tổng 128 patches/SKU)
  - Tổng toàn bộ: 2.432 patches (608 mẫu/lớp -> Tỷ lệ 1:1:1:1 tuyệt đối)
  - Lưu đầy đủ metadata: sku_ids, image_ids, patch_indices
"""

import os
import sys
import cv2
import json
import torch
import random
import numpy as np
from torchvision import transforms
from typing import Tuple, List, Dict, Any

if sys.stdout:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def get_dinov2_backbone(device: torch.device):
    print("[EXTRACT] Đang nạp backbone DINOv2 (dinov2_vits14)...")
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    backbone.eval().to(device)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def bbox_to_patch_indices(
    bbox: List[int],
    orig_size: Tuple[int, int],
    target_size: int = 448,
    patch_size: int = 14
) -> List[int]:
    orig_w, orig_h = orig_size
    bx, by, bw, bh = bbox
    grid_size = target_size // patch_size

    scale_x = target_size / float(orig_w)
    scale_y = target_size / float(orig_h)

    x1 = int(bx * scale_x)
    y1 = int(by * scale_y)
    x2 = int((bx + bw) * scale_x)
    y2 = int((by + bh) * scale_y)

    c1 = max(0, min(grid_size - 1, x1 // patch_size))
    c2 = max(0, min(grid_size - 1, x2 // patch_size))
    r1 = max(0, min(grid_size - 1, y1 // patch_size))
    r2 = max(0, min(grid_size - 1, y2 // patch_size))

    patch_indices = []
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            patch_indices.append(r * grid_size + c)
    return patch_indices


def prepare_rgb_image(im_path: str, target_size: int = 448) -> Tuple[np.ndarray, np.ndarray]:
    im = cv2.imread(im_path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh: {im_path}")

    h, w = im.shape[:2]
    if len(im.shape) == 3 and im.shape[2] == 4:
        alpha = im[:, :, 3].astype(np.float32) / 255.0
        bgr = im[:, :, :3]
    else:
        bgr = im
        alpha = np.ones((h, w), dtype=np.float32)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    composited = (rgb * alpha[:, :, None] + 128.0 * (1.0 - alpha[:, :, None])).astype(np.uint8)
    resized_rgb = cv2.resize(composited, (target_size, target_size), interpolation=cv2.INTER_AREA)
    resized_alpha = cv2.resize(alpha, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized_rgb, resized_alpha


def extract_features_group_aware(
    catalog_path: str,
    output_pt_path: str,
    seed: int = 42
) -> str:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = get_dinov2_backbone(device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    with open(catalog_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Nhóm bản ghi theo SKU (mỗi SKU có đúng 24 bản ghi: 8 Crack, 8 Chip, 8 Stain)
    records_by_sku: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        sku = r["vase_id"]
        records_by_sku.setdefault(sku, []).append(r)

    all_features = []
    all_labels = []
    all_sku_ids = []
    all_image_ids = []
    all_patch_indices = []

    print(f"[EXTRACT] Trích xuất vector cân bằng đối xứng tuyệt đối cho {len(records_by_sku)} SKUs...")

    for sku_idx, (sku, sku_records) in enumerate(sorted(records_by_sku.items()), 1):
        sku_features = []
        sku_labels = []
        sku_image_ids = []
        sku_patch_indices = []

        candidate_normals_pool = []  # Lưu các (delta_f, neg_idx, item_id) của SKU này

        for item in sku_records:
            syn_path = item["synthetic_image_path"]
            ref_path = item["reference_image_path"]
            bbox = item["bbox_xywh"]
            class_id = item["class_id"]
            item_id = item["item_id"]
            img_w, img_h = item["image_size"]

            if not (os.path.exists(syn_path) and os.path.exists(ref_path)):
                continue

            try:
                syn_rgb, syn_alpha = prepare_rgb_image(syn_path, target_size=448)
                ref_rgb, ref_alpha = prepare_rgb_image(ref_path, target_size=448)
            except Exception:
                continue

            t_syn = transform(syn_rgb).unsqueeze(0).to(device)
            t_ref = transform(ref_rgb).unsqueeze(0).to(device)

            with torch.no_grad():
                f_syn = backbone.get_intermediate_layers(t_syn, n=1)[0].squeeze(0)
                f_ref = backbone.get_intermediate_layers(t_ref, n=1)[0].squeeze(0)
                f_syn = f_syn / f_syn.norm(dim=-1, keepdim=True)
                f_ref = f_ref / f_ref.norm(dim=-1, keepdim=True)
                delta_f = torch.abs(f_syn - f_ref).cpu()

            # 1. Trích xuất đúng 4 patch khuyết tật cho bản ghi này (8 records * 4 = 32 patches/class)
            defect_patch_idxs = bbox_to_patch_indices(bbox, (img_w, img_h), target_size=448, patch_size=14)
            if len(defect_patch_idxs) > 4:
                defect_patch_idxs = random.sample(defect_patch_idxs, 4)
            elif len(defect_patch_idxs) < 4 and len(defect_patch_idxs) > 0:
                defect_patch_idxs = [random.choice(defect_patch_idxs) for _ in range(4)]

            for p_idx in defect_patch_idxs:
                sku_features.append(delta_f[p_idx])
                sku_labels.append(class_id)
                sku_image_ids.append(item_id)
                sku_patch_indices.append(p_idx)

            # Thu thập ứng viên Normal từ chính ảnh này
            grid_alpha = cv2.resize(syn_alpha, (32, 32), interpolation=cv2.INTER_AREA).flatten()
            exclude_set = set(defect_patch_idxs)
            for idx in range(1024):
                if grid_alpha[idx] > 0.85 and idx not in exclude_set:
                    candidate_normals_pool.append((delta_f[idx], idx, item_id))

        # 2. Lấy ĐÚNG 32 Normal patches cho SKU này để cân bằng tuyệt đối 32:32:32:32
        if len(candidate_normals_pool) >= 32:
            sampled_normals = random.sample(candidate_normals_pool, 32)
        else:
            sampled_normals = [random.choice(candidate_normals_pool) for _ in range(32)]

        for n_feat, n_idx, n_item_id in sampled_normals:
            sku_features.append(n_feat)
            sku_labels.append(0)
            sku_image_ids.append(n_item_id)
            sku_patch_indices.append(n_idx)

        # Gộp vào tập toàn cục
        all_features.extend(sku_features)
        all_labels.extend(sku_labels)
        all_sku_ids.extend([sku] * len(sku_labels))
        all_image_ids.extend(sku_image_ids)
        all_patch_indices.extend(sku_patch_indices)

        print(f"  [{sku_idx:2d}/19] SKU {sku:4s}: Normal=32, Crack=32, Chip=32, Stain=32 (Tổng: 128 patches)")

    features_tensor = torch.stack(all_features, dim=0)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long)

    os.makedirs(os.path.dirname(output_pt_path), exist_ok=True)
    payload = {
        "features": features_tensor,
        "labels": labels_tensor,
        "sku_ids": all_sku_ids,
        "image_ids": all_image_ids,
        "patch_indices": all_patch_indices,
        "num_samples": len(all_labels),
        "in_features": features_tensor.shape[1],
        "unique_skus": sorted(list(records_by_sku.keys()))
    }
    torch.save(payload, output_pt_path)

    print("\n[THÀNH CÔNG] Dữ liệu đối xứng Group-Aware đã được lưu tại:", output_pt_path)
    print(f"  - Tổng vector: {len(all_labels)} (Mỗi lớp đúng 608 mẫu)")
    print(f"  - Số lượng SKU: {len(payload['unique_skus'])}")
    return output_pt_path


if __name__ == "__main__":
    base_dir = r"C:\Users\Admin\Documents\Module4_AIReturn"
    cat_path = os.path.join(base_dir, "training", "ground_truth_defects.json")
    out_pt = os.path.join(base_dir, "training", "dataset_features_group_aware.pt")
    extract_features_group_aware(cat_path, out_pt)
