"""
benchmarks/eval_m5_proposed_cdmlp.py
====================================
MÔ HÌNH M5: DINOv2 + Photometric Glare Gate + CD-MLP (Mô hình Đề xuất của Luận văn)
Đặc tả kỹ thuật:
- Không gian đặc trưng: Vi sai đặc trưng token tuyệt đối Delta f (384-dim)
- Cơ chế lọc tiền xử lý: Cổng quang học Photometric Glare Gate triệt tiêu lóa sáng men bóng
- Kiến trúc phân loại: 3-Layer Dense Bottleneck MLP (384 -> 128 -> 32 -> 4)
- Số tầng huấn luyện: 3 Layers
- Số tham số học: 53,860 tham số
- Bộ tối ưu: AdamW (lr=1e-3) + Cosine Annealing Decay (25 Epochs)
- Dung lượng bộ nhớ: ~84.2 MB (DINOv2 Frozen) + ~0.21 MB (215 KB CD-MLP Head)
"""

import os
import sys

# 1. BẢO VỆ Ổ C: Cấu hình biến môi trường TRƯỚC TIÊN khi nạp bất kỳ thư viện AI nào
BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"
CACHE_DIR = os.path.join(BENCHMARK_ROOT, "cache")
TORCH_CACHE = os.path.join(CACHE_DIR, "torch")
HF_CACHE = os.path.join(CACHE_DIR, "huggingface")

os.environ["TORCH_HOME"] = TORCH_CACHE
os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = os.path.join(HF_CACHE, "hub")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
from typing import Dict, Any, List, Tuple

# Import bộ công cụ chuẩn hóa chung
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from common_eval import (
    load_scenario_ground_truth,
    extract_eval_patches_for_item,
    compute_comprehensive_metrics,
    print_model_academic_report,
    save_benchmark_result,
    SCENARIO_NAMES,
    CACHE_DIR
)

# Nạp kiến trúc CeramicDefectHead gốc từ module training/model.py
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
from training.model import CeramicDefectHead


def check_photometric_glare(patch_rgb: np.ndarray) -> bool:
    """
    Photometric Glare Gate: Kiểm tra đặc trưng quang học vật lý của đốm lóa trên men gốm:
    1. Vùng tâm lóa bão hòa cảm biến: Max RGB > 235
    2. Độ bão hòa màu cực thấp (trắng gắt phản xạ nguồn sáng): Saturation < 40 trong HSV
    3. Không chứa rãnh nứt tối sâu (val < 65)
    4. Không bị nhuộm sắc tố màu (stain)
    """
    if patch_rgb is None or patch_rgb.size == 0:
        return False

    max_val = np.max(patch_rgb)
    if max_val < 235:
        return False

    hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Vùng chói sáng trắng có saturation rất thấp và value rất cao
    glare_pixels = (val > 230) & (sat < 40)
    glare_ratio = np.sum(glare_pixels) / float(patch_rgb.shape[0] * patch_rgb.shape[1])

    if glare_ratio <= 0.08:
        return False

    # Nếu có rãnh nứt tối (dark fracture line) thì đây là vết nứt, không phải lóa quang học thuần túy
    if np.any(val < 65):
        return False

    # Nếu vùng có sắc độ màu cao thì là vết ố
    if np.mean(sat) > 60:
        return False

    return True


def get_dinov2_backbone(device: torch.device):
    """Nạp DINOv2 ViT-S/14 từ cache ổ E:"""
    backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    backbone.eval().to(device)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def run_benchmark():
    print("=" * 80)
    print(" BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH M5: DINOv2 + GLARE GATE + CD-MLP (ĐỀ XUẤT)")
    print("=" * 80)

    device = torch.device("cpu")
    backbone = get_dinov2_backbone(device)

    # Nạp trọng số CD-MLP đã huấn luyện 25 Epochs
    weights_path = os.path.join(root_dir, "training", "defect_head.pt")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(CACHE_DIR, "models", "defect_head.pt")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Không tìm thấy file trọng số CD-MLP: {weights_path}")

    print(f"[MODEL] Đang nạp trọng số CD-MLP từ: {weights_path}")
    mlp_head = CeramicDefectHead(in_features=384, num_classes=4, dropout=0.2).to(device)
    mlp_head.load_weights(weights_path, device="cpu")
    mlp_head.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    scenario_metrics = {}
    cached_ref_features = {}
    cached_ref_alphas = {}
    cached_ref_rgbs = {}

    for sc_id in ["D1", "D2", "D3", "D4", "D5"]:
        print(f"\n[TIẾN TRÌNH] Đang đánh giá trên kịch bản {SCENARIO_NAMES[sc_id]}...", flush=True)
        records = load_scenario_ground_truth(sc_id)

        y_true = []
        y_pred = []
        latencies = []

        for item in records:
            test_path = item["image_path"]
            ref_path = item["reference_image_path"]

            if not (os.path.exists(test_path) and os.path.exists(ref_path)):
                continue

            # Cache đặc trưng ảnh tham chiếu (19 bình)
            if ref_path not in cached_ref_features:
                im_ref = cv2.imread(ref_path, cv2.IMREAD_UNCHANGED)
                if im_ref is not None:
                    if im_ref.shape[2] == 4:
                        alpha = cv2.resize(im_ref[:, :, 3], (448, 448))
                        rgb = cv2.resize(cv2.cvtColor(im_ref[:, :, :3], cv2.COLOR_BGR2RGB), (448, 448))
                    else:
                        rgb = cv2.resize(cv2.cvtColor(im_ref, cv2.COLOR_BGR2RGB), (448, 448))
                        alpha = np.ones((448, 448), dtype=np.uint8) * 255
                    cached_ref_alphas[ref_path] = alpha
                    cached_ref_rgbs[ref_path] = rgb
                    r_tensor = transform(rgb).unsqueeze(0).to(device)
                    with torch.no_grad():
                        f_r = backbone.get_intermediate_layers(r_tensor, n=1)[0].squeeze(0)  # (1024, 384)
                        cached_ref_features[ref_path] = f_r / (f_r.norm(dim=-1, keepdim=True) + 1e-6)
                else:
                    continue

            ref_feats = cached_ref_features[ref_path]
            ref_alpha_448 = cached_ref_alphas[ref_path]
            ref_rgb = cached_ref_rgbs[ref_path]

            im_test = cv2.imread(test_path)
            if im_test is None:
                continue
            test_rgb = cv2.resize(cv2.cvtColor(im_test, cv2.COLOR_BGR2RGB), (448, 448))

            samples = extract_eval_patches_for_item(item, test_rgb, ref_rgb, ref_alpha_448, target_size=448, patch_size=14)

            t_tensor = transform(test_rgb).unsqueeze(0).to(device)

            with torch.no_grad():
                f_t = backbone.get_intermediate_layers(t_tensor, n=1)[0].squeeze(0)
                f_t = f_t / (f_t.norm(dim=-1, keepdim=True) + 1e-6)

                for s in samples:
                    p_idx = s["patch_idx"]
                    bx, by, bw, bh = s["bbox_448"]
                    y1 = max(0, by)
                    y2 = min(448, by + bh)
                    x1 = max(0, bx)
                    x2 = min(448, bx + bw)

                    t0 = time.perf_counter()

                    # 1. Cổng quang học Photometric Glare Gate
                    patch_test = test_rgb[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else None
                    if patch_test is not None and check_photometric_glare(patch_test):
                        pred = 0  # Triệt tiêu lóa sáng quang học về nhãn Men lành (không có rãnh nứt, không lệch màu)
                    else:
                        # 2. Vector vi sai Delta f
                        delta_f = torch.abs(f_t[p_idx] - ref_feats[p_idx]).unsqueeze(0)
                        logits = mlp_head(delta_f)
                        pred = int(torch.argmax(logits, dim=-1).item())

                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    y_true.append(s["true_label"])
                    y_pred.append(pred)
                    latencies.append(lat_ms)

        metrics = compute_comprehensive_metrics(y_true, y_pred, latencies)
        scenario_metrics[sc_id] = metrics
        print(f"  -> {sc_id} Hoàn tất: Accuracy = {metrics['accuracy']*100:.2f}%, F1 = {metrics['macro_f1']:.4f}, FAR = {metrics['false_alarm_rate']:.2f}%, Latency = {metrics['avg_latency_ms']:.2f}ms", flush=True)

    # In báo cáo bảng học thuật chuẩn Đồ án
    print_model_academic_report(
        model_id="M5",
        model_name="DINOv2 + Photometric Glare Gate + CD-MLP (Đề xuất)",
        feature_space="Vi sai đặc trưng Delta f (384-d)",
        classifier_arch="Bottleneck CD-MLP (384 -> 128 -> 32 -> 4)",
        trainable_layers=3,
        trainable_params=53860,
        optimizer_lr="AdamW + Cosine Decay (lr=1e-3)",
        epochs="25",
        weights_size_str="~84.2 MB (Backbone) + 0.21 MB (Head)",
        scenario_metrics=scenario_metrics
    )

    # Lưu kết quả
    payload = {
        "model_id": "M5",
        "model_name": "DINOv2 + CD-MLP (Đề xuất)",
        "feature_space": "Vi sai DINOv2 384-d",
        "trainable_params": 53860,
        "weights_size_mb": 84.41,
        "scenario_metrics": scenario_metrics
    }
    save_benchmark_result("m5_proposed_cdmlp", payload)


if __name__ == "__main__":
    run_benchmark()
