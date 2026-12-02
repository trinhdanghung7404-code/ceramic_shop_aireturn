"""
benchmarks/eval_m4_dinov2_cosine.py
===================================
MÔ HÌNH M4: DINOv2 Cosine thuần (Mô hình nền tảng Không tham số học - Zero-shot)
Đặc tả kỹ thuật:
- Không gian đặc trưng: Patch Tokens DINOv2 ViT-S/14 (384-dim)
- Kiến trúc phân loại: Khoảng cách Cosine không tham số (Zero-shot Cosine Distance)
- Số tầng huấn luyện: 0 Layers
- Số tham số học: 0 tham số
- Bộ tối ưu: Không (Zero-shot)
- Số Epoch huấn luyện: N/A
- Dung lượng bộ nhớ: ~84.2 MB (DINOv2 ViT-S/14 Backbone) + 0 KB (Classifier)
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
from torchvision import transforms
import numpy as np
from typing import Dict, Any, List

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


def get_dinov2_backbone(device: torch.device):
    """Nạp DINOv2 ViT-S/14 từ cache ổ E:"""
    backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    backbone.eval().to(device)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def run_benchmark():
    print("=" * 80)
    print(" BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH M4: DINOv2 COSINE THUẦN (ZERO-SHOT)")
    print("=" * 80)

    device = torch.device("cpu")
    backbone = get_dinov2_backbone(device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    scenario_metrics = {}
    cached_ref_features = {}
    cached_ref_alphas = {}
    cached_ref_rgbs = {}

    # Ngưỡng khoảng cách Cosine chuẩn cho phát hiện bất thường men sứ
    COSINE_THRESHOLD = 0.18

    for sc_id in ["D1", "D2", "D3", "D4", "D5"]:
        print(f"\n[TIẾN TRÌNH] Đang đánh giá trên kịch bản {SCENARIO_NAMES[sc_id]}...")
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
                    t0 = time.perf_counter()

                    vt = f_t[p_idx]
                    vr = ref_feats[p_idx]
                    cos_sim = float(torch.dot(vt, vr).item())
                    cos_dist = 1.0 - cos_sim

                    if cos_dist <= COSINE_THRESHOLD:
                        pred = 0  # Men lành (Normal)
                    else:
                        # Phân loại 3 lớp lỗi dựa trên độ lớn khoảng cách cosine
                        if cos_dist > 0.45:
                            pred = 1  # Vết nứt nghiêm trọng / Đứt gãy cấu trúc sâu
                        elif cos_dist > 0.30:
                            pred = 2  # Vết sứt mẻ
                        else:
                            pred = 3  # Vết ố bẩn / Đổi màu

                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    y_true.append(s["true_label"])
                    y_pred.append(pred)
                    latencies.append(lat_ms)

        metrics = compute_comprehensive_metrics(y_true, y_pred, latencies)
        scenario_metrics[sc_id] = metrics
        print(f"  -> {sc_id} Hoàn tất: Accuracy = {metrics['accuracy']*100:.2f}%, F1 = {metrics['macro_f1']:.4f}, FAR = {metrics['false_alarm_rate']:.2f}%, Latency = {metrics['avg_latency_ms']:.2f}ms")

    # In báo cáo bảng học thuật chuẩn Đồ án
    print_model_academic_report(
        model_id="M4",
        model_name="DINOv2 Cosine thuần",
        feature_space="Patch Tokens (384-d)",
        classifier_arch="Khoảng cách Cosine không tham số",
        trainable_layers=0,
        trainable_params=0,
        optimizer_lr="Không (Zero-shot)",
        epochs="N/A",
        weights_size_str="~84.2 MB (Backbone) + 0 KB",
        scenario_metrics=scenario_metrics
    )

    # Lưu kết quả
    payload = {
        "model_id": "M4",
        "model_name": "DINOv2 Cosine thuần",
        "feature_space": "DINOv2 384-d",
        "trainable_params": 0,
        "weights_size_mb": 84.2,
        "scenario_metrics": scenario_metrics
    }
    save_benchmark_result("m4_dinov2_cosine", payload)


if __name__ == "__main__":
    run_benchmark()
