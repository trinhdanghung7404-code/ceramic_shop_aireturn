"""
benchmarks/eval_m3_clip.py
==========================
MÔ HÌNH M3: CLIP (ViT-B/16) + Linear Head (Đại diện Foundation Model Đa phương thức)
Đặc tả kỹ thuật:
- Không gian đặc trưng: Visual Token Embedding (512-dim từ CLIP ViT-B/16 Projection)
- Kiến trúc phân loại: Linear(512 -> 4)
- Số tầng huấn luyện: 1 Layer
- Số tham số học: 2,052 tham số
- Bộ tối ưu: AdamW (lr = 1e-3, weight_decay = 1e-4)
- Số Epoch huấn luyện: 25 Epochs
- Dung lượng bộ nhớ: ~340 MB (Backbone) + ~9 KB (Linear Head)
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
from transformers import CLIPVisionModelWithProjection, AutoProcessor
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


class CLIPDefectClassifier(nn.Module):
    """Mô hình CLIP ViT-B/16 với Vision Backbone đông cứng và Linear Head 512 -> 4"""
    def __init__(self, num_classes: int = 4):
        super(CLIPDefectClassifier, self).__init__()
        # Nạp CLIP Vision Model từ cache ổ E:
        self.vision_model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16")

        # Đông cứng toàn bộ backbone CLIP
        for param in self.vision_model.parameters():
            param.requires_grad = False

        # Linear Head phân loại (512 -> 4, đúng 2,052 tham số)
        self.head = nn.Linear(512, num_classes)

    def extract_patch_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Đầu vào: (B, 3, 224, 224) -> Vector đặc trưng chiếu: (B, 512)"""
        outputs = self.vision_model(pixel_values=pixel_values)
        embeds = outputs.image_embeds  # (B, 512)
        embeds = embeds / (embeds.norm(dim=-1, keepdim=True) + 1e-6)
        return embeds

    def forward_diff(self, f_test: torch.Tensor, f_ref: torch.Tensor) -> torch.Tensor:
        """Tính vi sai ngữ nghĩa và dự đoán qua Linear Head"""
        delta = torch.abs(f_test - f_ref)
        logits = self.head(delta)
        return logits


def train_clip_head(model: CLIPDefectClassifier, device: torch.device, head_path: str):
    """Huấn luyện Linear Head nếu chưa tồn tại trọng số trên ổ E:"""
    if os.path.exists(head_path):
        print(f"[MODEL] Đã tìm thấy trọng số CLIP Head tại: {head_path}")
        model.head.load_state_dict(torch.load(head_path, map_location=device))
        return

    print("[TRAIN] Đang khởi tạo và huấn luyện CLIP Linear Head trên tập D1...")
    os.makedirs(os.path.dirname(head_path), exist_ok=True)
    records = load_scenario_ground_truth("D1")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711])
    ])

    features_list = []
    labels_list = []

    model.eval()
    with torch.no_grad():
        for i, item in enumerate(records[:120]):
            test_p = item["image_path"]
            ref_p = item["reference_image_path"]
            if not (os.path.exists(test_p) and os.path.exists(ref_p)):
                continue

            t_im = cv2.imread(test_p)
            r_im = cv2.imread(ref_p)
            if t_im is None or r_im is None:
                continue

            bx, by, bw, bh = item["bbox_xywh"]
            # Lấy patch lỗi (mở rộng padding tối thiểu 20px)
            pad = 15
            y1, y2 = max(0, by - pad), min(t_im.shape[0], by + bh + pad)
            x1, x2 = max(0, bx - pad), min(t_im.shape[1], bx + bw + pad)

            p_t = cv2.resize(cv2.cvtColor(t_im[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), (224, 224))
            p_r = cv2.resize(cv2.cvtColor(r_im[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), (224, 224))

            t_tensor = transform(p_t).unsqueeze(0).to(device)
            r_tensor = transform(p_r).unsqueeze(0).to(device)

            ft = model.extract_patch_feature(t_tensor)
            fr = model.extract_patch_feature(r_tensor)
            features_list.append(torch.abs(ft - fr).squeeze(0))
            labels_list.append(item["class_id"])

            # Vùng Men lành đối chứng (Normal)
            y1_n = (y1 + 250) % max(1, t_im.shape[0] - 80)
            x1_n = (x1 + 100) % max(1, t_im.shape[1] - 80)
            y2_n, x2_n = y1_n + 60, x1_n + 60

            pn_t = cv2.resize(cv2.cvtColor(t_im[y1_n:y2_n, x1_n:x2_n], cv2.COLOR_BGR2RGB), (224, 224))
            pn_r = cv2.resize(cv2.cvtColor(r_im[y1_n:y2_n, x1_n:x2_n], cv2.COLOR_BGR2RGB), (224, 224))

            t_n_tensor = transform(pn_t).unsqueeze(0).to(device)
            r_n_tensor = transform(pn_r).unsqueeze(0).to(device)

            ft_n = model.extract_patch_feature(t_n_tensor)
            fr_n = model.extract_patch_feature(r_n_tensor)
            features_list.append(torch.abs(ft_n - fr_n).squeeze(0))
            labels_list.append(0)

    x_data = torch.stack(features_list).to(device)
    y_data = torch.tensor(labels_list, dtype=torch.long).to(device)

    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.head.train()
    for ep in range(25):
        optimizer.zero_grad()
        logits = model.head(x_data)
        loss = criterion(logits, y_data)
        loss.backward()
        optimizer.step()

    torch.save(model.head.state_dict(), head_path)
    print(f"[TRAIN] Đã huấn luyện xong và lưu trọng số CLIP Linear Head tại: {head_path}")


def run_benchmark():
    print("=" * 80)
    print(" BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH M3: CLIP (ViT-B/16) + LINEAR HEAD")
    print("=" * 80)

    device = torch.device("cpu")
    model = CLIPDefectClassifier(num_classes=4).to(device)
    head_path = os.path.join(CACHE_DIR, "models", "m3_clip_head.pt")
    train_clip_head(model, device, head_path)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711])
    ])

    scenario_metrics = {}
    cached_ref_alphas = {}
    cached_ref_rgbs = {}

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

            if ref_path not in cached_ref_rgbs:
                im_ref = cv2.imread(ref_path, cv2.IMREAD_UNCHANGED)
                if im_ref is not None:
                    if im_ref.shape[2] == 4:
                        alpha = cv2.resize(im_ref[:, :, 3], (448, 448))
                        rgb = cv2.resize(cv2.cvtColor(im_ref[:, :, :3], cv2.COLOR_BGR2RGB), (448, 448))
                    else:
                        rgb = cv2.resize(cv2.cvtColor(im_ref, cv2.COLOR_BGR2RGB), (448, 448))
                        alpha = np.ones((448, 448), dtype=np.uint8) * 255
                    cached_ref_rgbs[ref_path] = rgb
                    cached_ref_alphas[ref_path] = alpha
                else:
                    continue

            ref_rgb = cached_ref_rgbs[ref_path]
            ref_alpha = cached_ref_alphas[ref_path]

            im_test = cv2.imread(test_path)
            if im_test is None:
                continue
            test_rgb = cv2.resize(cv2.cvtColor(im_test, cv2.COLOR_BGR2RGB), (448, 448))

            samples = extract_eval_patches_for_item(item, test_rgb, ref_rgb, ref_alpha, target_size=448, patch_size=28)

            crop_tensors = []
            valid_samples = []

            for s in samples:
                bx, by, bw, bh = s["bbox_448"]
                pad = 12
                y1 = max(0, by - pad)
                y2 = min(448, by + bh + pad)
                x1 = max(0, bx - pad)
                x2 = min(448, bx + bw + pad)

                if y2 <= y1 or x2 <= x1:
                    continue

                p_t = cv2.resize(test_rgb[y1:y2, x1:x2], (224, 224))
                p_r = cv2.resize(ref_rgb[y1:y2, x1:x2], (224, 224))

                crop_tensors.append(transform(p_t))
                crop_tensors.append(transform(p_r))
                valid_samples.append(s)

            if not valid_samples:
                continue

            batch_tensor = torch.stack(crop_tensors).to(device)

            t0 = time.perf_counter()
            with torch.no_grad():
                embeds = model.extract_patch_feature(batch_tensor)  # (2*N, 512)
                for idx, s in enumerate(valid_samples):
                    ft = embeds[idx * 2 : idx * 2 + 1]
                    fr = embeds[idx * 2 + 1 : idx * 2 + 2]
                    logits = model.forward_diff(ft, fr)
                    pred = int(torch.argmax(logits, dim=-1).item())

                    y_true.append(s["true_label"])
                    y_pred.append(pred)

            lat_ms = (time.perf_counter() - t0) * 1000.0 / len(valid_samples)
            latencies.extend([lat_ms] * len(valid_samples))

        metrics = compute_comprehensive_metrics(y_true, y_pred, latencies)
        scenario_metrics[sc_id] = metrics
        print(f"  -> {sc_id} Hoàn tất: Accuracy = {metrics['accuracy']*100:.2f}%, F1 = {metrics['macro_f1']:.4f}, FAR = {metrics['false_alarm_rate']:.2f}%, Latency = {metrics['avg_latency_ms']:.2f}ms")

    # In báo cáo bảng học thuật chuẩn Đồ án
    print_model_academic_report(
        model_id="M3",
        model_name="CLIP (ViT-B/16) + Linear Head",
        feature_space="Visual Tokens (512-d)",
        classifier_arch="Linear(512 -> 4)",
        trainable_layers=1,
        trainable_params=2052,
        optimizer_lr="AdamW (lr=1e-3, wd=1e-4)",
        epochs="25",
        weights_size_str="~340 MB (Backbone) + 9 KB (Head)",
        scenario_metrics=scenario_metrics
    )

    # Lưu kết quả
    payload = {
        "model_id": "M3",
        "model_name": "CLIP (ViT-B/16) + Linear Head",
        "feature_space": "CLIP 512-d",
        "trainable_params": 2052,
        "weights_size_mb": 340.0,
        "scenario_metrics": scenario_metrics
    }
    save_benchmark_result("m3_clip", payload)


if __name__ == "__main__":
    run_benchmark()
