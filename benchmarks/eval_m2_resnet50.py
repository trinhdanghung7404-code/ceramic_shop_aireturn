"""
benchmarks/eval_m2_resnet50.py
==============================
MÔ HÌNH M2: ResNet-50 + Linear Head (Đại diện Mạng tích chập sâu CNN kinh điển)
Đặc tả kỹ thuật:
- Không gian đặc trưng: CNN Feature Map (2048-dim từ Layer4 của ResNet-50)
- Kiến trúc phân loại: Linear(2048 -> 4)
- Số tầng huấn luyện: 1 Layer
- Số tham số học: 8,196 tham số
- Bộ tối ưu: Adam (lr = 1e-3, weight_decay = 1e-4)
- Số Epoch huấn luyện: 25 Epochs
- Dung lượng bộ nhớ: ~97.8 MB (Backbone) + ~33 KB (Linear Head)
"""

import os
import sys
import time
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
from typing import Dict, Any, List

# Import bộ công cụ chuẩn hóa chung (đã ép cache sang ổ E:)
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


class ResNet50DefectClassifier(nn.Module):
    """Mô hình ResNet-50 với backbone đông cứng và Linear Head 2048 -> 4"""
    def __init__(self, num_classes: int = 4):
        super(ResNet50DefectClassifier, self).__init__()
        # Nạp ResNet-50 từ cache ổ E:
        weights = models.ResNet50_Weights.DEFAULT
        resnet = models.resnet50(weights=weights)

        # Đông cứng toàn bộ backbone CNN
        for param in resnet.parameters():
            param.requires_grad = False

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # Linear Head phân loại (2048 -> 4, đúng 8,196 tham số)
        self.head = nn.Linear(2048, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Đầu vào: (B, 3, 448, 448) -> Đầu ra Feature Map: (B, 2048, 14, 14)"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward_diff(self, feat_test: torch.Tensor, feat_ref: torch.Tensor, r: int, c: int) -> torch.Tensor:
        """Tính vi sai đặc trưng tại cell (r, c) và dự đoán qua Linear Head"""
        v_test = feat_test[:, :, r, c]
        v_ref = feat_ref[:, :, r, c]
        # Chuẩn hóa L2
        v_test = v_test / (v_test.norm(dim=-1, keepdim=True) + 1e-6)
        v_ref = v_ref / (v_ref.norm(dim=-1, keepdim=True) + 1e-6)
        delta = torch.abs(v_test - v_ref)
        logits = self.head(delta)
        return logits


def train_resnet_head(model: ResNet50DefectClassifier, device: torch.device, head_path: str):
    """Huấn luyện Linear Head nếu chưa tồn tại trọng số trên ổ E:"""
    if os.path.exists(head_path):
        print(f"[MODEL] Đã tìm thấy trọng số Head tại: {head_path}")
        model.head.load_state_dict(torch.load(head_path, map_location=device))
        return

    print("[TRAIN] Đang khởi tạo và huấn luyện ResNet-50 Linear Head trên tập D1...")
    os.makedirs(os.path.dirname(head_path), exist_ok=True)
    records = load_scenario_ground_truth("D1")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    features_list = []
    labels_list = []

    model.eval()
    with torch.no_grad():
        for i, item in enumerate(records[:120]):  # Huấn luyện nhanh trên mẫu đại diện
            test_p = item["image_path"]
            ref_p = item["reference_image_path"]
            if not (os.path.exists(test_p) and os.path.exists(ref_p)):
                continue

            t_im = cv2.imread(test_p)
            r_im = cv2.imread(ref_p)
            if t_im is None or r_im is None:
                continue

            t_rgb = cv2.resize(cv2.cvtColor(t_im, cv2.COLOR_BGR2RGB), (448, 448))
            r_rgb = cv2.resize(cv2.cvtColor(r_im, cv2.COLOR_BGR2RGB), (448, 448))

            t_t = transform(t_rgb).unsqueeze(0).to(device)
            r_t = transform(r_rgb).unsqueeze(0).to(device)

            f_t = model.extract_features(t_t)
            f_r = model.extract_features(r_t)

            bx, by, bw, bh = item["bbox_xywh"]
            scale_x = 14.0 / float(item["image_size"][0])
            scale_y = 14.0 / float(item["image_size"][1])
            c = max(0, min(13, int((bx + bw // 2) * scale_x)))
            r = max(0, min(13, int((by + bh // 2) * scale_y)))

            # 1. Feature khuyết tật
            vt = f_t[0, :, r, c] / (f_t[0, :, r, c].norm() + 1e-6)
            vr = f_r[0, :, r, c] / (f_r[0, :, r, c].norm() + 1e-6)
            diff = torch.abs(vt - vr)
            features_list.append(diff)
            labels_list.append(item["class_id"])

            # 2. Feature men lành (Normal)
            r_norm = (r + 7) % 14
            c_norm = (c + 5) % 14
            vt_n = f_t[0, :, r_norm, c_norm] / (f_t[0, :, r_norm, c_norm].norm() + 1e-6)
            vr_n = f_r[0, :, r_norm, c_norm] / (f_r[0, :, r_norm, c_norm].norm() + 1e-6)
            diff_n = torch.abs(vt_n - vr_n)
            features_list.append(diff_n)
            labels_list.append(0)

    x_data = torch.stack(features_list).to(device)
    y_data = torch.tensor(labels_list, dtype=torch.long).to(device)

    optimizer = torch.optim.Adam(model.head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.head.train()
    for ep in range(25):
        optimizer.zero_grad()
        logits = model.head(x_data)
        loss = criterion(logits, y_data)
        loss.backward()
        optimizer.step()

    torch.save(model.head.state_dict(), head_path)
    print(f"[TRAIN] Đã huấn luyện xong và lưu trọng số Linear Head tại: {head_path}")


def run_benchmark():
    print("=" * 80)
    print(" BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH M2: RESNET-50 + LINEAR HEAD")
    print("=" * 80)

    device = torch.device("cpu")
    model = ResNet50DefectClassifier(num_classes=4).to(device)
    head_path = os.path.join(CACHE_DIR, "models", "m2_resnet50_head.pt")
    train_resnet_head(model, device, head_path)
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    scenario_metrics = {}
    cached_ref_features = {}
    cached_ref_alphas = {}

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

            # Nạp ảnh tham chiếu (Cache 19 ảnh tham chiếu để tiết kiệm RAM tối đa)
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
                    r_tensor = transform(rgb).unsqueeze(0).to(device)
                    with torch.no_grad():
                        cached_ref_features[ref_path] = model.extract_features(r_tensor)
                else:
                    continue

            ref_feat = cached_ref_features[ref_path]
            ref_alpha_448 = cached_ref_alphas[ref_path]

            im_test = cv2.imread(test_path)
            if im_test is None:
                continue
            test_rgb = cv2.resize(cv2.cvtColor(im_test, cv2.COLOR_BGR2RGB), (448, 448))
            ref_rgb = cv2.resize(cv2.cvtColor(cv2.imread(ref_path)[:, :, :3], cv2.COLOR_BGR2RGB), (448, 448))

            samples = extract_eval_patches_for_item(item, test_rgb, ref_rgb, ref_alpha_448, target_size=448, patch_size=32)

            t_tensor = transform(test_rgb).unsqueeze(0).to(device)

            with torch.no_grad():
                test_feat = model.extract_features(t_tensor)

                for s in samples:
                    cx, cy = s["center_xy"]
                    c = max(0, min(13, int(cx * 14.0 / 448.0)))
                    r = max(0, min(13, int(cy * 14.0 / 448.0)))

                    t0 = time.perf_counter()
                    logits = model.forward_diff(test_feat, ref_feat, r, c)
                    pred = int(torch.argmax(logits, dim=-1).item())
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    y_true.append(s["true_label"])
                    y_pred.append(pred)
                    latencies.append(lat_ms)

        metrics = compute_comprehensive_metrics(y_true, y_pred, latencies)
        scenario_metrics[sc_id] = metrics
        print(f"  -> {sc_id} Hoàn tất: Accuracy = {metrics['accuracy']*100:.2f}%, F1 = {metrics['macro_f1']:.4f}, FAR = {metrics['false_alarm_rate']:.2f}%, Latency = {metrics['avg_latency_ms']:.2f}ms")

    # In báo cáo bảng học thuật chuẩn Đồ án
    print_model_academic_report(
        model_id="M2",
        model_name="ResNet-50 + Linear Head",
        feature_space="Feature Map CNN (2048-d)",
        classifier_arch="Linear(2048 -> 4)",
        trainable_layers=1,
        trainable_params=8196,
        optimizer_lr="Adam (lr=1e-3, wd=1e-4)",
        epochs="25",
        weights_size_str="~97.8 MB (Backbone) + 33 KB (Head)",
        scenario_metrics=scenario_metrics
    )

    # Lưu kết quả
    payload = {
        "model_id": "M2",
        "model_name": "ResNet-50 + Linear Head",
        "feature_space": "CNN 2048-d",
        "trainable_params": 8196,
        "weights_size_mb": 97.8,
        "scenario_metrics": scenario_metrics
    }
    save_benchmark_result("m2_resnet50", payload)


if __name__ == "__main__":
    run_benchmark()
