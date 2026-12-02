"""
benchmarks/eval_m1_cielab.py
============================
MÔ HÌNH M1: Heuristic CIELAB (Baseline cổ điển)
Đặc tả kỹ thuật:
- Không gian đặc trưng: Không gian màu sắc L*a*b* (Delta E)
- Kiến trúc phân loại: Ngưỡng cắt cứng (Delta E > 25.0) kết hợp luật Heuristic
- Số tầng huấn luyện: 0
- Số tham số học: 0
- Dung lượng bộ nhớ: 0 KB
- Bộ tối ưu: Không (Luật thủ công)
"""

import os
import sys
import time
import cv2
import numpy as np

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
    SCENARIO_NAMES
)


def evaluate_cielab_patch(
    test_patch_rgb: np.ndarray,
    ref_patch_rgb: np.ndarray,
    threshold_delta_e: float = 25.0
) -> int:
    """
    Phân loại khuyết tật dựa trên độ lệch màu sắc không gian CIELAB Delta E và luật ngưỡng:
    - Delta E <= 25.0 -> 0 (Men lành)
    - Delta E > 25.0:
        + Nếu độ sáng giảm sâu (vết tối hẹp): dự đoán 1 (Crack - Vết nứt)
        + Nếu độ sáng tăng vọt hoặc vỡ mép: dự đoán 2 (Chip - Vết sứt mẻ)
        + Nếu biến thiên màu sắc vàng/nâu/loang: dự đoán 3 (Stain - Vết ố bẩn)
    """
    test_lab = cv2.cvtColor(test_patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    diff = test_lab - ref_lab
    delta_e_map = np.sqrt(np.sum(diff ** 2, axis=-1))
    mean_delta_e = float(np.mean(delta_e_map))

    if mean_delta_e <= threshold_delta_e:
        return 0  # Men lành / Bình thường

    # Phân loại heuristic khi vượt ngưỡng
    mean_delta_l = float(np.mean(diff[:, :, 0]))
    mean_delta_a = float(np.mean(np.abs(diff[:, :, 1])))
    mean_delta_b = float(np.mean(np.abs(diff[:, :, 2])))

    if mean_delta_l < -18.0:
        return 1  # Vết nứt (Tối cục bộ)
    elif mean_delta_l > 22.0 or (mean_delta_a < 10 and mean_delta_b < 10):
        return 2  # Vết sứt mẻ (Vỡ men lộ cốt trắng hoặc phản xạ gồ ghề)
    else:
        return 3  # Vết ố lem màu


def run_benchmark():
    print("=" * 80)
    print(" BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH M1: HEURISTIC CIELAB (BASELINE)")
    print("=" * 80)

    scenario_metrics = {}
    cached_images = {}
    cached_alphas = {}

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

            if test_path not in cached_images:
                im = cv2.imread(test_path)
                cached_images[test_path] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (448, 448)) if im is not None else None

            if ref_path not in cached_images:
                im_ref = cv2.imread(ref_path, cv2.IMREAD_UNCHANGED)
                if im_ref is not None:
                    if im_ref.shape[2] == 4:
                        alpha = cv2.resize(im_ref[:, :, 3], (448, 448))
                        rgb = cv2.resize(cv2.cvtColor(im_ref[:, :, :3], cv2.COLOR_BGR2RGB), (448, 448))
                    else:
                        rgb = cv2.resize(cv2.cvtColor(im_ref, cv2.COLOR_BGR2RGB), (448, 448))
                        alpha = np.ones((448, 448), dtype=np.uint8) * 255
                    cached_images[ref_path] = rgb
                    cached_alphas[ref_path] = alpha
                else:
                    cached_images[ref_path] = None
                    cached_alphas[ref_path] = None

            test_img_448 = cached_images[test_path]
            ref_img_448 = cached_images[ref_path]
            ref_alpha_448 = cached_alphas[ref_path]

            if test_img_448 is None or ref_img_448 is None or ref_alpha_448 is None:
                continue

            samples = extract_eval_patches_for_item(item, test_img_448, ref_img_448, ref_alpha_448, target_size=448, patch_size=14)

            for s in samples:
                t_label = s["true_label"]
                bx, by, bw, bh = s["bbox_448"]
                y1 = max(0, by)
                y2 = min(448, by + bh)
                x1 = max(0, bx)
                x2 = min(448, bx + bw)

                if y2 <= y1 or x2 <= x1:
                    continue

                patch_test = test_img_448[y1:y2, x1:x2]
                patch_ref = ref_img_448[y1:y2, x1:x2]

                t0 = time.perf_counter()
                pred_label = evaluate_cielab_patch(patch_test, patch_ref, threshold_delta_e=25.0)
                lat_ms = (time.perf_counter() - t0) * 1000.0

                y_true.append(t_label)
                y_pred.append(pred_label)
                latencies.append(lat_ms)

        metrics = compute_comprehensive_metrics(y_true, y_pred, latencies)
        scenario_metrics[sc_id] = metrics
        print(f"  -> {sc_id} Hoàn tất: Accuracy = {metrics['accuracy']*100:.2f}%, F1 = {metrics['macro_f1']:.4f}, FAR = {metrics['false_alarm_rate']:.2f}%, Latency = {metrics['avg_latency_ms']:.2f}ms")

    # In báo cáo bảng học thuật chuẩn Đồ án
    print_model_academic_report(
        model_id="M1",
        model_name="Heuristic CIELAB (Baseline cũ)",
        feature_space="Màu sắc L*a*b* (Delta E)",
        classifier_arch="Ngưỡng cắt cứng (Delta E > 25.0)",
        trainable_layers=0,
        trainable_params=0,
        optimizer_lr="Không (Luật Heuristic)",
        epochs="N/A",
        weights_size_str="0 KB",
        scenario_metrics=scenario_metrics
    )

    # Lưu kết quả
    payload = {
        "model_id": "M1",
        "model_name": "Heuristic CIELAB (Baseline cũ)",
        "feature_space": "CIELAB Delta E",
        "trainable_params": 0,
        "weights_size_kb": 0,
        "scenario_metrics": scenario_metrics
    }
    save_benchmark_result("m1_cielab", payload)


if __name__ == "__main__":
    run_benchmark()
