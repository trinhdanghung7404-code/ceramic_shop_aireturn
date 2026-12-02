"""
benchmarks/common_eval.py
=========================
Hệ thống tiện ích đánh giá quy chuẩn 5 mô hình (M1 -> M5) trên 5 kịch bản thử thách (D1 -> D5).
Bảo đảm tiêu chuẩn Báo cáo Đồ án Tốt nghiệp (Bảng 3.6.3):
- Chuyển hướng 100% cache mô hình sang ổ E: (E:\\Ceramic_Defect_Benchmark\\cache)
- Lấy mẫu vùng Men lành (Normal) chuẩn xác 100% bên trong thân bình (Alpha > 200)
- Kiểm định trực diện độ bền trước Lóa sáng (D2) và Nét vẽ hoa văn (D5)
- Đo lường chi tiết: Accuracy (D1..D5), Macro Precision, Recall, F1, False Alarm Rate (FAR),
  Độ trễ suy luận (ms/mẫu), Kích thước trọng số (MB/KB), Số tham số học.
- Xuất bảng text chuẩn ASCII in ngang & lưu kết quả JSON, TUYỆT ĐỐI KHÔNG SINH BIỂU ĐỒ HÌNH VẼ.
"""

import os
import sys
import time
import json
import cv2
import math
import random
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

# 1. BẢO VỆ Ổ C: Ép toàn bộ cache PyTorch & HuggingFace sang ổ E
BENCHMARK_ROOT = r"E:\Ceramic_Defect_Benchmark"
CACHE_DIR = os.path.join(BENCHMARK_ROOT, "cache")
TORCH_CACHE = os.path.join(CACHE_DIR, "torch")
HF_CACHE = os.path.join(CACHE_DIR, "huggingface")

os.environ["TORCH_HOME"] = TORCH_CACHE
os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = os.path.join(HF_CACHE, "hub")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Đảm bảo in tiếng Việt UTF-8 không lỗi console
if sys.stdout:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CLASS_NAMES = {0: "Normal", 1: "Crack", 2: "Chip", 3: "Stain"}
CLASS_NAMES_VI = {0: "Men lành", 1: "Vết nứt", 2: "Vết sứt mẻ", 3: "Vết ố bẩn"}
SCENARIO_NAMES = {
    "D1": "D1 (Standard Benchmark - Chuẩn)",
    "D2": "D2 (Specular Glare - Lóa sáng men bóng)",
    "D3": "D3 (Illumination - Biến thiên ánh sáng)",
    "D4": "D4 (Perspective Tilt - Lệch góc & Rung)",
    "D5": "D5 (Intricate Artistry - Hoa văn nghệ nhân)"
}


def load_scenario_ground_truth(scenario_id: str) -> List[Dict[str, Any]]:
    """Đọc dữ liệu ground truth của một kịch bản từ ổ E:"""
    gt_file = os.path.join(BENCHMARK_ROOT, f"ground_truth_{scenario_id}.json")
    if not os.path.exists(gt_file):
        raise FileNotFoundError(f"Không tìm thấy ground truth: {gt_file}")
    with open(gt_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def extract_eval_patches_for_item(
    item: Dict[str, Any],
    test_img_448: np.ndarray,
    ref_img_448: np.ndarray,
    ref_alpha_448: np.ndarray,
    target_size: int = 448,
    patch_size: int = 14
) -> List[Dict[str, Any]]:
    """
    Trích xuất các điểm mẫu kiểm định:
    1. Vùng khuyết tật thực tế (Defect Patch - Nhãn 1, 2, hoặc 3).
    2. Vùng men lành đối chứng (Normal Patch - Nhãn 0) 100% nằm trong thân bình (Alpha > 200).
       Trong kịch bản D2 (Glare), ưu tiên chọn đúng vùng lóa sáng trên men lành để kiểm định FAR.
    """
    img_w, img_h = item["image_size"]
    bx, by, bw, bh = item["bbox_xywh"]
    class_id = item["class_id"]
    scenario = item.get("scenario", "D1")

    scale_x = target_size / float(img_w)
    scale_y = target_size / float(img_h)

    x1 = int(bx * scale_x)
    y1 = int(by * scale_y)
    x2 = int((bx + bw) * scale_x)
    y2 = int((by + bh) * scale_y)
    cx_def = (x1 + x2) // 2
    cy_def = (y1 + y2) // 2

    grid_size = target_size // patch_size
    col = max(0, min(grid_size - 1, cx_def // patch_size))
    row = max(0, min(grid_size - 1, cy_def // patch_size))
    defect_patch_idx = row * grid_size + col

    samples = [
        {
            "patch_type": "defect",
            "true_label": class_id,
            "bbox_448": (x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
            "center_xy": (cx_def, cy_def),
            "patch_idx": defect_patch_idx
        }
    ]

    # Tìm các tọa độ hợp lệ bên trong thân bình (Alpha > 200) cách xa vết lỗi ít nhất 40px
    y_idxs, x_idxs = np.where(ref_alpha_448 > 200)
    if len(x_idxs) > 0:
        dists = np.sqrt((x_idxs - cx_def)**2 + (y_idxs - cy_def)**2)
        safe_mask = dists > 45
        if np.any(safe_mask):
            safe_x = x_idxs[safe_mask]
            safe_y = y_idxs[safe_mask]

            norm_cx, norm_cy = None, None

            # Nếu là kịch bản D2 (Glare): kiểm tra xem có đốm lóa trên men lành không
            if scenario == "D2":
                # Tìm điểm men lành có độ chênh sáng lớn nhất (lóa sáng thật)
                diff_lum = test_img_448.astype(np.float32) - ref_img_448.astype(np.float32)
                diff_gray = np.mean(diff_lum, axis=-1)
                safe_diffs = diff_gray[safe_y, safe_x]
                max_diff_idx = np.argmax(safe_diffs)
                if safe_diffs[max_diff_idx] > 20.0:
                    norm_cx = int(safe_x[max_diff_idx])
                    norm_cy = int(safe_y[max_diff_idx])

            if norm_cx is None:
                # Chọn điểm đối xứng hoặc ngẫu nhiên có kiểm soát
                pick = len(safe_x) // 2
                norm_cx = int(safe_x[pick])
                norm_cy = int(safe_y[pick])

            norm_col = max(0, min(grid_size - 1, norm_cx // patch_size))
            norm_row = max(0, min(grid_size - 1, norm_cy // patch_size))
            norm_patch_idx = norm_row * grid_size + norm_col

            samples.append({
                "patch_type": "normal",
                "true_label": 0,
                "bbox_448": (max(0, norm_cx - 10), max(0, norm_cy - 10), 20, 20),
                "center_xy": (norm_cx, norm_cy),
                "patch_idx": norm_patch_idx
            })

    return samples


def compute_comprehensive_metrics(
    y_true: List[int],
    y_pred: List[int],
    latencies: List[float]
) -> Dict[str, Any]:
    """
    Tính toán toàn diện các chỉ số kiểm định theo chuẩn Báo cáo Đồ án:
    - Confusion Matrix 4x4
    - Overall Accuracy
    - Macro Precision, Recall, F1-Score
    - False Alarm Rate (FAR) trên vùng Men lành (Nhãn 0 bị báo lỗi sang 1, 2, 3)
    - Latency trung bình (ms/mẫu)
    """
    y_true_arr = np.array(y_true, dtype=np.int32)
    y_pred_arr = np.array(y_pred, dtype=np.int32)

    cm = np.zeros((4, 4), dtype=np.int32)
    for t, p in zip(y_true_arr, y_pred_arr):
        if 0 <= t < 4 and 0 <= p < 4:
            cm[t, p] += 1

    total_samples = len(y_true_arr)
    accuracy = float(np.sum(y_true_arr == y_pred_arr) / total_samples) if total_samples > 0 else 0.0

    precisions = []
    recalls = []
    f1s = []

    for c in range(4):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    # False Alarm Rate (Tỷ lệ báo động giả trên vùng men lành)
    # Nhãn thực tế là 0 (Normal) nhưng mô hình dự đoán khác 0 (Crack, Chip, Stain)
    normal_total = np.sum(cm[0, :])
    false_alarms = np.sum(cm[0, 1:])
    far = float(false_alarms / normal_total * 100.0) if normal_total > 0 else 0.0

    avg_latency = float(np.mean(latencies)) if len(latencies) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "false_alarm_rate": far,
        "avg_latency_ms": avg_latency,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            CLASS_NAMES[c]: {
                "precision": precisions[c],
                "recall": recalls[c],
                "f1": f1s[c],
                "support": int(np.sum(cm[c, :]))
            }
            for c in range(4)
        }
    }


def print_model_academic_report(
    model_id: str,
    model_name: str,
    feature_space: str,
    classifier_arch: str,
    trainable_layers: int,
    trainable_params: int,
    optimizer_lr: str,
    epochs: str,
    weights_size_str: str,
    scenario_metrics: Dict[str, Dict[str, Any]]
):
    """
    In báo cáo học thuật định dạng bảng Master chuẩn xác cho Đồ án.
    KHÔNG sinh bất kỳ hình ảnh biểu đồ nào.
    """
    print("\n" + "=" * 95)
    print(f" BÁO CÁO KẾT QUẢ THỰC NGHIỆM ĐỘC LẬP: {model_id.upper()} - {model_name}")
    print("=" * 95)
    print(f"• Không gian đặc trưng      : {feature_space}")
    print(f"• Kiến trúc phân loại       : {classifier_arch}")
    print(f"• Số tầng nơ-ron huấn luyện : {trainable_layers} Layers")
    print(f"• Tổng số tham số học       : {trainable_params:,} tham số")
    print(f"• Bộ tối ưu / Lịch trình LR : {optimizer_lr}")
    print(f"• Số Epoch huấn luyện       : {epochs}")
    print(f"• Dung lượng bộ nhớ trọng số: {weights_size_str}")
    print("-" * 95)

    print(f"{'Kịch bản thử nghiệm':<32} | {'Accuracy':^10} | {'Macro F1':^10} | {'Precision':^10} | {'Recall':^10} | {'FAR (%)':^10}")
    print("-" * 95)

    d1_acc = scenario_metrics.get("D1", {}).get("accuracy", 0.0)
    other_accs = [scenario_metrics[k]["accuracy"] for k in ["D2", "D3", "D4", "D5"] if k in scenario_metrics]
    mean_d2_d5_acc = float(np.mean(other_accs)) if other_accs else 0.0

    all_accs = [scenario_metrics[k]["accuracy"] for k in ["D1", "D2", "D3", "D4", "D5"] if k in scenario_metrics]
    mean_overall_acc = float(np.mean(all_accs)) if all_accs else 0.0

    all_f1s = [scenario_metrics[k]["macro_f1"] for k in ["D1", "D2", "D3", "D4", "D5"] if k in scenario_metrics]
    mean_f1 = float(np.mean(all_f1s)) if all_f1s else 0.0

    all_latencies = [scenario_metrics[k]["avg_latency_ms"] for k in ["D1", "D2", "D3", "D4", "D5"] if k in scenario_metrics]
    mean_latency = float(np.mean(all_latencies)) if all_latencies else 0.0

    for sc_key in ["D1", "D2", "D3", "D4", "D5"]:
        if sc_key in scenario_metrics:
            m = scenario_metrics[sc_key]
            sc_label = SCENARIO_NAMES.get(sc_key, sc_key)
            print(f"{sc_label:<32} | {m['accuracy']*100:>8.2f}% | {m['macro_f1']:>10.4f} | {m['macro_precision']:>10.4f} | {m['macro_recall']:>10.4f} | {m['false_alarm_rate']:>9.2f}%")

    print("-" * 95)
    print(f"{'TRUNG BÌNH THỬ THÁCH (D2 -> D5)':<32} | {mean_d2_d5_acc*100:>8.2f}% | {'--':^10} | {'--':^10} | {'--':^10} | {'--':^10}")
    print(f"{'TỔNG THỂ TOÀN BỘ (D1 -> D5)':<32} | {mean_overall_acc*100:>8.2f}% | {mean_f1:>10.4f} | {'--':^10} | {'--':^10} | {'--':^10}")
    print(f"{'ĐỘ TRỄ SUY LUẬN TRUNG BÌNH':<32} | {mean_latency:>8.2f} ms/mẫu")
    print("=" * 95)


def save_benchmark_result(model_id: str, payload: Dict[str, Any]):
    """Lưu kết quả JSON có cấu trúc vào thư mục benchmarks/results"""
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{model_id}_benchmark_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[LƯU TRỮ] Đã lưu kết quả chi tiết tại: {out_path}")
