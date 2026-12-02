"""
benchmarks/compile_master_table.py
==================================
Tổng hợp kết quả thực nghiệm từ 5 tệp JSON độc lập (M1 -> M5) thành:
1. BẢNG SO SÁNH MASTER IN NGANG KHỔ LỚN (Đúng chuẩn Đồ án Bảng 3.6.3)
2. Báo cáo phân tích so sánh chi tiết các chỉ số F1, Precision, Recall, False Alarm Rate,
   Độ trễ suy luận, và Kích thước bộ nhớ.
TUYỆT ĐỐI KHÔNG SINH BIỂU ĐỒ HÌNH VẼ.
"""

import os
import sys
import json
import numpy as np

# Đảm bảo in tiếng Việt UTF-8 không lỗi console
if sys.stdout:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def compile_table():
    models = ["m1_cielab", "m2_resnet50", "m3_clip", "m4_dinov2_cosine", "m5_proposed_cdmlp"]
    data = {}

    for m in models:
        path = os.path.join(RESULTS_DIR, f"{m}_benchmark_results.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data[m] = json.load(f)
        else:
            print(f"[CẢNH BÁO] Chưa tìm thấy kết quả của {m}. Vui lòng chạy eval_{m}.py trước.")

    if not data:
        print("[LỖI] Chưa có kết quả nào để tổng hợp!")
        return

    print("\n" + "=" * 125)
    print(" BẢNG 3.6.3: SO SÁNH HIỆU NĂNG ĐA MÔ HÌNH TRÊN 5 KỊCH BẢN THỬ THÁCH (D1 -> D5) IN NGANG KHỔ LỚN")
    print("=" * 125)
    headers = [
        "STT", "Mô hình (Model Name)", "Không gian đặc trưng", "Kiến trúc phân loại",
        "Layer", "Params", "Acc D1", "Acc D2-D5", "Macro F1", "FAR D2", "Độ trễ", "Bộ nhớ"
    ]
    print(f"{headers[0]:<4} | {headers[1]:<25} | {headers[2]:<22} | {headers[3]:<26} | {headers[4]:^5} | {headers[5]:^8} | {headers[6]:^8} | {headers[7]:^10} | {headers[8]:^8} | {headers[9]:^8} | {headers[10]:^10} | {headers[11]:^10}")
    print("-" * 155)

    specs = {
        "m1_cielab": {
            "stt": "M1",
            "name": "Heuristic CIELAB (Baseline)",
            "space": "L*a*b* (Delta E)",
            "arch": "Ngưỡng cắt cứng (>25.0)",
            "layers": "0",
            "params": "0",
            "memory": "0 KB"
        },
        "m2_resnet50": {
            "stt": "M2",
            "name": "ResNet-50 + Head",
            "space": "CNN Map (2048-d)",
            "arch": "Linear(2048 -> 4)",
            "layers": "1",
            "params": "8,196",
            "memory": "~97.8 MB"
        },
        "m3_clip": {
            "stt": "M3",
            "name": "CLIP (ViT-B/16)",
            "space": "Visual Token (512-d)",
            "arch": "Linear(512 -> 4)",
            "layers": "1",
            "params": "2,052",
            "memory": "~340 MB"
        },
        "m4_dinov2_cosine": {
            "stt": "M4",
            "name": "DINOv2 Cosine thuần",
            "space": "Patch Tokens (384-d)",
            "arch": "Khoảng cách Cosine",
            "layers": "0",
            "params": "0",
            "memory": "~84.2 MB"
        },
        "m5_proposed_cdmlp": {
            "stt": "M5",
            "name": "DINOv2 + CD-MLP (Đề xuất)",
            "space": "Vi sai Delta f (384-d)",
            "arch": "Bottleneck MLP 3-tầng",
            "layers": "3",
            "params": "53,860",
            "memory": "~0.21 MB"
        }
    }

    markdown_rows = []

    for m in models:
        sp = specs[m]
        if m in data:
            d = data[m]
            sc = d["scenario_metrics"]
            acc_d1 = sc.get("D1", {}).get("accuracy", 0.0) * 100.0
            other_accs = [sc[k]["accuracy"] * 100.0 for k in ["D2", "D3", "D4", "D5"] if k in sc]
            mean_d2_d5 = float(np.mean(other_accs)) if other_accs else 0.0
            all_f1s = [sc[k]["macro_f1"] for k in ["D1", "D2", "D3", "D4", "D5"] if k in sc]
            mean_f1 = float(np.mean(all_f1s)) if all_f1s else 0.0
            far_d2 = sc.get("D2", {}).get("false_alarm_rate", 0.0)
            all_lat = [sc[k]["avg_latency_ms"] for k in ["D1", "D2", "D3", "D4", "D5"] if k in sc]
            mean_lat = float(np.mean(all_lat)) if all_lat else 0.0

            acc_d1_s = f"{acc_d1:.1f}%"
            mean_d2_d5_s = f"{mean_d2_d5:.1f}%"
            f1_s = f"{mean_f1:.4f}"
            far_s = f"{far_d2:.1f}%"
            lat_s = f"{mean_lat:.2f} ms"
        else:
            acc_d1_s = "Chưa chạy"
            mean_d2_d5_s = "--"
            f1_s = "--"
            far_s = "--"
            lat_s = "--"

        print(f"{sp['stt']:<4} | {sp['name']:<25} | {sp['space']:<22} | {sp['arch']:<26} | {sp['layers']:^5} | {sp['params']:^8} | {acc_d1_s:^8} | {mean_d2_d5_s:^10} | {f1_s:^8} | {far_s:^8} | {lat_s:^10} | {sp['memory']:^10}")

        md_row = f"| **{sp['stt']}** | **{sp['name']}** | {sp['space']} | {sp['arch']} | {sp['layers']} | {sp['params']} | {acc_d1_s} | {mean_d2_d5_s} | {f1_s} | {far_s} | {lat_s} | {sp['memory']} |"
        markdown_rows.append(md_row)

    print("=" * 155)

    # Xuất Markdown bảng phục vụ copy vào luận văn
    md_table_path = os.path.join(RESULTS_DIR, "master_table_3_6_3.md")
    with open(md_table_path, "w", encoding="utf-8") as f:
        f.write("### BẢNG 3.6.3: BẢNG SO SÁNH ĐA MÔ HÌNH IN NGANG KHỔ LỚN (ĐỒ ÁN TỐT NGHIỆP)\n\n")
        f.write("| STT | Mô hình (Model Name) | Không gian đặc trưng | Kiến trúc phân loại | Số layer train | Số tham số học | Accuracy (D1) | Accuracy (D2->D5) | Macro F1 | FAR (D2 Glare) | Độ trễ suy luận | Bộ nhớ trọng số |\n")
        f.write("| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in markdown_rows:
            f.write(r + "\n")
    print(f"\n[BÁO CÁO] Đã xuất file Markdown bảng in ngang tại: {md_table_path}")


if __name__ == "__main__":
    compile_table()
