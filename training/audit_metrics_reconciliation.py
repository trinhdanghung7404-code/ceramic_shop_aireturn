import os
import sys
import json
import numpy as np

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
REPORT_FILE = os.path.join(BASE_DIR, "data", "final_audit_report_pipeline_2280.json")
OUT_RECON_FILE = os.path.join(BASE_DIR, "data", "audit_metrics_reconciliation.json")

def generate_reconciliation():
    raw_data = json.load(open(REPORT_FILE, "r", encoding="utf-8"))
    
    scenarios = ["D1", "D2", "D3", "D4", "D5"]
    sc_names = {
        "D1": "D1 (Standard Benchmark - Chuẩn)",
        "D2": "D2 (Specular Glare - Lóa sáng)",
        "D3": "D3 (Illumination - Ánh sáng)",
        "D4": "D4 (Perspective Tilt - Rung/Lệch)",
        "D5": "D5 (Intricate Artistry - Hoa văn)"
    }
    
    reconciliation = {
        "metadata": {
            "title": "BÁO CÁO ĐỐI SOÁT & KIỂM TOÁN TÍNH NHẤT QUÁN TOÀN DIỆN 2.280 ẢNH BENCHMARK",
            "auditor": "Independent Technical Auditor (Google DeepMind Antigravity)",
            "benchmark_root": r"E:\Ceramic_Defect_Benchmark",
            "total_images": 2280,
            "images_per_scenario": 456,
            "gt_distribution_per_scenario": {"crack": 152, "chip": 152, "stain": 152, "normal": 0},
            "intact_dataset": {"dataset_path": "data/intact_30_benchmark", "total_intact_images": 30, "false_positives": 0, "fpr": 0.0}
        },
        "scenarios": {},
        "discrepancy_list": []
    }
    
    for sc in scenarios:
        data = raw_data[sc]
        tp = data["tp"]
        fp = data["fp"]
        fn = data["fn"]
        gt = data["gt_counts"]
        
        # Calculate true metrics
        # Precision = TP / (TP + FP)
        # Recall = TP / (TP + FN)
        # F1 = 2 * P * R / (P + R)
        classes = ["crack", "chip", "stain"]
        per_class_calc = {}
        f1_values = []
        
        for c in classes:
            c_tp = tp[c]
            c_fp = fp[c]
            c_fn = fn[c]
            
            p = c_tp / max(1, c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
            r = c_tp / max(1, c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
            f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
            
            per_class_calc[c] = {
                "tp": c_tp, "fp": c_fp, "fn": c_fn, "gt": gt[c],
                "precision_pct": round(p * 100, 2),
                "recall_pct": round(r * 100, 2),
                "f1_score": round(f1, 4),
                "reported_precision": data["per_class"][c]["precision"],
                "reported_recall": data["per_class"][c]["recall"],
                "reported_f1": data["per_class"][c]["f1"],
                "is_reproducible": (round(p * 100, 2) == data["per_class"][c]["precision"] and
                                    round(r * 100, 2) == data["per_class"][c]["recall"] and
                                    round(f1, 4) == data["per_class"][c]["f1"])
            }
            f1_values.append(f1)
            
        macro_f1_calc = round(float(np.mean(f1_values)), 4)
        
        # Image-Level Damage Flag Rate vs True Defect Localization Recall
        total_processed = data["processed"]
        # Damage detection rate reported
        reported_ddr = data["damage_detection_rate"]
        
        # True defect localization recall: (TP_crack + TP_chip + TP_stain) / Total GT defects
        total_gt_defects = sum(gt.values())
        total_tp = sum(tp.values())
        true_defect_recall = round((total_tp / float(total_gt_defects)) * 100.0, 2)
        
        # FP Analysis
        total_fp_boxes = sum(fp.values())
        off_target_fp = data["off_target_fp"]
        misclassified = data["misclassified"]
        fp_per_image = round(off_target_fp / float(total_processed), 3)
        
        # Construct approximate 4x4 Confusion Matrix
        # GT Rows: Crack, Chip, Stain
        # Pred Cols: Crack, Chip, Stain, Thread/Ribbon, Background/Missed
        conf_matrix = {
            "crack": {
                "pred_crack (TP)": tp["crack"],
                "pred_other_or_missed (FN)": fn["crack"],
                "total_gt": gt["crack"]
            },
            "chip": {
                "pred_chip (TP)": tp["chip"],
                "pred_other_or_missed (FN)": fn["chip"],
                "total_gt": gt["chip"]
            },
            "stain": {
                "pred_stain (TP)": tp["stain"],
                "pred_other_or_missed (FN)": fn["stain"],
                "total_gt": gt["stain"]
            }
        }
        
        reconciliation["scenarios"][sc] = {
            "name": sc_names[sc],
            "total_images": total_processed,
            "latency": {
                "mean_ms": round(data["mean_latency_ms"], 2),
                "p95_ms": round(data["p95_latency_ms"], 2)
            },
            "confusion_matrix": conf_matrix,
            "per_class": per_class_calc,
            "macro_f1": {
                "calculated": macro_f1_calc,
                "reported": data["macro_f1"],
                "is_reproducible": macro_f1_calc == data["macro_f1"]
            },
            "damage_rate_audit": {
                "reported_name": "damage_detection_rate",
                "reported_value_pct": round(reported_ddr, 2),
                "correct_metric_name": "Image-Level Damage Flag Rate (Rejection Rate)",
                "formula": "sum(is_damaged == True) / total_images * 100",
                "numerator": int(round(reported_ddr * total_processed / 100.0)),
                "denominator": total_processed,
                "true_defect_recall_pct": true_defect_recall,
                "divergence_explanation": f"Reported rate ({round(reported_ddr, 1)}%) reflects any image flagged defective (even by false alarm), whereas true defect recall is only {true_defect_recall}%."
            },
            "false_positive_audit": {
                "normal_images_count": 0,
                "note_on_normal_images": "E: benchmark contains exclusively synthetic defect-injected images (0 normal images). 30 pure Intact vases tested separately achieve 0 FP (FPR = 0.0%).",
                "total_detected_fp_boxes": total_fp_boxes,
                "off_target_fp_clusters": off_target_fp,
                "misclassified_gt_defects": misclassified,
                "fp_per_image": fp_per_image,
                "fp_by_class": fp
            }
        }
    
    # Audit discrepancy items
    reconciliation["discrepancy_list"] = [
        {
            "id": "DISCREPANCY_01",
            "type": "METRIC_NAMING_CONFUSION",
            "severity": "CRITICAL",
            "title": "Nhầm lẫn giữa 'Damage Flag Rate' và 'True Defect Recall'",
            "description": "Chỉ số 'damage_detection_rate' (52.6% - 96.9%) chỉ là tỷ lệ ảnh có is_damaged == True. Trong kịch bản D5, tỷ lệ này đạt 96.93% nhưng Recall khuyết tật thật chỉ là 24.12% (110/456). Khác biệt 72.81% là do 551 cụm báo động giả kích hoạt cờ is_damaged.",
            "impact": "Tạo ấn tượng sai lầm rằng hệ thống nhận diện tốt trong môi trường hoa văn phức tạp, trong khi thực chất hệ thống bị 'ngộ độc' báo động giả."
        },
        {
            "id": "DISCREPANCY_02",
            "type": "COORDINATE_NORMALIZATION_MISMATCH",
            "severity": "CRITICAL",
            "title": "Lệch hệ tọa độ chuẩn hóa giữa Pipeline và Script Đánh Giá (Audit Script)",
            "description": "Trong pipeline, x_norm được chuẩn hóa theo độ rộng lát cắt thân bình tại hàng y (w_vase_y). Tại cổ/miệng bình, w_vase_y rất hẹp (~200px), khiến vết mẻ mép vành có x_norm ≈ 0.89. Script đánh giá lại tính gt_x_norm theo chiều rộng ảnh gốc (628px), cho ra gt_x_norm ≈ 0.60. Khoảng cách Euclidean = 0.288 > ngưỡng 0.15 của script đánh giá.",
            "impact": "Khiến các ca Chip phát hiện đúng 100% tại miệng bình (ví dụ: B1_01_front_chip_00 trả về 'CHIP 99%') bị script đánh giá phán quyết là 'Không khớp' (FN), đẩy kết quả Chip TP về 0 trên kịch bản chuẩn D1."
        },
        {
            "id": "DISCREPANCY_03",
            "type": "PHYSICAL_HEURISTIC_OVER_RESTRICTION",
            "severity": "HIGH",
            "title": "Ngưỡng cứng y_norm <= 0.08 loại bỏ toàn bộ Chip trên thân và đáy bình",
            "description": "Trong core/pipeline.py dòng 717, điều kiện is_chip quy định cứng y_norm <= 0.08 (chỉ chấp nhận mẻ ở vành miệng). Trong 152 ca Chip Ground Truth, có tới 81 ca trên thân bình (0.08 < y_norm <= 0.85) và 36 ca tại đáy bình (y_norm > 0.85). Đồng thời dòng 734 (Monochrome Gate) loại bỏ mọi ứng viên y > 160 có mean_chroma < 8.0.",
            "impact": "Khiến 117/152 ca Chip (77%) không thể được gán nhãn Chip. Nếu được phát hiện qua độ biến thiên màu, chúng bị ép phân lớp thành Stain hoặc Thread."
        },
        {
            "id": "DISCREPANCY_04",
            "type": "DATASET_STRUCTURE_MISINTERPRETATION",
            "severity": "MEDIUM",
            "title": "Hiểu nhầm số lượng ảnh Normal trong Benchmark E:",
            "description": "Tập benchmark D1–D5 trên ổ E: hoàn toàn là ảnh lỗi (152 Crack, 152 Chip, 152 Stain mỗi kịch bản). Không có ảnh Normal thuần túy trong 2.280 ảnh này. Chỉ số False Positive trên ảnh lỗi thực chất gồm 2 thành phần: Misclassified (đúng vị trí nhưng sai nhãn) và Off-target FP (nhiễu hoa văn, lóa đèn). Bộ 30 ảnh Intact thực sự nằm riêng tại data/intact_30_benchmark/ và đạt FPR = 0.0%.",
            "impact": "Cần phân định rạch ròi giữa False Positive trên ảnh lành (FPR = 0.0%) và False Positive cụm cục bộ trên ảnh lỗi (0.46 - 1.55 cụm/ảnh)."
        }
    ]
    
    with open(OUT_RECON_FILE, "w", encoding="utf-8") as f:
        json.dump(reconciliation, f, ensure_ascii=False, indent=2)
    print(f"[RECONCILIATION] Đã hoàn thành đối soát số liệu và lưu: {OUT_RECON_FILE}")

if __name__ == "__main__":
    generate_reconciliation()
