#!/usr/bin/env python3
"""
Monitor script for Factorial 4x3 Local Search Experiment
Checks status, completed configs, and prints live summary.
"""

import os
import sys
import json
import glob

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_JSON = os.path.join(BASE_DIR, "models", "kfold_checkpoints", "local_search_ablation_results.json")

def check_status():
    if os.path.exists(RES_JSON):
        print(f"[STATUS] Hoàn thành toàn bộ thực nghiệm! Đã có {RES_JSON}")
        with open(RES_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Tổng số cấu hình đã lưu: {len(data)} / 12")
        for name, cfg in data.items():
            st = cfg["case_b"]["strict"]
            leg = cfg["case_b"]["legacy"]
            far = cfg["intact_benchmark"]["false_alarm_images"]
            art = cfg["intact_benchmark"]["artwork_pixels_over_threshold"]
            f242 = cfg["focal_cases"]["defect_242_B20"]["detected_strict"]
            f362 = cfg["focal_cases"]["defect_362_B6"]["detected_strict"]
            print(f"  {name:18s} | Strict Rec: {st['anomaly_recall']:5.1f}% ({st['total_detected']:2d}/14) | Leg Rec: {leg['defect_recall']:5.1f}% ({leg['total_detected']:2d}/14) | Intact FA: {far:2d}/30 | Art px: {art:6d} | F242: {str(f242):5s} | F362: {str(f362):5s}")
        return True
    else:
        print("[STATUS] Thực nghiệm đang chạy trong nền...")
        return False

if __name__ == "__main__":
    check_status()
