#!/usr/bin/env python3
import sys
import json
import os

sys.stdout.reconfigure(encoding='utf-8')

res_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "kfold_checkpoints", "local_search_ablation_results.json")

with open(res_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("=" * 130)
print(f"{'Configuration':18s} | {'Strict Rec (Cov>=0.35)':22s} | {'Legacy Rec (inter>0)':22s} | {'Intact FA':16s} | {'Art Px > 28.75':15s} | {'Defect 242':10s} | {'Defect 362':10s}")
print("=" * 130)

for name, cfg in data.items():
    st = cfg["case_b"]["strict"]
    leg = cfg["case_b"]["legacy"]
    far_img = cfg["intact_benchmark"]["false_alarm_images"]
    far_rate = cfg["intact_benchmark"]["false_alarm_image_rate"]
    far_cand = cfg["intact_benchmark"]["total_false_candidates"]
    art = cfg["intact_benchmark"]["artwork_pixels_over_threshold"]
    f242 = cfg["focal_cases"]["defect_242_B20"]["detected_strict"]
    f362 = cfg["focal_cases"]["defect_362_B6"]["detected_strict"]
    
    st_str = f"{st['anomaly_recall']:5.1f}% ({st['total_detected']:2d}/14)"
    leg_str = f"{leg['defect_recall']:5.1f}% ({leg['total_detected']:2d}/14)"
    fa_str = f"{far_img:2d}/30 ({far_rate:4.1f}%)"
    
    print(f"{name:18s} | {st_str:22s} | {leg_str:22s} | {fa_str:16s} | {art:15d} | {str(f242):10s} | {str(f362):10s}")

print("=" * 130)
print("\n--- CHI TIET PHAN LOP TUNG LOAI THEO STRICT MATCHING ---")
print(f"{'Configuration':18s} | {'Crack (GT=4)':15s} | {'Chip (GT=5)':15s} | {'Stain (GT=5)':15s} | {'Class Acc (Strict)':18s}")
print("-" * 90)
for name, cfg in data.items():
    st = cfg["case_b"]["strict"]
    crk = f"{st['per_class_anomaly_hit']['crack']}/4"
    chp = f"{st['per_class_anomaly_hit']['chip']}/5"
    stn = f"{st['per_class_anomaly_hit']['stain']}/5"
    cls_rec = f"{st['classification_recall']:5.1f}% ({sum(st['per_class_class_hit'].values())}/14)"
    print(f"{name:18s} | {crk:15s} | {chp:15s} | {stn:15s} | {cls_rec:18s}")

print("\n--- CHI TIET SIGNAL TAI DEFECT 242 (B20 Canvas [622, 626, 18, 68]) ---")
print(f"{'Configuration':18s} | {'dE_pre Max':12s} | {'dE_pre Med':12s} | {'dE_post Max':12s} | {'dE_post Med':12s} | {'Overlap':8s} | {'Strict Hit':10s}")
print("-" * 95)
for name, cfg in data.items():
    f242 = cfg["focal_cases"]["defect_242_B20"]
    pre = f242.get("dE_pre_stats", {})
    post = f242.get("dE_post_stats", {})
    ov = f"{f242.get('artwork_overlap_ratio', 0.0)*100:.1f}%"
    hit = str(f242.get("detected_strict", False))
    print(f"{name:18s} | {pre.get('max', 0.0):12.2f} | {pre.get('median', 0.0):12.2f} | {post.get('max', 0.0):12.2f} | {post.get('median', 0.0):12.2f} | {ov:8s} | {hit:10s}")

print("\n--- CHI TIET SIGNAL TAI DEFECT 362 (B6 Canvas [307, 396, 51, 77]) ---")
print(f"{'Configuration':18s} | {'dE_pre Max':12s} | {'dE_pre Med':12s} | {'dE_post Max':12s} | {'dE_post Med':12s} | {'Cands':8s} | {'Strict Hit':10s}")
print("-" * 95)
for name, cfg in data.items():
    f362 = cfg["focal_cases"]["defect_362_B6"]
    pre = f362.get("dE_pre_stats", {})
    post = f362.get("dE_post_stats", {})
    cands = f362.get("candidate_count", 0)
    hit = str(f362.get("detected_strict", False))
    print(f"{name:18s} | {pre.get('max', 0.0):12.2f} | {pre.get('median', 0.0):12.2f} | {post.get('max', 0.0):12.2f} | {post.get('median', 0.0):12.2f} | {cands:8d} | {hit:10s}")
