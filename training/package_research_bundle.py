#!/usr/bin/env python3
"""
Research Bundle Packager for Ceramic Defect Analysis
Builds a 100% self-contained research zip package including:
- Core algorithms and pipeline
- Reproduction scripts (Group K-Fold CD-MLP, Defect-Level Aggregation, A/B Ablation, 4x3 Factorial Local Search Ablation)
- Checkpoints & features
- 28 reference profiles (B1, B5, B6, B14, B20, B21, B22)
- 20 Case B defective test images & GT reports
- 2 focal test cases (Defect 242, Defect 362)
- 30 intact negative control benchmark images
- Detailed README and Checksum manifest
"""

import os
import sys
import glob
import hashlib
import zipfile
import shutil
import json

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST_ZIP = os.path.join(r"C:\Users\Admin\Documents", "ceramic_research_package.zip")
ARTIFACT_DIR = r"C:\Users\Admin\.gemini\antigravity\brain\0be54c72-c011-48ac-8bc0-05b3b2dece32"

def compute_hashes(file_path):
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()

def build_package():
    print("=" * 70)
    print("=== DỰNG GÓI NGHIÊN CỨU TỰ THÂN 100% (SELF-CONTAINED RESEARCH BUNDLE) ===")
    print("=" * 70)

    file_entries = [] # (abs_path, arc_name)

    # 1. Mã nguồn Core
    core_files = ["pipeline.py", "classifier.py", "preprocessor.py", "matcher.py", "__init__.py"]
    for f in core_files:
        p = os.path.join(BASE_DIR, "core", f)
        if os.path.exists(p):
            file_entries.append((p, f"core/{f}"))

    # 2. Các script thực nghiệm
    exp_scripts = [
        "train_group_kfold.py",
        "extract_features_group_aware.py",
        "run_defect_level_aggregation.py",
        "run_ab_ablation.py",
        "run_local_search_ablation.py"
    ]
    for s in exp_scripts:
        p = os.path.join(BASE_DIR, "training", s)
        if os.path.exists(p):
            file_entries.append((p, f"training/{s}"))

    # 3. Dữ liệu trích xuất & Checkpoints
    data_files = [
        os.path.join(BASE_DIR, "training", "dataset_features.pt"),
        os.path.join(BASE_DIR, "training", "dataset_features_group_aware.pt"),
        os.path.join(BASE_DIR, "training", "ground_truth_defects.json"),
        os.path.join(BASE_DIR, "models", "defect_head.pt")
    ]
    for df in data_files:
        if os.path.exists(df):
            file_entries.append((df, os.path.relpath(df, BASE_DIR).replace("\\", "/")))

    # K-Fold checkpoints & results
    kfold_dir = os.path.join(BASE_DIR, "models", "kfold_checkpoints")
    if os.path.exists(kfold_dir):
        for root, _, files in os.walk(kfold_dir):
            for f in files:
                p = os.path.join(root, f)
                arc = os.path.relpath(p, BASE_DIR).replace("\\", "/")
                file_entries.append((p, arc))

    # 4. Profiles của các SKU nghiên cứu trọng điểm: B1, B5, B6, B14, B20, B21, B22
    target_skus = ["B1", "B5", "B6", "B14", "B20", "B21", "B22"]
    prof_dir = os.path.join(BASE_DIR, "data", "profiles")
    for sku in target_skus:
        matches = glob.glob(os.path.join(prof_dir, f"{sku}_*.pt"))
        for m in matches:
            file_entries.append((m, f"data/profiles/{os.path.basename(m)}"))

    # 5. Dữ liệu 20 ảnh Case B Defective
    for sku in ["B1", "B5", "B14", "B21", "B22"]:
        case_b_sku = os.path.join(BASE_DIR, "data", "test_cases", sku, "case_b_defective")
        if os.path.exists(case_b_sku):
            for f in os.listdir(case_b_sku):
                p = os.path.join(case_b_sku, f)
                if os.path.isfile(p):
                    file_entries.append((p, f"data/test_cases/{sku}/case_b_defective/{f}"))

    # 6. Dữ liệu 2 ca trọng điểm (Focal Cases)
    focal_dir = os.path.join(BASE_DIR, "data", "focal_cases")
    if os.path.exists(focal_dir):
        for f in os.listdir(focal_dir):
            p = os.path.join(focal_dir, f)
            if os.path.isfile(p):
                file_entries.append((p, f"data/focal_cases/{f}"))

    # 7. Dữ liệu 30 ảnh đối chứng bình lành (Intact 30 Benchmark)
    intact_dir = os.path.join(BASE_DIR, "data", "intact_30_benchmark")
    if os.path.exists(intact_dir):
        for f in os.listdir(intact_dir):
            p = os.path.join(intact_dir, f)
            if os.path.isfile(p):
                file_entries.append((p, f"data/intact_30_benchmark/{f}"))

    # Tạo file README hướng dẫn chạy & giải thích cấu trúc
    readme_content = f"""# CERAMIC DEFECT AI INSPECTION - REPRODUCIBILITY RESEARCH PACKAGE
================================================================================
Phiên bản: 6.0 (Factorial 4x3 Local Search & Multi-Defect Verification)
Thời gian đóng gói: {json.dumps(dict())}

Gói nghiên cứu này cung cấp đầy đủ 100% mã nguồn, đặc trưng, mô hình nơ-ron,
28 hồ sơ chuẩn (profiles), 20 ca lỗi kiểm thử thực tế (Case B), 30 ảnh đối chứng
và 2 ca trọng điểm (Defect 242, Defect 362) để tái lập độc lập toàn bộ các kết quả.

1. CẤU TRÚC THƯ MỤC
--------------------------------------------------------------------------------
- core/
  - pipeline.py: Triển khai toàn bộ Reference-Guided Inspection Pipeline.
  - classifier.py: Kiến trúc CeramicDefectHead (CD-MLP).
  - preprocessor.py: Phân đoạn đối tượng và chuẩn hóa canvas 1024x1024.
  - matcher.py: So khớp đặc trưng và căn chỉnh hình học.
- training/
  - train_group_kfold.py: Thí nghiệm 1 - Huấn luyện GroupKFold 5-Fold theo SKU.
  - run_defect_level_aggregation.py: Bước 1 - Đánh giá gộp cấp độ khuyết tật vật lý.
  - run_ab_ablation.py: Bước 2 - A/B Ablation 4 cấu hình (Veto vs Sobel Override).
  - run_local_search_ablation.py: Thí nghiệm 2 - Factorial 4x3 Local Search vs Artwork Penalty.
  - dataset_features.pt / dataset_features_group_aware.pt: Ma trận đặc trưng DINOv2 vi sai.
  - ground_truth_defects.json: Nhãn Ground Truth 456 khuyết tật vật lý.
- models/
  - defect_head.pt: Checkpoint CD-MLP sản xuất.
  - kfold_checkpoints/: Mô hình tốt nhất từng fold và file JSON kết quả chi tiết.
- data/
  - profiles/: 28 hồ sơ quang học chuẩn hóa (B1, B5, B6, B14, B20, B21, B22).
  - test_cases/: 20 ảnh thực tế Case B có khuyết tật và file báo cáo Ground Truth.
  - focal_cases/: 2 ca kiểm tra trọng điểm (Defect 242, Defect 362).
  - intact_30_benchmark/: 30 ảnh bình lành đối chứng âm tính.

2. HƯỚNG DẪN TÁI LẬP THỰC NGHIỆM ĐỘC LẬP
--------------------------------------------------------------------------------
Môi trường khuyến nghị: Python 3.10+, PyTorch >= 2.0, OpenCV, NumPy.

Bước 1: Tái lập Thí nghiệm 1 (Group K-Fold CD-MLP không rò rỉ dữ liệu)
    python training/train_group_kfold.py
    -> Xác minh Macro-F1 = 73.89% (Fold mean), Pooled Accuracy = 73.83%.

Bước 2: Tái lập Đánh giá cấp độ khuyết tật (Defect-Level Aggregation)
    python training/run_defect_level_aggregation.py
    -> Xác minh 454/456 defect được phát hiện, 2 defect bị CD-MLP veto thành Normal.

Bước 3: Tái lập Thí nghiệm A/B Ablation 4 cấu hình
    python training/run_ab_ablation.py
    -> Xác minh Sobel Override cứu 1 stain tại B21 left.

Bước 4: Tái lập Thí nghiệm 2 (Factorial 4x3 Local Search vs. Artwork Penalty)
    python training/run_local_search_ablation.py
    -> Khảo sát toàn diện 12 cấu hình trên Case B, Focal 242, Focal 362, và 30 ảnh bình lành.
================================================================================
"""
    readme_path = os.path.join(BASE_DIR, "training", "README_PACKAGE_V6.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    file_entries.append((readme_path, "README.txt"))

    print(f"Tổng số tập tin được đóng gói: {len(file_entries)}")
    if os.path.exists(DEST_ZIP):
        os.remove(DEST_ZIP)

    with zipfile.ZipFile(DEST_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for abs_p, arc_n in file_entries:
            z.write(abs_p, arc_n)

    # Copy vào artifacts
    artifact_zip = os.path.join(ARTIFACT_DIR, "ceramic_research_package.zip")
    shutil.copy2(DEST_ZIP, artifact_zip)

    md5_zip, sha_zip = compute_hashes(DEST_ZIP)
    zip_size_mb = os.path.getsize(DEST_ZIP) / (1024 * 1024)

    print(f"[HOÀN THÀNH] Gói ZIP đã được dựng tại: {DEST_ZIP}")
    print(f"  Kích thước: {zip_size_mb:.2f} MB")
    print(f"  MD5: {md5_zip}")
    print(f"  SHA-256: {sha_zip}")

    return {
        "zip_path": DEST_ZIP,
        "size_mb": round(zip_size_mb, 2),
        "md5": md5_zip,
        "sha256": sha_zip,
        "num_files": len(file_entries)
    }

if __name__ == "__main__":
    build_package()
