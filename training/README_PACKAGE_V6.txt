# CERAMIC DEFECT AI INSPECTION - REPRODUCIBILITY RESEARCH PACKAGE
================================================================================
Phiên bản: 6.0 (Factorial 4x3 Local Search & Multi-Defect Verification)
Thời gian đóng gói: {}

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
