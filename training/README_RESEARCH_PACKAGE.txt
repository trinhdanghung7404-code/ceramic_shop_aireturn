BỘ TÀI LIỆU VÀ MÃ NGUỒN NGHIÊN CỨU THỰC NGHIỆM ĐỘC LẬP CD-MLP (PHIÊN BẢN 4.2)
======================================================================================

Gói tài nguyên này được đóng gói hoàn chỉnh để phục vụ đánh giá độc lập, kiểm chứng khoa học
và tái hiện 100% các kết quả thực nghiệm từ Bước 1 (Defect-Level Aggregation) đến Bước 2 (A/B Ablation).

CẤU TRÚC DANH MỤC TRONG GÓI:

1. DỮ LIỆU ĐẶC TRƯNG & TRỌNG SỐ MÔ HÌNH:
   - dataset_features.pt: Tensor 2.430 vector đặc trưng vi sai DINOv2 (384 chiều) kèm nhãn.
   - dataset_features_group_aware.pt: Tensor có lưu Group metadata (sku_ids, image_ids, patch_indices).
   - defect_head.pt: Checkpoint chính thức mạng CeramicDefectHead (53.860 tham số).
   - ground_truth_defects.json: 456 khuyết tật vật lý chuẩn gốc kèm BBox, SKU, View.

2. MÃ NGUỒN HUẤN LUYỆN & KIỂM ĐỊNH (TRAINING & EVALUATION SCRIPTS):
   - extract_features_group_aware.py: Script trích xuất vector đặc trưng kèm metadata nhóm SKU.
   - train_group_kfold.py: Script thực thi GroupKFold 5-Fold Cross-Validation độc lập theo SKU.
   - run_defect_level_aggregation.py: Script tổng hợp dự đoán 2.430 patch theo 456 khuyết tật vật lý (Bước 1).
   - run_ab_ablation.py: Script thực thi A/B Ablation 4 cấu hình (Veto vs Override) trên 30 ảnh bình lành và 20 test case (Bước 2).

3. MÃ NGUỒN PIPELINE HỆ THỐNG (CORE PIPELINE):
   - core/pipeline.py: Mã nguồn pipeline thực tế chứa cơ chế Dual-Stream, SIFT Rigid Alignment, Dynamic Artwork Suppression, CD-MLP Veto và Sobel Override. Đã tích hợp tham số ablation_mode ("A", "B", "C", "D") và Candidate Audit Log.
   - core/classifier.py: Kiến trúc mạng CeramicDefectHead (384 -> 128 -> 64 -> 4) kèm Dropout & LayerNorm.

4. CHECKPOINTS & BÁO CÁO KẾT QUẢ TỪNG FOLD (MODELS/KFOLD_CHECKPOINTS):
   - fold_1_predictions.json đến fold_5_predictions.json: Lưu chi tiết dự đoán từng patch, nhãn thật, nhãn dự đoán và SKU của từng fold.
   - best_head_fold1.pt đến best_head_fold5.pt: Trọng số của mô hình tốt nhất đạt được trên từng fold.
   - defect_level_evaluation_report.json: Báo cáo phân loại 4 nhóm ở mức khuyết tật vật lý (Completely Detected, Partially Correct, Misclassified, Completely Missed).
   - ab_ablation_results.json: Báo cáo kết quả A/B Ablation 4 cấu hình, Rescue Count, Override Cost, Per-Class Recall và False Alarm Rate.

5. TẬP DỮ LIỆU ĐỐI CHỨNG BÌNH LÀNH VÀ CA TRỌNG ĐIỂM:
   - data/intact_30_benchmark/ (30 ảnh):
     * 20 ảnh bình lành từ Benchmark Case A (B1, B5, B14, B21, B22 x 4 góc chụp).
     * 10 ảnh chụp góc nghiêng/ánh sáng thực tế từ tập âm tính (B2, B3, B4, B6, B7, B8, B9, B10, B11, B12).
     * intact_30_metadata.json: Nhãn xác nhận 100% nguyên vẹn (defect_count = 0).
   - data/focal_cases/ (2 ảnh ca trọng điểm):
     * defect_242_B20_01_front_crack_01.png: Defect ID 242 (B20 Crack, BBox [380, 576, 18, 68]).
     * defect_362_B6_01_front_crack_01.png: Defect ID 362 (B6 Crack, BBox [118, 345, 51, 76]).
     * focal_cases_metadata.json: Tọa độ BBox, kích thước ảnh gốc, nhãn lớp.

HƯỚNG DẪN TÁI HIỆN NHANH:
- Chạy Bước 1: python run_defect_level_aggregation.py
- Chạy Bước 2: python run_ab_ablation.py
