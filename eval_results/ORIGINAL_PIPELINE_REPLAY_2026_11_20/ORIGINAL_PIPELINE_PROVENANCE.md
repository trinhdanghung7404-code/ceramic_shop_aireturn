# ORIGINAL DUAL-STREAM PIPELINE — SYSTEM PROVENANCE & ARCHITECTURAL BASELINE

**Document ID:** `ORIGINAL-PIPELINE-PROVENANCE-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY — FROZEN REPLAY  
**Baseline Repository:** `C:\Users\Admin\Documents\Module4_AIReturn`  
**Evaluation Scope:** 93 Annotated Images (30 Certified Normal + 63 Defect GT)  
**Production Integrity:** ABSOLUTELY ZERO CODE / WEIGHT / CONFIGURATION / THRESHOLD EDITS  

---

## I. MỤC TIÊU VÀ NGUYÊN TẮC ĐÓNG BĂNG HỆ THỐNG

Tài liệu này xác nhận nguồn gốc, tính toàn vẹn byte và thông số cấu hình nguyên trạng của thuật toán kiểm tra gốm sứ ban đầu (**Original Dual-Stream Ceramic Inspection Pipeline**) trước khi tiến hành đối đầu thực nghiệm ghép cặp (Paired Comparative Evaluation) với V3-D.

### Cam kết nguyên tắc kiểm toán:
1. **Không sửa đổi mã nguồn:** Toàn bộ các tệp nguồn trong `core/`, `models/`, `training/` được giữ nguyên 100%.
2. **Không thay đổi trọng số (Model Weights):** Checkpoint mạng nơ-ron `defect_head.pt` được nạp nguyên vẹn từ bản huấn luyện ban đầu.
3. **Không tinh chỉnh ngưỡng (No Threshold Tuning):** Giữ nguyên toàn bộ các tham số mặc định: `local_search_k = 7`, `artwork_penalty = 40.0`, `sobel_threshold = 450.0`, `ablation_mode = "B"`.
4. **Không chọn lọc mẫu (No Sample Cherry-Picking):** Đánh giá đầy đủ trên đúng 93 ảnh đã được kiểm toán của V3-D.

---

## II. BẢNG TRUY NGUYÊN CÁC THÀNH PHẦN CỐT LÕI (PROVENANCE TABLE)

| Thành phần | Đường dẫn tệp nguồn (Source Path) | SHA-256 Checksum | Cấu hình & Tham số chuẩn (Configuration) | Trạng thái xác minh |
| :--- | :--- | :--- | :--- | :---: |
| **Pipeline Core** | `core/pipeline.py` | `88f2ed9fe184776f4a189da5030e47efc3debca7e7802ed04a02115681d62118` | `ReferencePipeline`: Điều phối 2 luồng vi sai, Local Search, Artwork Filtering, Veto Gate | **VERIFIED** |
| **Classifier Head** | `core/classifier.py` | `4995054ef34019977f84e3cc7069544b51c317bcda5b03848ec0b577bc62c9da` | `CeramicDefectHead`: MLP 3 lớp (384 $\to$ 192 $\to$ 96 $\to$ 4) với LayerNorm, Dropout(0.2) | **VERIFIED** |
| **Preprocessor** | `core/preprocessor.py` | `c487403ed3f0222de7f78e3c36045af6ef9799d5a3ef083445f7524de88a0e50` | `clean_rembg_image`: Chuẩn hóa canvas $1024 \times 1024$, bóc nền men sứ trắng | **VERIFIED** |
| **CD-MLP Weights** | `models/defect_head.pt` | `64e1be9815890217f85bf60417914878baffcf50c8404beb2c12f843c7836504` | Checkpoint PyTorch gốc phân loại 4 lớp (0: Normal, 1: Crack, 2: Chip, 3: Stain) | **VERIFIED** |
| **DINOv2 Backbone** | `cache/torch/hub/.../dinov2_vits14` | Local Torch Cache (E:) | ViT-S/14 patch 14px, trích xuất đặc trưng vi sai $\Delta f = \|f_{\text{ret}} - f_{\text{ref}}\| \in \mathbb{R}^{384}$ | **VERIFIED** |
| **Reference Profiles** | `data/profiles/*_profile.pt` | Multi-file database | 93/93 cấu hình golden profile gốc: reference BGR, foreground mask, edge tolerance map | **VERIFIED** |

---

## III. CHI TIẾT THUẬT TOÁN VÀ CƠ CHẾ VẬN HÀNH NGUYÊN BẢN

```mermaid
flowchart TD
    Input["Return Image (1024x1024)"] --> RemBG["Foreground Extraction (clean_rembg_image)"]
    Ref["Golden Profile (Reference)"] --> AlignCheck["Rigid Partial Affine Alignment (SIFT+RANSAC)"]
    RemBG --> AlignCheck
    AlignCheck -->|Matches >= 12 & scale in 0.88..1.15| SIFT_Success["SIFT-Warped Reference"]
    AlignCheck -->|Inliers < 12 or Scale out of bounds| Sil_Fallback["Silhouette Contour Fallback"]
    SIFT_Success --> Gate["Alignment Quality Gate (IoU >= 0.60 & valid_px >= 500)"]
    Sil_Fallback --> Gate
    Gate -->|Failed| Review["VERDICT: NEEDS_REVIEW"]
    Gate -->|Passed| Comp["CIELab Photometric Compensation (off_L, off_a, off_b)"]
    Comp --> Stream1["STREAM 1: Direct Chromatic Anomaly (Purity >= 0.14)"]
    Comp --> Stream2["STREAM 2: Mechanical Sobel Difference & Local Search 7x7"]
    Stream1 --> Stream1_Out["Thread / Ribbon / Saturated Stain"]
    Stream2 --> Artwork["Dynamic Artwork Penalty (40.0) & Sobel Gate (450.0)"]
    Artwork --> CandGen["Contour Candidates (Area >= 35)"]
    CandGen --> DINO["DINOv2 Differential Feature Extraction (Delta f)"]
    DINO --> CDMLP["CeramicDefectHead Inference (P_normal, P_crack, P_chip, P_stain)"]
    CDMLP --> Veto["Normal Veto Gate (P_normal >= 0.65 or pred_class == 0)"]
    Veto -->|Veto Triggered & NOT Override Eligible| Reject["Veto Rejected (Suppress False Alarm)"]
    Veto -->|Override Eligible or P_normal < 0.65| Harmonize["Physical-Neural Harmonization"]
    Harmonize --> Accepted["Final Accepted Defect Items"]
    Stream1_Out --> Accepted
    Accepted --> Decision{"defect_count == 0?"}
    Decision -->|Yes| Pass["VERDICT: INTACT (PASS)"]
    Decision -->|No| Fail["VERDICT: DEFECTIVE / SEVERE_DAMAGE (FAIL)"]
```

### 1. Cơ chế Căn chỉnh (Alignment Stage)
- **SIFT + RANSAC:** Tạo 2500 đặc trưng SIFT, ghép cặp BFMatcher(NORM_L2), lọc RANSAC với reprojection threshold = 5.0. Yêu cầu tối thiểu 12 inliers, tỷ lệ scale $0.88 \le s \le 1.15$, góc xoay $\le 25^\circ$.
- **Silhouette Fallback:** Nếu SIFT thất bại, tự động co giãn theo tỷ lệ bounding box thân bình (contour silhouette) với $0.80 \le s \le 1.20$.
- **Alignment Quality Gate:** Nếu số pixel hợp lệ sau căn chỉnh $< 500\text{ px}$ hoặc (dùng Silhouette mà IoU $< 0.60$), pipeline lập tức dừng và phát ra verdict `NEEDS_REVIEW`.

### 2. Cân bằng Phơi sáng và Lọc Dung sai vi mô (CIELab & Local Search)
- Tính trung vị độ lệch màu $\Delta L, \Delta a, \Delta b$ trên toàn bộ vùng men bình hợp lệ để bù trừ hoàn toàn ánh sáng phòng chụp.
- **Local Search $7 \times 7$:** Quét lân cận bán kính $\pm 3\text{ px}$ trên ảnh tham chiếu để tìm giá trị $\Delta E$ nhỏ nhất, triệt tiêu sai số căn chỉnh ranh giới nét vẽ.
- **Dynamic Artwork Edge Filtering:** Phạt $40.0\text{ CIELab units}$ tại các vùng có hoa văn họa tiết của bình mẫu, ngoại trừ vùng vành miệng (rim zone) hoặc vết ố đậm màu men (chroma $\ge 12.0$).

### 3. Kiến trúc Luồng kép (Dual-Stream Architecture)
- **Stream 1 (Chromatic):** Quét trực tiếp trên thân bình thực tế, tính toán độ tinh khiết màu đỏ/xanh (Red/Blue Purity). Phát hiện trực tiếp dị vật ngoại lai (sợi chỉ mảnh, ruy-băng, vết sơn ngoại lai) mà không phụ thuộc ma trận SIFT.
- **Stream 2 (Mechanical):** Tính vi sai gradient Sobel tần số cao (`delta_sobel = max(0, mag_ret - mag_ref_dil)`). Trích xuất các ứng viên có diện tích $\ge 35\text{ px}^2$, thỏa mãn ngưỡng nứt/mẻ/ố.

### 4. Cổng Kiểm chứng Nơ-ron DINOv2 và CD-MLP (Normal Veto & Override)
- Trích xuất token vi sai cấp patch $14 \times 14$ từ tầng ẩn cuối cùng của `dinov2_vits14`.
- Mạng nơ-ron `CeramicDefectHead` tính toán xác suất 4 phân lớp:
  $$P = \text{Softmax}(\text{MLP}(\Delta f)) = [P_{\text{normal}}, P_{\text{crack}}, P_{\text{chip}}, P_{\text{stain}}].$$
- **Normal Veto (Mode B):** Nếu $P_{\text{normal}} \ge 0.65$ hoặc $\text{argmax}(P) == 0$, ứng viên sẽ bị loại trừ (Veto Rejected) để tránh báo động giả trên ảnh bình thường.
- **Veto Override:** Quyền phủ quyết bị vô hiệu hóa nếu ứng viên thỏa mãn điều kiện khuyết tật vật lý nghiêm trọng:
  - Nứt sâu: Sobel cực đại $\ge 500.0$ và $\Delta L \le -40.0$.
  - Mẻ vành: Nằm ở 8% đỉnh miệng bình ($y_{\text{norm}} \le 0.08$) và ($\Delta L \le -10.0$ hoặc Sobel $\ge 180.0$).
  - Vết ố đậm: Độ bão hòa $\text{Chroma} \ge 11.5$ và ($\Delta L \le -15.0$ hoặc $\text{Area} \ge 35\text{ px}^2$).

---
**Xác nhận tuân thủ:** Toàn bộ quá trình chạy lại (replay) được thực thi độc lập trên đúng 93 ảnh mà không có bất kỳ dòng code nào bị can thiệp.
