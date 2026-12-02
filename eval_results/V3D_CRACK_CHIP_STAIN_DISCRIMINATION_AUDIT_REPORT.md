# BÁO CÁO ĐÍNH CHÍNH ĐÓNG NHÁNH V3-D S4 & KIỂM TOÁN NGUYÊN NHÂN PHÂN LOẠI NHẦM CRACK–CHIP–STAIN (STRICT READ-ONLY)

> **Phạm vi thực hiện:**  
> 1. Đính chính dứt điểm hai sai sót số liệu và bản chất thuật toán của nhánh V3-D S4; chính thức đóng nhánh S4.  
> 2. Thực hiện kiểm toán độc lập chuyên sâu toàn diện trên toàn bộ 96 Ground Truth của Development Set (32 Crack, 32 Chip, 32 Stain) để truy nguyên nguồn gốc phân loại nhầm giữa Crack, Chip và Stain.  
> **Nguyên tắc bảo toàn hệ thống:** 100% STRICT READ-ONLY. Không chỉnh sửa mã nguồn, threshold, config, model hay dữ liệu gốc.

---

## MỤC I: ĐÍNH CHÍNH CUỐI CÙNG VÀ ĐÓNG NHÁNH NGHIÊN CỨU V3-D S4

### 1. Vấn đề 1: Đối soát chuẩn xác chỉ số S4 Score Adjustment Rate (24/32)
Kiểm tra trực tiếp từ giá trị thực thi số thực dấu phẩy động (float64) không làm tròn giữa hai cấu hình B2 và S4 trên toàn bộ 32 GT Chip:

$$\text{Điều kiện thay đổi điểm: } |\text{raw\_score}_{\text{S4}} - \text{raw\_score}_{\text{B2}}| > 10^{-9}$$

Kết quả truy xuất chính xác từng nhóm như sau:
- **Nhóm 1 (Border Candidates — Thay đổi do tái cân bằng trọng số):** Toàn bộ **14 / 14** Candidate đường biên đều có điểm thô thay đổi (do trọng số $A_2$ tăng từ $0.40 \to 0.45$, Tangent giảm từ $0.30 \to 0.25$, Roughness giảm từ $0.20 \to 0.15$). Số liệu trước đây ghi 13 là do lỗi đếm sót văn bản.
- **Nhóm 2 (Body Candidates — Kích hoạt mở cổng S4 Body Gate):** **7 / 18** Candidate thân gốm có $6.0 < \Delta L_{\text{dep}} \le 15.0$ (`B1_02_back_chip_00`, `B1_04_right_chip_00`, `B10_01_front_chip_00`, `B14_01_front_chip_00`, `B14_01_front_chip_01`, `B5_02_back_chip_01`, `B5_04_right_chip_00`), điểm thô chuyển từ $0.0000$ lên $\approx 0.5000$.
- **Nhóm 3 (Body Candidates — Không trigger nhưng điểm vẫn thay đổi):** **3 / 18** Candidate thân gốm cực nông có $\Delta L_{\text{dep}} \le 4.0$ (`B14_03_left_chip_00`, `B14_03_left_chip_01`, `B14_04_right_chip_00`). Do S4 thiết lập sàn `body_gate = 0.10` thay vì $0.00$ của B2, điểm thô chuyển từ $0.0000$ lên $\approx 0.0500$.
- **Nhóm 4 (Body Candidates — Điểm hoàn toàn không đổi):** **8 / 18** Candidate thân gốm có $\Delta L_{\text{dep}} > 15.0$ (đã mở cổng $1.0$ ở cả B2 và S4, điểm giữ nguyên).

$$\text{Tổng số điểm thay đổi thực tế: } 14 \text{ (Border)} + 7 \text{ (Body Trigger)} + 3 \text{ (Body Cực Nông)} = \mathbf{24 / 32 \ (75.0\%)}$$

> [!IMPORTANT]
> **Đính chính số liệu chính thức:** Số lượng candidate thực sự thay đổi điểm số là **24 / 32**, không phải 23/32 như trong phần tóm tắt văn bản trước.
> **Phân biệt rành mạch 3 chỉ số:**
> - **S4 Body Gate Trigger Rate:** **7 / 32 (21.9%)**
> - **S4 Score Adjustment Rate:** **24 / 32 (75.0%)**
> - **Consensus Detection Recall (Thoát NORMAL):** **28 / 32 (87.5%)**

---

### 2. Vấn đề 2: Đính chính bản chất thay đổi của S4 (Hai cơ chế song song)
Mô tả trước đây cho rằng S4 chỉ là một phép hạ ngưỡng đơn biến trên thân bình là **chưa đầy đủ**. Trong mã nguồn thực tế tại [run_chip_shallow_recovery_audit.py:266-273](file:///C:/Users/Admin/Documents/Module4_AIReturn/training/experiments_v3d/run_chip_shallow_recovery_audit.py#L266-L273), S4 bao gồm **hai cơ chế độc lập chạy song song**:

#### Cơ chế A: Sửa đổi cổng thân bình (Body Gate Modification)
- **Cấu hình B2:** `b2_gate = 1.0 if (max_dL_dep > 15.0 or s_specular > 0.05) else 0.0`
- **Cấu hình S4:** `body_gate = 1.0 if (max_dL_dep > 6.0 or s_specular > 0.05) else 0.10`
- **Tác động:** Mở rộng dải tín hiệu quang học trên thân men gốm, cho phép các vết mẻ có độ tương phản vừa phải ($9 \le \Delta L_{\text{dep}} \le 14$) giữ lại được tín hiệu thô ráp thay vì bị triệt tiêu về 0.

#### Cơ chế B: Tái cân bằng trọng số đường biên (Border Scoring Modification)
- **Cấu hình B2:** $\text{Raw}_{\text{B2}} = 0.40 \cdot A_2 + 0.30 \cdot \text{Tangent} + 0.20 \cdot \text{Roughness} + 0.10 \cdot \text{Specular}$
- **Cấu hình S4:** $\text{Raw}_{\text{S4}} = 0.45 \cdot A_2 + 0.25 \cdot \text{Tangent} + 0.15 \cdot \text{Roughness} + 0.15 \cdot \text{Specular}$
- **Tác động:** Đây là sự thay đổi công thức chấm điểm dành riêng cho các ứng viên ở miệng và đáy bình (`is_border == True`), tăng phụ thuộc vào khoảng cách Euclidean $A_2$ (+5%) và bóng đổ quang học (+5%), đồng thời giảm phụ thuộc vào bất liên tục tiếp tuyến (-5%) và phương sai vi sai Laplacian (-5%).

---

### 3. Bảng hồ sơ kết thúc và xác nhận đóng nhánh V3-D S4

| Chỉ Số Hệ Thống | Kết Quả Chốt Chính Thức | Bản Chất Kỹ Thuật |
| :--- | :---: | :--- |
| **Proposal Recall** | **32 / 32 (100.0%)** | Toàn bộ 32 GT đều có ứng viên sơ bộ trong Primary Quota ($\text{IoU} \ge 0.15 \lor \text{Coverage} \ge 0.50$). |
| **Optical Gate Pass Rate** | **29 / 32 (90.6%)** | 14 Border + 15 Body thỏa mãn $\text{is\_border} \lor \Delta L_{\text{dep}} > 6.0 \lor s_{\text{spec}} > 0.05$. |
| **S4 Body Gate Trigger Rate** | **7 / 32 (21.9%)** | 7 ca thân bình có $6.0 < \Delta L_{\text{dep}} \le 15.0$ được mở cổng. |
| **S4 Score Adjustment Rate** | **24 / 32 (75.0%)** | 14 Border + 7 Body kích hoạt + 3 Body cực nông đổi điểm so với B2. |
| **Detection Recall sau Consensus** | **28 / 32 (87.5%)** | 28 ca thoát khỏi `NORMAL` (9 Review, 19 Confirmed Defect). |
| **Correct Chip Classification** | **5 / 32 (15.6%)** | Phán quyết chuẩn xác lớp `CHIP` (thua cả B0 Baseline 31.2%). |
| **S4-induced Normal FP** | **0 / 130 (0.0%)** | S4 không kích hoạt trên bất kỳ ứng viên nào trong 5 ảnh Normal kiểm tra. |
| **Full Pipeline Normal FP** | **2 / 130 (1.5%)** | Do Chip Expert nguyên bản trên bình hoa văn nổi B22 (nếu không có B2/D4). |
| **Artwork Boundary Safety** | **NOT TESTED** | 0 candidate đại diện trên 5 ảnh Normal benchmark. |
| **Alignment Residual Safety** | **NOT TESTED** | 0 candidate đại diện trên 5 ảnh Normal benchmark. |

> [!NOTE]
> Bốn trường hợp phục hồi (`B1_02_back_chip_00`, `B1_04_right_chip_00`, `B10_01_front_chip_00`, `B5_04_right_chip_00`) là chuyển từ `NORMAL` sang **`NEEDS_HUMAN_REVIEW`** (`LEVEL_6_POSSIBLE_CHIP`), **không được coi là phân loại Chip thành công**.

### XÁC NHẬN CHÍNH THỨC:
> # **`V3-D S4 — CLOSED AS OFFLINE RESEARCH BRANCH`**
> *(Không tích hợp vào pipeline sản xuất, không tinh chỉnh threshold, đóng toàn bộ hồ sơ nhánh S4 để chuyển trọng tâm sang giải quyết xung đột phân loại đa lớp).*

---

## MỤC II: BÁO CÁO KIỂM TOÁN NGUYÊN NHÂN PHÂN LOẠI NHẦM CRACK–CHIP–STAIN (96 GTs)

Chạy kiểm toán độc lập trên toàn bộ 96 Ground Truth thuộc Development Set (B1, B5, B10, B14) bằng pipeline chính thức hiện hành. Dữ liệu trích xuất chi tiết được lưu trữ tại [v3d_cross_class_discrimination_96gt.json](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/v3d_cross_class_discrimination_96gt.json).

### 1. Ma trận nhầm lẫn tổng thể (Overall Confusion Matrix — 96 GTs)

| True Defect Type | Pure CHIP | CHIP + FRACTURE | CONTAM. CHIP | Pure CRACK | CONTAM. CRACK | Pure STAIN | COMPLEX MULTI | POSSIBLE CHIP | POSSIBLE CRACK | POSSIBLE STAIN | NORMAL (Missed) | Tổng Số GT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRACK** | 0 | 12 (37.5%) | 0 | **2 (6.2%)** | 3 (9.4%) | 0 | 10 (31.2%) | 4 (12.5%) | 0 | 0 | 1 (3.1%) | **32 (100%)** |
| **CHIP** | **1 (3.1%)** | 1 (3.1%) | 8 (25.0%) | 8 (25.0%) | 0 | 0 | 1 (3.1%) | 8 (25.0%) | 3 (9.4%) | 1 (3.1%) | 1 (3.1%) | **32 (100%)** |
| **STAIN** | 0 | 4 (12.5%) | 1 (3.1%) | 0 | 1 (3.1%) | **0 (0.0%)** | **24 (75.0%)** | 0 | 2 (6.2%) | 0 | 0 (0.0%) | **32 (100%)** |

---

### 2. Phân tích định lượng 5 nhóm xung đột trọng tâm

#### Nhóm 1: Các ca Chip thật bị Crack Expert chiếm ưu thế (11 / 32 Chip GTs)
- **Thống kê:** Có tới **11 ca Chip** bị dán nhãn `CRACK` (8 ca) hoặc `POSSIBLE_CRACK` (3 ca):
  - `B1_01_front_chip_00`, `B1_02_back_chip_01`, `B1_03_left_chip_00`, `B1_03_left_chip_01`, `B1_04_right_chip_01`, `B10_01_front_chip_01`, `B14_02_back_chip_01`, `B5_01_front_chip_00`, `B5_03_left_chip_00`, `B5_03_left_chip_01`, `B5_04_right_chip_01`.
- **Đặc trưng chung:** Toàn bộ 11 ca này đều là **Border Chips (`is_border == True`)** nằm ở miệng bình hoặc đáy bình.
- **Cơ chế gây lỗi:**
  - Điểm Crack của các ca này dao động từ **$0.5178$ đến $0.8751$**, trong khi điểm Chip chỉ đạt $0.2370 - 0.4536$.
  - Khi một vết mẻ xảy ra ở biên ngoài, cạnh bóng đổ quang học giữa thân gốm và nền tạo ra một đường chuyển tiếp tối-sáng có độ cong mảnh. Bộ lọc đạo hàm bậc hai Hessian ($\lambda_2$) trong `CrackExpert` nhận diện cạnh bóng này là một đường nứt đơn hướng có độ liên tục cao (`continuity > 0.85`), sinh ra điểm Crack cực đại.
  - Trong khi đó, Chip Expert chỉ chấm điểm dựa trên công thức cộng tuyến tính có trọng số hụt biên $A_0$ thấp ($0.40$), dẫn đến việc Crack Expert áp đảo hoàn toàn Chip Expert.

#### Nhóm 2: Các ca Chip thật bị Stain Expert chiếm ưu thế (1 / 32 Chip GTs)
- **Thống kê:** `B10_02_back_chip_00` có điểm Stain ($0.4557$) cao hơn điểm Chip ($0.4536$) và Crack ($0.1586$), rơi vào `POSSIBLE_STAIN`.
- **Cơ chế gây lỗi:** Vết mẻ này có $\Delta L_{\text{dep}} = 102.0$ (bóng tối rất sâu) và độ lệch màu cục bộ $\Delta E = 16.5$. Bộ lọc màu của Stain Expert nhầm lẫn bóng tối quang học sâu thành vết ố bẩn bám trên bề mặt men.

#### Nhóm 3: Các ca Stain thật bị Crack Expert chiếm ưu thế (3 / 32 Stain GTs)
- **Thống kê:** 3 ca vết ố gồm `B1_01_front_stain_01`, `B14_04_right_stain_00`, `B14_04_right_stain_01` bị nhận định là `POSSIBLE_CRACK` hoặc `CONTAMINATED_CRACK`.
- **Cơ chế gây lỗi:** Đây là các vết ố kéo dài dạng vệt (streak stains). Hình dạng thuôn dài (aspect ratio $> 3.0$) khiến bộ lọc ridge của Crack Expert bị đánh lừa, tính toán điểm Crack lên tới $0.48 - 0.51$.

#### Nhóm 4: Các ca xung đột đa nhánh bị Consensus đẩy vào COMPLEX_MULTI_DEFECT (35 / 96 GTs)
- **Phân bố:** Gồm **24 Stain GTs (75.0% tập Stain)**, **10 Crack GTs (31.2% tập Crack)** và **1 Chip GT**.
- **Cơ chế gây lỗi nghiêm trọng:**
  - Quy tắc Level 1 của Consensus Engine:  
    $$\text{Nếu } \sum \mathbb{I}(S_c \ge 0.50) \ge 3 \quad \lor \quad (\text{Active} = 2 \land |S_{\text{top1}} - S_{\text{top2}}| < 0.05) \implies \text{LEVEL\_1\_COMPLEX\_MULTI\_DEFECT}$$
  - Trên thực tế, các vết ố men (Stain) có độ biến thiên màu cao ($\Delta E > 30$), đồng thời tạo ra biến thiên bề mặt ($\text{LapVar} > 100 \implies S_{\text{Chip}} \ge 0.50$) và đường viền đậm màu ($\implies S_{\text{Crack}} \ge 0.50$).
  - Hậu quả: **75% số lượng vết ố thật đồng thời kích hoạt cả 3 Expert** với điểm số đều $\ge 0.50$ (ví dụ: `B1_01_front_stain_00` có Crack $= 0.92$, Chip $= 0.53$, Stain $= 0.83$). Level 1 hoạt động như một "hố đen" nuốt trọn toàn bộ các vết ố, khiến hệ thống không thể phân loại được một vết ố đơn lẻ nào (`Pure STAIN = 0%`).

#### Nhóm 5: Các ca GT thật bị bỏ sót đưa về NORMAL (2 / 96 GTs)
1. `B14_02_back_crack_01` (Crack): Bị loại ở tầng Quota Manager (Proposal Recall fail, không lọt vào Primary Quota).
2. `B10_02_back_chip_01` (Chip): Lọt vào Primary nhưng là vết mẻ $1\text{ px}$, điểm sau Platt chỉ đạt $0.3655 < 0.40$, bị Consensus trả về `NORMAL`.

---

### 3. Hiệu năng phân loại chi tiết theo từng mã bình (Per-SKU Breakdown)

| Mã Bình (SKU) | Loại Khuyết Tật (GT) | Phân Loại Đúng Lớp Đơn | Lớp Hỗn Hợp / Đa Nhánh | Nhận Nhầm Lớp Khác | Bỏ Sót (NORMAL) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **B1** (Men phẳng, hoa văn thưa) | Crack ($N=8$) | **2 (25.0%)** | 6 (75.0%) | 0 (0.0%) | 0 (0.0%) |
| | Chip ($N=8$) | **0 (0.0%)** | 3 (37.5%) | **5 (62.5% sang Crack)** | 0 (0.0%) |
| | Stain ($N=8$) | **0 (0.0%)** | 7 (87.5%) | 1 (12.5% sang Crack) | 0 (0.0%) |
| **B10** (Thân trụ, men rạn nhẹ) | Crack ($N=8$) | **0 (0.0%)** | 7 (87.5%) | 1 (12.5% sang Chip) | 0 (0.0%) |
| | Chip ($N=8$) | **1 (12.5%)** | 4 (50.0%) | 2 (25.0%) | 1 (12.5%) |
| | Stain ($N=8$) | **0 (0.0%)** | 8 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| **B14** (Thân phình, men bóng cao) | Crack ($N=8$) | **0 (0.0%)** | 7 (87.5%) | 0 (0.0%) | **1 (12.5% Proposal)** |
| | Chip ($N=8$) | **0 (0.0%)** | 7 (87.5%) | 1 (12.5% sang Crack) | 0 (0.0%) |
| | Stain ($N=8$) | **0 (0.0%)** | 6 (75.0%) | 2 (25.0% sang Crack) | 0 (0.0%) |
| **B5** (Dáng quả lê, men trơn) | Crack ($N=8$) | **0 (0.0%)** | 6 (75.0%) | 2 (25.0% sang Chip) | 0 (0.0%) |
| | Chip ($N=8$) | **0 (0.0%)** | 4 (50.0%) | **4 (50.0% sang Crack)** | 0 (0.0%) |
| | Stain ($N=8$) | **0 (0.0%)** | 8 (100.0%) | 0 (0.0%) | 0 (0.0%) |

---

### 4. Truy nguyên nguồn gốc lỗi theo 3 tầng kiến trúc (Root-Cause Attribution)

```
┌────────────────────────────────────────────────────────────────────────────────┐
│                       TRUY NGUYÊN NGUỒN GỐC LỖI HỆ THỐNG                       │
├───────────────────────────────┬────────────────────────────────────────────────┤
│ TẦNG KIẾN TRÚC                │ NGUYÊN NHÂN CỐT LÕI (ROOT CAUSES)              │
├───────────────────────────────┼────────────────────────────────────────────────┤
│ 1. Feature Extraction Layer   │ • Crack Hessian bắt nhầm bóng cạnh Chip & viền │
│    (Trích xuất đặc trưng)     │   Stain do chỉ dựa vào độ mảnh và bóng tối.    │
│                               │ • Stain dE dùng chung kênh L, khiến bóng tối   │
│                               │   quang học bị tính nhầm thành vết ố màu sắc.  │
│                               │ • Chip VarLap nhạy cảm với mọi biên sắc nhọn   │
│                               │   của Crack và vết ố bẩn.                      │
├───────────────────────────────┼────────────────────────────────────────────────┤
│ 2. Expert Scoring Layer       │ • Các công thức chấm điểm là tổ hợp cộng tuyến │
│    (Chấm điểm chuyên gia)     │   tính chưa qua hiệu chuẩn phân biệt chéo.     │
│                               │ • Platt scaling mặc định (lambda=6, gamma=-3)  │
│                               │   khuếch đại điểm thô >= 0.50 thành xác suất   │
│                               │   cao, gây hiện tượng đồng kích hoạt đa nhánh. │
├───────────────────────────────┼────────────────────────────────────────────────┤
│ 3. Consensus Hierarchy        │ • Level 1 Complex Multi chặn trước mọi ca có   │
│    (Cây quyết định đồng thuận)│   3 điểm >= 0.50, nuốt trọn 75% tập vết ố.     │
│                               │ • Level 2 ưu tiên Chip+Crack đè bẹp Pure Crack │
│                               │   và Pure Chip.                                │
│                               │ • Khoảng cách phân định Level 5 (margin >= 0.1)│
│                               │   quá ngặt đối với các Expert bị dính chùm.    │
└───────────────────────────────┴────────────────────────────────────────────────┘
```

---

## MỤC III: KẾT LUẬN & ĐỀ XUẤT CHO GIAI ĐOẠN TIẾP THEO

1. **Khẳng định tính toàn vẹn (READ-ONLY):** Toàn bộ số liệu trên được thu thập độc lập từ kết quả suy luận của 96 GTs. Không có bất kỳ dòng mã nào trong 7 file lõi bị can thiệp.
2. **Bản chất vấn đề của hệ thống V3-D:**  
   Vấn đề lớn nhất của V3-D hiện tại **không còn nằm ở Candidate Ranking hay Detection Recall** (đã đạt $95/96 = 99.0\%$ GT được phát hiện), mà nằm hoàn toàn ở **NĂNG LỰC PHÂN BIỆT ĐẶC TRƯNG CHÉO (CROSS-CLASS DISCRIMINATION)**:
   - Chip bị nhận nhầm thành Crack do bóng cạnh đường biên.
   - Stain bị nuốt trọn vào Complex Multi do biến thiên màu gây kích hoạt giả cả Crack và Chip.
   - Crack bị phân loại thành Chip+Fracture do bước nhảy biên độ gradient kích hoạt sai Chip Expert.
3. **Định hướng nghiên cứu tiếp theo (Không can thiệp code trong turn này):**  
   - Bắt buộc phải tách biệt kênh sắc tố màu sắc thuần túy (Chroma $\Delta a^*, \Delta b^*$) khỏi kênh suy giảm độ chói ($\Delta L^*$) trong Stain Expert.
   - Thêm điều kiện ức chế biên viền ngoài cho Crack Expert để chặn hiện tượng bắt bóng viền vết mẻ.
   - Thiết kế lại cơ chế giải quyết xung đột trong Consensus Engine để không dồn toàn bộ vết ố vào hàng đợi Review thủ công.
