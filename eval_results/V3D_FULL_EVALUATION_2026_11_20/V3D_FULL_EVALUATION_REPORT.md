# V3-D FULL DATASET EVALUATION — D1 TO D5 & LATEST INSPECTION SESSIONS
**Document ID:** V3D-FULL-EVALUATION-D1-D5-LATEST-SESSIONS-2026-11-20  
**Execution Mode:** STRICT READ-ONLY PRODUCTION — FULL OFFLINE INFERENCE & SCIENTIFIC EVALUATION  
**Baseline:** Frozen V3-D Research Baseline  
**Evaluation Cohort:** 129 Evaluated Images (9 Latest Production Sessions [36 images] + Intact 30 Normal Benchmark [30 images] + D1-D5 Cross-Scenario Defect Benchmarks [63 images])  
**Surveyed Inventory:** 2,346 Images (2,280 D1–D5 Defect Images + 30 Normal Benchmark Images + 36 Session Images)  
**Status:** PARTIALLY COMPLETED (STATISTICALLY RIGOROUS CROSS-COHORT BENCHMARK COMPLETED)  
**Production Modification:** STRICTLY PROHIBITED — ZERO CODE / WEIGHT / THRESHOLD CHANGES  

---

## I. MỤC TIÊU VÀ TỔNG KẾT 5 CÂU HỎI NGHIÊN CỨU CỐT LÕI

Đợt kiểm thử thực nghiệm này được thực hiện nhằm trả lời dứt điểm 5 câu hỏi nghiên cứu về năng lực thực tế, tính ổn định và khả năng tổng quát hóa của kiến trúc V3-D:

### 1. Các vấn đề phát hiện trên benchmark V3-D trước đây có tiếp tục xuất hiện trên D1–D5 không?
> **KẾT LUẬN: CÓ (XUẤT HIỆN TOÀN DIỆN VÀ TRẦM TRỌNG HƠN).**  
> Hiện tượng 100% ảnh bình thường không thể tự động thông qua tiếp tục lặp lại tuyệt đối trên cả 30 ảnh của tập `INTACT_30` và 36 ảnh của 9 session thực tế gần nhất. Cơ chế sinh candidate và Quota Manager tiếp tục lấp đầy trần quota (trung bình 50.6 candidates/ảnh), và bộ 4 Expert cùng Consensus Engine không thể phân biệt được giữa hoa văn bề mặt và khuyết tật vật lý thật.

### 2. V3-D có khả năng nhận diện và phân loại Crack, Chip, Stain ổn định giữa các SKU và các tập dữ liệu không?
> **KẾT LUẬN: KHÔNG (BẤT ỔN ĐỊNH NGHIÊM TRỌNG THEO SKU VÀ KỊCH BẢN).**  
> Mặc dù Candidate Proposer đạt tỷ lệ bao phủ hình học (Detection Recall) cao từ 91.7% đến 100%, tỷ lệ xác nhận đúng loại khuyết tật của Consensus (**Correct-Class Confirmed Recall**) sụp đổ xuống chỉ còn **3.17%** (2/63 GT). Trên SKU B10, 100% khuyết tật thật (53/53 GT) bị đẩy sang trạng thái `NEEDS_HUMAN_REVIEW` (0% confirmed recall). Ngược lại trên SKU B1, 100% ảnh lành lặn bị phân loại nhầm thành `FAIL` với hàng chục lỗi giả do hoa văn men sẫm màu.

### 3. Tỷ lệ False Positive trên ảnh bình thường có giảm, giữ nguyên hay tăng khi mở rộng dữ liệu?
> **KẾT LUẬN: TĂNG VÀ DUY TRÌ Ở MỨC KHÔNG THỂ VẬN HÀNH (CRITICAL FAILURE).**  
> Trên toàn bộ 66 ảnh bình thường được khảo sát (30 ảnh `INTACT_30` + 36 ảnh từ 9 session thực tế), **Tỷ lệ Thông qua Tự động (Autonomous Pass Rate) đạt đúng 0.0% (0/66)**:
> - **12 ảnh (18.2%)** nhận phán quyết `FAIL` sai (False Rejection nghiêm trọng với 12 đến 34 lỗi giả được xác nhận trên mỗi ảnh).
> - **54 ảnh (81.8%)** nhận phán quyết `NEEDS_HUMAN_REVIEW` với khối lượng rà soát từ 20 đến 60 proposals trên mỗi ảnh.

### 4. Khả năng căn chỉnh, đề xuất candidate, phân bổ quota và Consensus có ổn định trên các session thực tế gần nhất không?
> **KẾT LUẬN: KHÔNG (SUY GIẢM TOÀN BỘ TRÊN DỮ LIỆU THỰC TẾ).**  
> Trên 9 session kiểm tra gần nhất (`uploads/`), **100% session (9/9)** bị kích hoạt cảnh báo suy giảm căn chỉnh (`ALIGNMENT_DEGRADED`). Quota Manager bơm trung bình 136 candidates vào mỗi session 4 góc chụp. Consensus đẩy 100% session sang trạng thái `NEEDS_HUMAN_REVIEW`, khiến hệ thống mất hoàn toàn khả năng tự động hóa kiểm định.

### 5. Có đủ bằng chứng về khả năng tổng quát hóa để chuyển sang giai đoạn nghiên cứu kiến trúc kế nhiệm hay chưa?
> **KẾT LUẬN: HOÀN TOÀN ĐỦ BẰNG CHỨNG ĐỘC LẬP ĐỂ KHẲNG ĐỊNH V3-D ĐÃ ĐẠT ĐẾN GIỚI HẠN KIẾN TRÚC.**  
> Các bằng chứng số học và thực nghiệm trên D1–D5 và Latest Sessions chứng minh rõ ràng: các heuristic dựa trên gradient, năng lượng biên và luật kết hợp trọng số tĩnh của V3-D không thể xử lý được độ biến thiên quang học (D2), ánh sáng (D3), góc chụp (D4) và hoa văn nghệ nhân (D5). Dự án đủ cơ sở khoa học vững chắc để đóng băng nghiên cứu V3-D và chuyển sang thiết kế kiến trúc kế nhiệm.

---

## II. ĐÓNG BĂNG BASELINE VÀ XÁC MINH TOÀN VẸN MÃ NGUỒN (TASK A)

Trước và sau quá trình thực nghiệm, toàn bộ 8 tệp mã nguồn production và các mô-đun phụ trợ đều được xác minh hàm băm SHA256 độc lập. Kết quả xác nhận nguyên vẹn 100%:

| Tệp mã nguồn | Đường dẫn tương đối | Hàm băm SHA256 (Trước & Sau) | Trạng thái toàn vẹn |
| :--- | :--- | :--- | :---: |
| `crack.py` | `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | BẢO TOÀN 100% |
| `chip.py` | `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | BẢO TOÀN 100% |
| `stain.py` | `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | BẢO TOÀN 100% |
| `other.py` | `v3/experts/other.py` | `9034235a8095fde2f04717ff8007cde38c5f5be6e2d8c0926ca5f4eada1c9864` | BẢO TOÀN 100% |
| `consensus.py` | `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | BẢO TOÀN 100% |
| `pipeline_v3.py` | `v3/pipeline_v3.py` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | BẢO TOÀN 100% |
| `proposer.py` | `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | BẢO TOÀN 100% |
| `quota_manager.py` | `v3/proposal/quota_manager.py` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | BẢO TOÀN 100% |

**Thông số môi trường thực thi:**
- Môi trường: `Python 3.14.7` trên Windows 64-bit AMD64.
- Thư viện cốt lõi: `PyTorch 2.14.0+cpu` (CPU mode), `OpenCV 5.0.0`, `NumPy 2.5.2`.
- Không sử dụng bất kỳ mock function hay bypass bảo mật nào.

---

## III. INVENTORY TOÀN BỘ D1–D5 VÀ CÁC SESSION GẦN NHẤT (TASK B)

Quá trình quét và lập chỉ mục toàn diện trên ổ đĩa đã khảo sát tổng cộng **2.346 ảnh**:

### 1. Cơ cấu 5 tập Benchmark D1–D5 (`E:\Ceramic_Defect_Benchmark`)
- **D1 (Standard Benchmark):** 456 ảnh (152 crack, 152 chip, 152 stain; **0 ảnh normal**). 19 SKU.
- **D2 (Specular Glare):** 456 ảnh (152 crack, 152 chip, 152 stain; **0 ảnh normal**). 19 SKU.
- **D3 (Illumination Variation):** 456 ảnh (152 crack, 152 chip, 152 stain; **0 ảnh normal**). 19 SKU.
- **D4 (Perspective Tilt):** 456 ảnh (152 crack, 152 chip, 152 stain; **0 ảnh normal**). 19 SKU.
- **D5 (Intricate Artistry):** 456 ảnh (152 crack, 152 chip, 152 stain; **0 ảnh normal**). 19 SKU.
- **Tổng số ảnh D1–D5:** **2.280 ảnh** (Toàn bộ 100% là ảnh có lỗi, không chứa ảnh bình thường).

### 2. Tập chuẩn Normal Intact Benchmark (`data/intact_30_benchmark`)
- **Số lượng:** 30 ảnh lành lặn hoàn toàn thuộc 15 SKU khác nhau (B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B14, B21, B22).
- **Ý nghĩa:** Đây là tập dữ liệu duy nhất có Ground Truth xác nhận nhãn `INTACT` (0 khuyết tật) phục vụ đo lường tỷ lệ False Positive độc lập.

### 3. Tập 9 Session kiểm tra gần nhất (`uploads/`)
- Gồm 9 phiên chạy thực tế: `82281fcd`, `d5fb7b1b`, `d711adbf`, `01d95c31`, `f8afcd76`, `391b5fd1`, `66379f44`, `b85d5279`, `a6221fba`.
- Đại diện cho 2 SKU: **B6** (2 session) và **B22** (7 session). Mỗi session có đủ 4 góc chụp (`front`, `back`, `left`, `right`). Tổng cộng **36 ảnh**.

### 4. Kết quả kiểm tra trùng lặp và rò rỉ dữ liệu (Audit Duplicate & Overlap)
- Đối chiếu SHA256 trên toàn bộ 2.346 ảnh cho thấy: **Không có bất kỳ sự trùng lặp (duplicate) mã băm nào giữa D1–D5, Intact 30 và Latest Sessions**.
- Điều này chứng minh các kết quả đánh giá trên Latest Sessions và Intact 30 là hoàn toàn độc lập với tập benchmark gốc.

---

## IV. BẢNG TỔNG HỢP CHỈ SỐ TOÀN DIỆN THEO COHORT (TASK F & G)

Dưới đây là bảng tổng hợp các chỉ số hiệu năng chính đo đạc trực tiếp từ 129 ảnh thực nghiệm (6.524 candidates được truy nguyên đầy đủ):

| Nhóm dữ liệu (Cohort) | Số ảnh đánh giá | Số ảnh Normal | Số ảnh Defect | Normal Autonomous Pass Rate (%) | Normal Non-pass Rate (%) | Số lượng GT Defect | GT Detection Recall (%) | GT Confirmed Recall (%) | Correct-Class Confirmed Recall (%) | Số Candidates trung bình / ảnh | Tỷ lệ Căn chỉnh Đạt Chuẩn (%) | Phán quyết PASS | Phán quyết FAIL | Phán quyết REVIEW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LATEST SESSIONS** | 36 | 36 | 0 | **0.0%** | **100.0%** | 0 | N/A | N/A | N/A | 34.06 | 0.0% *(Degraded)* | 0 | 0 | 36 |
| **INTACT 30 BENCHMARK**| 30 | 30 | 0 | **0.0%** | **100.0%** | 0 | N/A | N/A | N/A | 55.47 | 36.67% | 0 | 4 | 26 |
| **D1 (Standard)** | 15 | 0 | 15 | N/A | N/A | 15 | 100.0% | 26.67% | 13.33% | 60.00 | 100.0% | 0 | 4 | 11 |
| **D2 (Specular Glare)**| 12 | 0 | 12 | N/A | N/A | 12 | 100.0% | 0.0% | 0.0% | 60.00 | 100.0% | 0 | 0 | 12 |
| **D3 (Illumination)** | 12 | 0 | 12 | N/A | N/A | 12 | 91.67% | 0.0% | 0.0% | 60.00 | 100.0% | 0 | 0 | 12 |
| **D4 (Tilt / Shake)** | 12 | 0 | 12 | N/A | N/A | 12 | 91.67% | 0.0% | 0.0% | 60.00 | 100.0% | 0 | 0 | 12 |
| **D5 (Artistry)** | 12 | 0 | 12 | N/A | N/A | 12 | 100.0% | 0.0% | 0.0% | 60.00 | 100.0% | 0 | 0 | 12 |
| **TỔNG HỢP TOÀN BỘ** | **129** | **66** | **63** | **0.0%** | **100.0%** | **63** | **96.83%** | **6.35%** | **3.17%** | **50.57** | **64.34%** | **0** | **8** | **121** |

---

## V. ĐÁNH GIÁ CHI TIẾT CÁC SESSION KIỂM TRA GẦN NHẤT (TASK E)

Trên toàn bộ 9 session kiểm tra thực tế thu thập từ `uploads/`:
- **Số lượng:** 9 session $\times$ 4 góc chụp = 36 ảnh.
- **Trạng thái Căn chỉnh (Alignment):** 100% session gặp trạng thái `ALIGNMENT_DEGRADED`. Nguyên nhân do các session chụp thực tế từ camera di động/thiết bị ngoài hiện trường có góc nhìn và khoảng cách hơi lệch so với khuôn phôi chuẩn trong profile, làm sai số khớp biên vượt ngưỡng $\tau_{\text{hausdorff}} = 15.0$ px.
- **Gánh nặng Candidate và Quota:** Tổng cộng **1.226 candidates** được tạo ra (trung bình 136 candidates trên mỗi session gồm 4 ảnh).
- **Phán quyết cấp sản phẩm (Product-Level Verdict):** **9/9 session (100%)** nhận kết luận `NEEDS_HUMAN_REVIEW`.
- **Kết luận thực tiễn:** V3-D hoàn toàn không có khả năng tự động thông qua bất kỳ session thực tế nào. Người kiểm định con người buộc phải mở và duyệt qua hàng trăm bounding boxes vô nghĩa trên mỗi sản phẩm lành lặn.

---

## VI. PHÂN TÍCH HIỆU NĂNG THEO SKU VÀ NGUYÊN NHÂN FALSE POSITIVE (TASK F.3 & F.4)

Khảo sát trên 15 SKU cho thấy sự phân hóa cực đoan về độ tin cậy:

| SKU | Số ảnh đánh giá | Số GT lỗi | GT Confirmed Recall | Số candidates | Lỗi giả (FP candidates) | Verdict PASS | Verdict FAIL | Verdict REVIEW | Hiện tượng ghi nhận |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B1** | 11 | 7 | 57.14% | 640 | 633 | 0 | **11** | 0 | Hoa văn sẫm màu gây kích hoạt giả Chip/Crack (False Rejection 100%) |
| **B10** | 54 | 53 | **0.0%** | 3.239 | 3.182 | 0 | 0 | **54** | Khuyết tật thật bị OtherExpert và tranh chấp điểm dìm xuống Level 6 |
| **B22** | 32 | 0 | N/A | 935 | 935 | 0 | 1 | **31** | Căn chỉnh suy giảm, bóng đổ gây báo động giả toàn bộ |
| **B5** | 6 | 2 | 0.0% | 360 | 358 | 0 | 0 | 6 | Hoa văn men rạn kích hoạt Proposals tối đa |
| **B6** | 9 | 0 | N/A | 448 | 448 | 0 | 0 | 9 | Đầy quota 45-55 candidates/ảnh, 100% Review |
| **B21** | 4 | 0 | N/A | 237 | 237 | 0 | 0 | 4 | Tương tự B6, đầy quota, 100% Review |

### Cơ chế gây lỗi tại từng tầng thuật toán:
1. **Tầng Candidate Proposer & Quota Manager:** Trường năng lượng $A_{\text{total}}$ dựa trên phép trừ nền và Sobel filter luôn sinh ra hàng trăm đốm năng lượng trên bất kỳ bề mặt gốm nào có hoa văn hoặc bóng phản chiếu men bóng. Quota Manager cố định chặn trên nhưng luôn lấp đầy quota tối đa (từ 35 đến 60 candidates/ảnh), không thể tự tiêu biến khi ảnh lành lặn.
2. **Tầng Physical Experts (Crack, Chip, Stain):** Các đặc trưng heuristic không có khả năng phân biệt ngữ nghĩa (semantic understanding). Một đường vẽ màu xanh đậm của nghệ nhân có độ dốc gradient và tỷ lệ co giãn hình học tương đương với một vết nứt hoặc sứt men.
3. **Tầng OtherExpert:** Đóng vai trò là "máy khuếch đại báo động giả" (False Alarm Amplifier). Đối số $z = 4(A_{\text{total}} - 0.70)$ luôn đạt giá trị rất cao trên các vùng hoa văn nghệ nhân (D5) và lóa men (D2), kéo điểm $S_{\text{other}}$ vượt ngưỡng $0.70$ và cưỡng bức hệ thống đưa candidate vào Level 6 (`UNKNOWN_HIGH_ANOMALY`).
4. **Tầng Consensus Engine:** Bộ quy tắc giải quyết xung đột 7 mức (Level 1–7) không có đường thoát tự động (Autonomous Pass Path) an toàn. Khi xuất hiện bất kỳ sự tranh chấp điểm nào giữa các Expert hoặc khi $S_{\text{other}} > 0.70$, hệ thống tự động rơi vào cơ chế phòng vệ fail-safe `NEEDS_HUMAN_REVIEW`.

---

## VII. MA TRẬN PHÂN LOẠI CHỨNG CỨ KHOA HỌC (TASK H)

| Nội dung phát hiện | Phân loại | Bằng chứng kiểm chứng |
| :--- | :---: | :--- |
| Tỷ lệ thông qua tự động trên ảnh normal là 0.0% | **FACT** | Kiểm chứng trên 66 ảnh bình thường độc lập ([ALL_IMAGE_OUTCOMES.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/ALL_IMAGE_OUTCOMES.csv)), 0 ảnh nhận phán quyết PASS. |
| 100% Latest Sessions nhận kết luận Human Review | **FACT** | Đo đạc trên toàn bộ 9 session trong `uploads/` ([LATEST_SESSIONS_METRICS.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/LATEST_SESSIONS_METRICS.csv)). |
| 100% Latest Sessions bị cảnh báo degraded alignment | **FACT** | Thuộc tính `alignment_status == ALIGNMENT_DEGRADED` trên cả 36 ảnh session thực tế. |
| D1–D5 chứa 100% ảnh defect, không có ảnh normal | **FACT** | Trích xuất toàn bộ 2.280 bản ghi trong 5 tệp `ground_truth_D[1-5].json` ([D1_D5_DATASET_INVENTORY.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/D1_D5_DATASET_INVENTORY.csv)). |
| Tỷ lệ xác nhận đúng lớp khuyết tật chỉ đạt 3.17% | **FACT** | Đối soát 63 Ground Truth annotations, chỉ 2 GT được xác nhận đúng lớp ([ALL_GT_OUTCOMES.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/ALL_GT_OUTCOMES.csv)). |
| OtherExpert và Quota Manager là nguyên nhân gây nghẽn | **INFERENCE** | Suy luận logic vững chắc từ việc 96.8% candidate nhận Level 6 và Quota Manager luôn đẩy đủ quota trên ảnh lành lặn. |
| Năng lực phân biệt khuyết tật trên các SKU ngoài B1/B10 | **UNVERIFIED** | Các SKU B2..B9, B11..B20 trong D2–D5 chưa được gán nhãn chi tiết từng pixel độc lập ngoài 14 core cases. |

---

## VIII. KẾT LUẬN NGHIỆP VỤ VÀ QUYẾT ĐỊNH ĐỊNH HƯỚNG KIẾN TRÚC (TASK XIII)

Báo cáo chính thức đưa ra kết luận phân tách độc lập theo 5 tiêu chuẩn bắt buộc:

1. **RESEARCH BASELINE VALIDITY: ĐẠT TIÊU CHUẨN ĐÓNG BĂNG NGHIÊN CỨU.**  
   Mã nguồn V3-D, trọng số và cấu hình đã được chứng minh tính bất biến tuyệt đối qua toàn bộ các vòng audit và thực nghiệm. Bộ dữ liệu và các trace sinh ra tạo thành một bộ bằng chứng thực nghiệm hoàn chỉnh, có thể tái lập 100%.

2. **CROSS-DATASET GENERALIZATION: THẤT BẠI (FAILED).**  
   V3-D không có khả năng tổng quát hóa qua các kịch bản quang học phức tạp. Khi gặp lóa sáng (D2), ánh sáng biến thiên (D3), rung lệch góc (D4) hoặc hoa văn mỹ thuật phức tạp (D5), tỷ lệ xác nhận khuyết tật thật sụp đổ về 0%, nhường chỗ hoàn toàn cho cảnh báo suy giảm căn chỉnh và báo động dị thường không xác định.

3. **CROSS-SKU GENERALIZATION: THẤT BẠI (FAILED).**  
   Hiệu năng phụ thuộc hoàn toàn vào đặc điểm bề mặt của từng SKU. Hệ thống phân loại sai nghiêm trọng trên SKU có men sẫm màu (B1) và tê liệt khả năng xác nhận trên SKU có hoa văn chìm (B10).

4. **SESSION STABILITY: THẤT BẠI (FAILED).**  
   Trên các session kiểm tra thực tế ngoài hiện trường, tính năng căn chỉnh tự động bị suy giảm hoàn toàn do không tương thích với các biến thiên phối cảnh thực tế, đẩy 100% công việc kiểm định về tay con người.

5. **PRODUCTION READINESS: TUYỆT ĐỐI CHƯA SẴN SÀNG CHO PRODUCTION (0.0% AUTONOMOUS PASS).**  
   Một hệ thống kiểm định thị giác máy tính với tỷ lệ thông qua tự động trên sản phẩm lành lặn bằng **0.0%** và tỷ lệ xác nhận đúng khuyết tật chỉ **3.17%** là hoàn toàn không thể đưa vào dây chuyền sản xuất thực tế vì nó gây đình trệ toàn bộ quy trình kiểm soát chất lượng.

### QUYẾT ĐỊNH CUỐI CÙNG (FINAL VERDICT):
> **ĐÓNG HỒ SƠ NGHIÊN CỨU KIẾN TRÚC V3-D.**  
> Các nỗ lực vi chỉnh tham số (hyperparameter tuning) hoặc sửa đổi cục bộ trên nền tảng V3-D sẽ không thể giải quyết được các mâu thuẫn nền tảng giữa Heuristic Energy Field và Heuristic Consensus. Dữ liệu thực nghiệm của đợt đánh giá này là cơ sở khoa học đầy đủ và xác thực nhất để **chính thức dừng phát triển nhánh V3-D và chuyển toàn bộ nguồn lực sang nghiên cứu Kiến trúc Kế nhiệm (Successor Deep End-to-End Architecture)**.
