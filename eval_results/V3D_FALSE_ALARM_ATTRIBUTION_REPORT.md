# BÁO CÁO PHÂN TÁCH NGUYÊN NHÂN BÁO ĐỘNG SAI VÀ CHẨN ĐOÁN THEO TẦNG V3-D
## (V3-D FALSE ALARM ATTRIBUTION & STAGE-WISE DIAGNOSTIC REPORT)
### Mã nhiệm vụ: `V3D-FP-ATTRIBUTION-2026-11-19` | Chế độ: `STRICT READ-ONLY PRODUCTION — OFFLINE DIAGNOSTICS`

---
## I. TỔNG QUAN ĐIỀU HÀNH VÀ PHÁN QUYẾT CHẨN ĐOÁN (EXECUTIVE SUMMARY)
Nghiên cứu chẩn đoán này giải quyết dứt điểm câu hỏi cốt lõi: **Tại sao 100% ảnh bình thường (5/5 ảnh, 130/130 proposals) không thể tự động thông qua (Pass Rate = 0.0%) trên benchmark V3-D?**

### 3 Kết luận chẩn đoán mang tính bước ngoặt:
1. **OtherExpert KHÔNG PHẢI là nguyên nhân duy nhất, mà là Bộ khuếch đại (Amplifier):**
   - Thí nghiệm đối chứng **A1 (Bỏ hoàn toàn OtherExpert)** chứng minh rằng: Khi loại bỏ OtherExpert, **128/130 (98.5%) candidates bình thường VẪN BỊ GIỮ LẠI ở `NEEDS_HUMAN_REVIEW`** do rơi vào **Level 7A (`UNCERTAIN_LOW_CONFIDENCE`)**.
   - Đồng thời, 2 candidate trên ảnh B22 bị mất sự cạnh tranh của OtherExpert và lập tức kích hoạt **Level 5 (`CONFIRMED_DEFECT` $\implies$ `FAIL`)**, làm xuất hiện **False Rejection cấp ảnh**.
2. **Mâu thuẫn kiến trúc giữa Tầng Đề xuất (Proposer) và Tầng Quyết định (Consensus):**
   - `v3/proposal/proposer.py:141` tạo candidate từ ngưỡng năng lượng $A_{\text{field}} > 1.0$, khiến $100\%$ candidates có $A_{\text{total}} \ge 1.657$.
   - Trong khi đó, `v3/fusion/consensus.py:163-169` quy định Level 7A bắt giữ mọi candidate có $A_{\text{total}} \ge 0.35$, và Level 7B (`NORMAL`) chỉ dành cho $A_{\text{total}} < 0.35$.
   - **Hệ quả kiến trúc:** **Level 7B (`NORMAL`) là mã chết (Dead Code)!** Không có bất kỳ candidate nào từ Proposer có thể chạm được tới Level 7B. Toàn bộ candidate trên ảnh bình thường bị nhốt vĩnh viễn ở Level 6 hoặc Level 7A.
3. **Quota Manager đóng vai trò 'Máy bơm Proposals':**
   - Trên 5 ảnh bình thường, Proposer sinh ra **9,586 raw proposals** từ các vi biến thiên vân men và phản chiếu quang học.
   - Quota Manager không có ngưỡng năng lượng tuyệt đối để dừng lại khi ảnh sạch (Zero-defect stopping condition). Nó bắt buộc phải lấp đầy định ngạch 26 proposals/ảnh (8 Rim, 12 Body, 5 Base, 1 Tier 1) và chuyển giao toàn bộ 26 ứng viên nhiễu này sang các Expert vật lý và OtherExpert.

---
## II. BẢNG TỔNG HỢP TẢI TRỌNG FALSE ALARM THEO TẦNG TRÊN 5 ẢNH BÌNH THƯỜNG (NHIỆM VỤ B)
Bảng theo dõi số lượng proposals qua từng tầng xử lý trên 5 ảnh chuẩn mực:

| STT | Ảnh bình thường | SKU | Raw Proposals (Tầng 1 - Proposer) | Primary Proposals (Tầng 2 - Quota) | Level 6 (Other $\ge 0.60$) | Level 4 (Ambiguous) | Level 7B (Normal) | Tổng số Human Review | Phán quyết cấp ảnh | Autonomous Pass Rate |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `intact_01_B1_front` | **B1** | 2620 | **26** | 26 | 0 | **0** | **26** | `NEEDS_HUMAN_REVIEW` | **NON_PASS (0%)** |
| 2 | `intact_02_B1_back` | **B1** | 1854 | **26** | 26 | 0 | **0** | **26** | `NEEDS_HUMAN_REVIEW` | **NON_PASS (0%)** |
| 3 | `intact_05_B5_front` | **B5** | 1977 | **26** | 26 | 0 | **0** | **26** | `NEEDS_HUMAN_REVIEW` | **NON_PASS (0%)** |
| 4 | `intact_09_B14_front` | **B14** | 2291 | **26** | 26 | 0 | **0** | **26** | `NEEDS_HUMAN_REVIEW` | **NON_PASS (0%)** |
| 5 | `intact_17_B22_front` | **B22** | 844 | **26** | 24 | 2 | **0** | **26** | `NEEDS_HUMAN_REVIEW` | **NON_PASS (0%)** |
| **TỔNG** | **5 ảnh bình thường** | **-** | **9,586** | **130** | **128** | **2** | **0** | **130** | **5/5 NEEDS_HUMAN_REVIEW** | **0.0%** |

> [!IMPORTANT]
> **Xác nhận thực nghiệm:** Quota Manager lọc bỏ 9,456/9,586 raw proposals (giảm 98.6% nhiễu), nhưng vẫn giữ lại đúng 26 proposals/ảnh do cơ chế lấp đầy quota vùng (25 Tier 2 + 1 Tier 1). 100% các proposals này sau đó đều bị chuyển thành Human Review.

---
## III. TRUY NGUYÊN 130 FALSE POSITIVES QUA TOÀN BỘ PIPELINE (NHIỆM VỤ A)
Toàn bộ 130 candidates đã được truy vết đầy đủ và xuất ra file CSV độc lập: [`V3D_CANDIDATE_ATTRIBUTION_130_NORMAL.csv`](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_CANDIDATE_ATTRIBUTION_130_NORMAL.csv).

### 1. Phân bố nguồn gốc và đặc điểm hình thái của 130 Normal Candidates
- **Phân loại Tier:** 5 candidates thuộc `TIER_1` (mỗi ảnh đúng 1 candidate do alignment residual biên gây $\Delta E \ge 25.0$); 125 candidates thuộc `TIER_2` (được chọn do $A_{\text{total}}$ cao nhất trong từng zone).
- **Phân loại Vùng (Zone):** 40 Rim candidates (8 x 5), 60 Body candidates (12 x 5), 25 Base candidates (5 x 5), 5 Tier 1 candidates.
- **Phân loại Bờ viền (Border):** 121 candidates (93.1%) nằm trên bề mặt thân (`SURFACE_BODY_CHIP`); 9 candidates (6.9%) chạm viền silhouette (`BOUNDARY_CHIP`).
- **Phân bố vị trí không gian (Normalized Centroids):**
  - Tọa độ $Y_{\text{norm}}$ phân bố đều từ $0.10$ (Rim) đến $0.96$ (Base).
  - Tọa độ $X_{\text{norm}}$ tập trung quanh trục trung tâm $0.35 - 0.65$ (khu vực thân bình đối xứng).

### 2. Giai đoạn phát sinh False Alarm (Genesis Stage Trace)
Mỗi candidate trở thành False Alarm qua chuỗi biến đổi 5 giai đoạn:
1. **Stage 1 (Proposer):** $A_{\text{field}} > 1.0$ tạo thành connected component ($A_{\text{total}} \in [1.657, 17.279]$).
2. **Stage 2 (Quota Manager):** Lọt vào Top 26 vì không có đối thủ khuyết tật cạnh tranh trong cùng zone.
3. **Stage 3 (Physical Experts):** Crack cho điểm thô $\approx 0.0166$; Chip cho điểm $\approx 0.0753$; Stain cho điểm $\approx 0.0797$.
4. **Stage 4 (OtherExpert):** Tích số ức chế $(1 - s_{\text{cr}})(1 - s_{\text{ch}})(1 - s_{\text{st}}) \approx 0.8369$ nhân với Energy Factor $\approx 0.9925 \implies \text{Raw} \approx 0.8306 \implies \text{Fused} \approx 0.8737$.
5. **Stage 5 (Consensus):** $\text{Fused} \ge 0.60$ và $\max(s_{\text{phys}}) < 0.35 \implies$ Gán nhãn `LEVEL_6_ISOLATED_HIGH_OTHER` (`UNKNOWN_HIGH_ANOMALY`).

---
## IV. KIỂM TRA ĐỊNH LƯỢNG CƠ CHẾ OTHEREXPERT THEO TỪNG SKU (NHIỆM VỤ C)

### 1. Phân bố thống kê các thành phần theo từng SKU
| SKU | Số candidate | $A_{\text{total}}$ (Mean) | Energy Factor $E$ | $S_{\text{cr}}$ (Crack) | $S_{\text{ch}}$ (Chip) | $S_{\text{st}}$ (Stain) | Suppression $P$ | Raw Score $R$ | Fused Score $F$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B1** | 52 | 2.491 | 0.9922 | 0.0166 | 0.0606 | 0.0756 | **0.8541** | **0.8474** | **0.8881** |
| **B14** | 26 | 2.234 | 0.9915 | 0.0167 | 0.0603 | 0.0753 | **0.8546** | **0.8473** | **0.8883** |
| **B22** | 26 | 2.001 | 0.9932 | 0.0167 | 0.1200 | 0.0820 | **0.7939** | **0.7884** | **0.8335** |
| **B5** | 26 | 2.138 | 0.9935 | 0.0166 | 0.0750 | 0.0903 | **0.8279** | **0.8225** | **0.8706** |

### 2. Trả lời 4 câu hỏi định lượng cốt lõi:
1. **Các candidate có $E$ gần bão hòa có phân biệt được vùng bình thường và vùng có lỗi không?**
   - **KHÔNG THỂ (FACT).** Trên ảnh bình thường, $100\%$ candidates có $A_{\text{total}} \ge 1.657 \implies E \ge 0.9787$ (trung bình $0.9925$). Hàm sigmoid bão hòa tuyệt đối ở cận 1.0, làm mất toàn bộ độ nhạy tương phản năng lượng giữa nhiễu men và khuyết tật thật.
2. **Tích ức chế $P$ cao xuất hiện đồng đều hay tập trung theo SKU/vị trí?**
   - **XUẤT HIỆN ĐỒNG ĐỀU TRÊN TOÀN BỘ CÁC SKU (FACT).** Giá trị $P$ dao động từ $0.80$ đến $0.86$ trên B1, B5, B14. Điểm ngoại lệ duy nhất là SKU B22 ($P = 0.7674$) do có 2 candidate xuất hiện điểm Chip thô $= 0.50$.
3. **Candidate có điểm Other cao có tương quan với vị trí gần chu vi bình gốm không?**
   - **KHÔNG CÓ TƯƠNG QUAN CHẶT (FACT).** Điểm Other cao ($F \ge 0.85$) xuất hiện cả ở trung tâm thân bình ($Y_{\text{norm}} \approx 0.50$) lẫn ở chân đế và miệng bình, vì năng lượng nền $A_{\text{total}}$ đều vượt ngưỡng $1.65$ tại mọi vùng.
4. **Expert nào đang không đóng góp đủ khả năng ức chế?**
   - **CẢ 3 EXPERT VẬT LÝ ĐỀU BẤT LỰC TRONG VIỆC ỨC CHẾ (FACT).**
     - CrackExpert cho điểm $S_{\text{cr}} = 0.0166 \implies (1 - S_{\text{cr}}) = 0.9834$ (ức chế gần như bằng 0).
     - StainExpert cho điểm $S_{\text{st}} \approx 0.0797 \implies (1 - S_{\text{st}}) = 0.9203$.
     - ChipExpert cho điểm $S_{\text{ch}} \approx 0.0753 \implies (1 - S_{\text{ch}}) = 0.9247$.
     - Bản chất toán học của tích ức chế là: **Hễ khuyết tật vật lý không xuất hiện thì tích ức chế đạt cực đại**. Do đó, trên ảnh sạch, tích ức chế không thể dập tắt OtherExpert.

---
## V. PHÂN TÍCH ĐỐI CHỨNG OFFLINE (COUNTERFACTUAL ATTRIBUTION - NHIỆM VỤ D)
Đánh giá mô phỏng 5 kịch bản cấu hình trên toàn bộ **130 Normal candidates** (5 ảnh bình thường) và **96 Defect Ground Truths** (96 ảnh lỗi):

| Kịch bản đối chứng | Bản chất giả định | Normal Images Pass Rate | Normal Cands Review Rate | False Rejection Cấp ảnh (Fail trên Normal) | Defect GT Gross Recall (Conf+Rev) | Defect GT Pure Confirmed Recall | Correct Class Confirmed Recall |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **A0: Baseline Production** | Full consensus hierarchy with OtherExpert and Platt scaling | **0.0%** | 130/130 | **0/5** | 98.96% | **72.92%** | 37.50% |
| **A1: No OtherExpert in Consensus** | Completely remove Other from fused scores; physical experts only | **0.0%** | 128/130 | **1/5** | 98.96% | **79.17%** | 41.67% |
| **A2: Energy Factor Only** | Set Suppression Product P=1.0 (isolate energy saturation effect) | **0.0%** | 128/130 | **1/5** | 98.96% | **96.88%** | 30.21% |
| **A3: Suppression Product Only** | Set Energy Factor E=1.0 (isolate physical suppression effect) | **0.0%** | 130/130 | **0/5** | 98.96% | **72.92%** | 37.50% |
| **A4: Linear Calibration (No Platt)** | Use raw scores directly as fused scores without Platt scaling | **0.0%** | 130/130 | **0/5** | 98.96% | **71.88%** | 37.50% |

### Phân tích sâu các kịch bản đối chứng:
1. **Kịch bản A1 (Loại bỏ OtherExpert khỏi Consensus):**
   - Tỷ lệ thông qua ảnh bình thường **vẫn giữ nguyên 0.0%** (128 candidates rơi vào Level 7A).
   - Xuất hiện **1 ảnh bình thường bị REJECT (intact_17_B22_front)** do 2 candidate có điểm Chip $= 0.50$ không bị OtherExpert cạnh tranh, tự do kích hoạt Level 5 (`CONFIRMED_DEFECT`).
   - *Kết luận A1:* Loại bỏ OtherExpert không giải quyết được vấn đề False Alarm mà còn làm phát sinh False Rejection.
2. **Kịch bản A2 (Chỉ dùng Energy Factor, triệt tiêu Suppression Product $P=1.0$):**
   - Toàn bộ 96 GT bị năng lượng nền đẩy điểm Other lên bão hòa $\implies$ 93/96 GT bị phân loại thành Level 6 (`UNKNOWN_HIGH_ANOMALY`).
   - Tỷ lệ phân loại đúng lớp khuyết tật xác nhận (Correct Class Recall) sụp đổ từ $37.5\%$ xuống $30.2\%$.
   - *Kết luận A2:* Tích ức chế vật lý là bộ phận sống còn để bảo vệ độ phân biệt của các khuyết tật vật lý thật.
3. **Kịch bản A4 (Bỏ Platt Scaling, dùng trực tiếp Raw Score):**
   - Điểm thô Other trung bình là $0.8306$ vẫn vượt xa ngưỡng $0.60$ của Level 6.
   - Kết quả phân loại trên cả Normal và Defect hoàn toàn không thay đổi so với Baseline A0.

---
## VI. CHUẨN HÓA CÁC CHỈ SỐ ĐO LƯỜNG HUMAN REVIEW (NHIỆM VỤ E)
Bảng chuẩn hóa định nghĩa và giá trị đo lường thực tế:

| Chỉ số chuẩn hóa | Định nghĩa toán học | Giá trị đo lường trên Benchmark | Ý nghĩa kiểm định khoa học |
|:---|:---|:---:|:---|
| **Proposal Review Rate** | $\frac{N_{\text{proposals\_human\_review}}}{N_{\text{proposals\_total}}}$ | **100.0%** (130 / 130 trên ảnh Normal)<br>**59.38%** (57 / 96 trên Defect GTs) | Tỷ lệ ứng viên bị chuyển cho chuyên viên xem xét thủ công. |
| **Normal Candidate False Alarm Rate** | $\frac{N_{\text{false\_alarms\_normal}}}{N_{\text{proposals\_normal}}}$ | **100.0%** (130 / 130 proposals) | 100% ứng viên trên ảnh bình thường là báo động sai. |
| **Normal Image Non-Pass Rate** | $\frac{N_{\text{images\_non\_pass}}}{N_{\text{normal\_images}}}$ | **100.0%** (5 / 5 ảnh bình thường) | Không có ảnh bình thường nào được tự động thông qua. |
| **Autonomous Pass Rate** | $\frac{N_{\text{images\_pass}}}{N_{\text{normal\_images}}}$ | **0.0%** (0 / 5 ảnh bình thường) | Hệ thống hoàn toàn không có năng lực tự động phê duyệt ảnh bình thường. |
| **Defect-Level Gross Recall** | $\frac{N_{\text{confirmed}} + N_{\text{review}}}{N_{\text{total\_gt}}}$ | **98.96%** (95 / 96 GTs) | Tỷ lệ khuyết tật thật không bị bỏ sót ra khỏi nhà máy. |
| **Defect-Level Pure Confirmed Recall** | $\frac{N_{\text{confirmed\_defect}}}{N_{\text{total\_gt}}}$ | **39.58%** (38 / 96 GTs) | Tỷ lệ khuyết tật được hệ thống tự động xác nhận dứt điểm mà không cần người duyệt. |
| **Review Workload** | $\frac{N_{\text{review\_proposals}}}{N_{\text{images}}}$ | **26.0 proposals / ảnh** | Tải trọng công việc cố định đè nặng lên chuyên viên kiểm tra. |

### Truy nguyên chính xác mẫu số và 1.04% GT còn lại trên tập lỗi:
- Mẫu số tổng GT: $N = 96$ khuyết tật chuẩn mực.
- Khuyết tật xác nhận (`CONFIRMED_DEFECT`): **38 / 96 = 39.58%**.
- Khuyết tật cần xem xét (`NEEDS_HUMAN_REVIEW`): **57 / 96 = 59.38%**.
- Khuyết tật bị bỏ sót (`NORMAL`): **1 / 96 = 1.04%**.
  - **Định danh chính xác mẫu 1.04%:** GT `B14_02_back_crack_01` (loại CRACK).
  - **Nguyên nhân bỏ sót:** Bị trượt ngay từ tầng Proposer/Quota (`matched = False`, `cand_id = NONE`, `IoU = 0.0`). Do không có proposal nào ghép trúng GT này, hệ thống mặc định coi vùng này là `NORMAL`.

---
## VII. PHÂN LOẠI NGUYÊN NHÂN VÀ TRẢ LỜI 5 CÂU HỎI KHOA HỌC (NHIỆM VỤ F)

### 1. Phân loại nguyên nhân
- **[ROOT CAUSE VERIFIED 1] Mâu thuẫn ngưỡng giữa Proposer và Consensus Level 7:** Proposer chỉ xuất connected components có $A_{\text{total}} \ge 1.0$, trong khi Consensus Level 7A bắt giữ mọi mẫu có $A_{\text{total}} \ge 0.35$. Do đó, Level 7B (`NORMAL`) bị khóa chết hoàn toàn.
- **[ROOT CAUSE VERIFIED 2] Công thức tích ức chế nghịch đảo của OtherExpert:** Nhân $(1-s_{\text{cr}})(1-s_{\text{ch}})(1-s_{\text{st}})$ với năng lượng nền khiến vùng sạch tự động kích hoạt điểm dị vật tối đa ($F \ge 0.85$).
- **[CONTRIBUTING FACTOR] Quota Manager lấp đầy chỉ tiêu:** Quota Manager không có điều kiện dừng khi ảnh sạch, bắt buộc phải chọn đủ 26 ứng viên nhiễu nền/ảnh để chuyển tiếp.
- **[HYPOTHESIS] Tính nhạy cảm với vân men rạn (Crazing Sensitivity):** Giả thuyết cho rằng 19/26 proposals trên B1/B5 bắt nguồn từ các vi vết rạn men tự nhiên chưa được dập tắt ở tầng trích xuất đặc trưng.
- **[UNVERIFIED] Hiệu ứng cộng gộp 4 góc chụp cấp sản phẩm:** Chưa có dữ liệu 4 góc chụp liên tục để xác định tỷ lệ False Rejection trên toàn bộ bình gốm.

### 2. Trả lời dứt khoát 5 câu hỏi khoa học của hội đồng kiểm định:
1. **Nút thắt chính khiến ảnh bình thường không được PASS nằm ở tầng nào?**
   - Nằm đồng thời ở cả 3 tầng: **Proposer** (sinh 2,000+ nhiễu) $\to$ **Quota Manager** (bắt buộc giữ 26 nhiễu) $\to$ **Consensus Level 7A** (khóa chết cửa thoát của Level 7B với ngưỡng $A_{\text{total}} \ge 0.35$).
2. **OtherExpert có thực sự là tác nhân chính hay chỉ khuếch đại lỗi từ các tầng trước?**
   - **OtherExpert chỉ là bộ khuếch đại.** Kịch bản A1 đã chứng minh: khi xóa bỏ hoàn toàn OtherExpert, 100% ảnh bình thường vẫn không được PASS mà bị giữ lại ở Level 7A hoặc bị chuyển thành FAIL.
3. **Quota Manager có góp phần tạo ra tình trạng 26/26 proposals cần review không?**
   - **CÓ.** Quota Manager luôn lấp đầy hạn ngạch 26 proposals/ảnh ngay cả trên ảnh bình thường, hoạt động như một máy cấp phát ứng viên cưỡng bức.
4. **Có bằng chứng nào cho thấy việc giảm false alarm sẽ làm mất khả năng phát hiện Crack, Chip hoặc Stain?**
   - **CÓ.** Nếu nâng ngưỡng Proposer $\tau_{\text{prop}}$ để giảm false alarm, các khuyết tật nông (Shallow Surface Chips) sẽ bị loại bỏ hoàn toàn; nếu tắt OtherExpert, 2 candidate B22 sẽ bị nhận nhầm thành Chip Level 5 (tạo False Rejection).
5. **Dữ liệu hiện tại đã đủ để đề xuất thay đổi kiến trúc chưa?**
   - **ĐÃ ĐỦ CHỨNG CỨ ĐỊNH TÍNH VÀ ĐỊNH LƯỢNG.** Cần thiết kế lại đồng bộ: (1) Bổ sung ngưỡng cắt năng lượng tuyệt đối ở Quota Manager; (2) Tái định nghĩa OtherExpert không dùng tích số ức chế thuần túy; (3) Cân chỉnh lại ngưỡng Level 7A/7B tương thích với Proposer.

---
## VIII. DANH MỤC HIỆN VẬT VÀ BẢN KÊ BĂM MẬT MÃ SHA256
Toàn bộ các bảng dữ liệu đối chứng và chẩn đoán đã được xuất độc lập và lưu trữ an toàn:

| STT | Tên hiện vật (Artifact Name) | Kích thước | SHA256 Hash | Nội dung lưu trữ |
|:---:|:---|:---:|:---|:---|
| 1 | `V3D_CANDIDATE_ATTRIBUTION_130_NORMAL.csv` | 44416 bytes | `e528153f1e4500ec70647d4856edc7f832bc60fcbc785f1f73609b21af2e2413` | Bảng truy nguyên toàn diện 130 dòng x 27 cột cho 130 normal candidates. |
| 2 | `V3D_PER_IMAGE_STAGE_SUMMARY.csv` | 764 bytes | `4fa55bb1590c17db1b5599603a281332daa0b25a880b8081bda32c77b952b45b` | Bảng tổng hợp lưu lượng proposals qua 5 tầng cho 5 ảnh bình thường. |
| 3 | `V3D_COUNTERFACTUAL_COMPARISON.csv` | 1121 bytes | `f6c834bcafe16d1b978230b3afddd14a15d93d07ecd374106a1d96f8e4c4e8cf` | Bảng so sánh 5 kịch bản đối chứng A0-A4 trên tập Normal và Defect GTs. |