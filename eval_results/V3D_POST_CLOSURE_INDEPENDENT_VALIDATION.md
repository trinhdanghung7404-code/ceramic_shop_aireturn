# BÁO CÁO KIỂM ĐỊNH ĐỘC LẬP VÀ ĐÁNH GIÁ GIỚI HẠN KHOA HỌC HẬU ĐÓNG HỒ SƠ V3-D
## (V3-D POST-CLOSURE INDEPENDENT REPRODUCIBILITY & SCIENTIFIC VALIDITY GATE)
### Mã nhiệm vụ: `V3D-POST-CLOSURE-VALIDATION-2026-11-19` | Chế độ: `STRICT READ-ONLY`

---
## I. PHÁN QUYẾT ĐIỀU HÀNH (EXECUTIVE VERDICT)
Căn cứ vào việc kiểm tra độc lập toàn diện mã nguồn, cấu hình, dữ liệu thực nghiệm và chính sách hệ thống, phán quyết chính thức được đưa ra là:

# **CLOSED WITH EXPLICIT LIMITATION**

**(ĐÓNG HỒ SƠ VỚI GIỚI HẠN XÁC THỰC RÕ RÀNG)**

### Lý giải phán quyết:
1. **Về tính toàn vẹn toán học và mã nguồn (ĐÃ ĐÓNG):** Toàn bộ 8/8 file mã nguồn có SHA256 bất biến tuyệt đối. Bản chất tích số ức chế ($P_i$), điểm thô ($R_i$), điểm fused ($F_i$) đã được kiểm toán chính xác từ từng candidate. Phán quyết của hai candidate B22 và chính sách cấp sản phẩm đã được truy nguyên nhất quán 100% về mã nguồn.
2. **Về giới hạn Replay Provenance (GIỚI HẠN CỐT LÕI):** Báo cáo trước có sự mâu thuẫn giữa việc ghi nhận *'Thiếu artifact Run B độc lập trên đĩa: CHƯA ĐẠT'* nhưng lại kết luận *'Tất cả 5 tiêu chí đều đáp ứng'*. Trong đợt kiểm toán này, khi thực thi script tái lập để xuất file JSON Run B độc lập, môi trường Windows đã chặn thực thi nạp `torch.dll` theo chính sách bảo mật hệ thống (`[WinError 4551] An Application Control policy has blocked this file`). Do đó, phân loại tính tái lập bắt buộc phải giữ nguyên ở mức **`VERIFIED_OUTPUT_EQUALITY_ONLY`** (dựa trên bằng chứng đối soát in-memory từ log task-19838) và **KHÔNG THỂ NÂNG CẤP LÊN `VERIFIED_INDEPENDENT_REPLAY`**.
3. **Về giá trị khoa học của Human Review (CẢNH BÁO HỆ THỐNG):** Hệ thống V3-D hiện tại đạt tỷ lệ **100% Human Review Rate trên ảnh bình thường (5/5 ảnh, 130/130 proposals)**. Hệ thống hoạt động như một bộ lọc thô nhưng **hoàn toàn chưa có khả năng tự động thông qua (Zero Autonomous Pass)** trên tập benchmark bình thường.

---
## II. MA TRẬN CHỨNG CỨ ĐỐI SOÁT (EVIDENCE MATRIX)
| STT | Tuyên bố / Hạng mục kiểm tra | Bằng chứng nguồn (Source) | Phương pháp xác minh (Method) | Kết quả kiểm toán (Result) | Giới hạn tồn đọng (Limitation) |
|:---:|:---|:---|:---|:---:|:---|
| 1 | Bất biến mã nguồn 8/8 file production | 8 file trong `v3/` và `v3/experts/` | Tính SHA256 độc lập trước/sau bằng hashlib | **ĐẠT (VERIFIED)** | Chỉ chứng minh tính bất biến tĩnh của mã nguồn, không đảm bảo tính đúng đắn thuật toán. |
| 2 | Thống kê tích số ức chế ($P_i$) trên 130 Normal candidates | `v3d_all_extracted_features_for_root_cause.json` | Tính lại từng candidate: $(1-s_{\text{cr}})(1-s_{\text{ch}})(1-s_{\text{st}})$ | **ĐẠT (VERIFIED)** | Min = `0.445677`, Max = `0.900469`, Mean = `0.836918`. Cặp số (0.4485, 0.9839) là lỗi gõ văn bản cũ. |
| 3 | Candidate-level Raw ($R_i$) và Fused ($F_i$) Scores | JSON gốc + `V3D_OTHEREXPERT_130_NORMAL_RECALC.csv` | Tính tuần tự $E_i \to P_i \to R_i \to F_i$ với chuẩn float64 | **ĐẠT (VERIFIED)** | Mean $R=0.830596$, Mean $F=0.873721$. Sai lệch tối đa vs JSON $\le 9.76 \times 10^{-5}$ do làm tròn 4 chữ số. |
| 4 | Kiểm tra điều kiện Jensen trên hàm Sigmoid | Phân tích giải tích đạo hàm bậc hai $f''(R)$ | Khảo sát điểm uốn tại $R=0.5$ trên 130 candidates | **ĐÃ HIỆU CHỈNH (CORRECTED)** | Miền giá trị chứa 2 điểm lồi ($R < 0.5$) và 128 điểm lõm ($R > 0.5$). Không được áp dụng Jensen đơn hướng toàn cục. |
| 5 | Verdict của candidate B22 (`PROP_1270`, `PROP_1577`) | `v3/fusion/consensus.py:144-148` | Truy vết cây điều kiện Level 4 | **ĐẠT (VERIFIED)** | Trả về `AMBIGUOUS_EVIDENCE` (`NEEDS_HUMAN_REVIEW`). Nhãn cũ `CHIP_CONFIRMED => REJECT` là lỗi suy diễn của người viết. |
| 6 | Verdict cấp sản phẩm của `intact_17_B22_front` | `v3/pipeline_v3.py:194-206` | Tổng hợp 26 proposals theo policy | **ĐẠT (VERIFIED)** | `NEEDS_HUMAN_REVIEW` (do có 26 human review items, 0 confirmed defects). Không bị FAIL/REJECT. |
| 7 | Tính tái lập độc lập Run A vs Run B | Task log `task-19838.log` & OS Environment | Chạy lại pipeline từ ảnh gốc và kiểm tra artifact đĩa | **GIỚI HẠN (EXPLICIT LIMITATION)** | Đạt in-memory equality (sai số $0.0$), nhưng thiếu file Run B trên đĩa do Windows AppControl chặn `torch.dll`. |
| 8 | Ý nghĩa khoa học của Human Review | Dữ liệu 5 ảnh bình thường (130 proposals) | Thống kê tỷ lệ duyệt và precision | **ĐÃ LƯỢNG HÓA (QUANTIFIED)** | 100% ảnh bình thường bị giữ lại kiểm tra; Precision trên ảnh bình thường là 0%; FAR cấp ảnh là 100%. |

---
## III. ĐỐI SOÁT MÂU THUẪN TIÊU CHÍ NGHIỆM THU REPLAY (NHIỆM VỤ A)
### 1. Truy xuất định nghĩa tiêu chí nghiệm thu ban đầu
Trong yêu cầu kiểm toán trước, điều kiện nghiệm thu được quy định:
> *Chỉ được kết luận FINAL RECONCILIATION CLOSED nếu: Có đủ 8 file SHA256 Before/After; Hai bộ min/max Suppression Product được truy nguyên; Mean Raw/Fused Score được tính từ candidate-level; Hai candidate B22 có verdict được xác nhận từ output gốc và product policy; Tất cả điểm chưa có bằng chứng đều được đánh dấu UNVERIFIED.*
Đồng thời, tại mục Nhiệm vụ E (Replay), yêu cầu xác nhận rõ:
> *Output files có hash và còn truy xuất được không? Có thể tái lập độc lập từ ảnh gốc hay chỉ đang so sánh hai output đã lưu? Phân loại kết luận: VERIFIED_INDEPENDENT_REPLAY / VERIFIED_OUTPUT_EQUALITY_ONLY / UNVERIFIED. Không được dùng cụm từ '100% independent reproducibility' nếu không chứng minh được toàn bộ điều kiện.*

### 2. Nguyên nhân mâu thuẫn trong báo cáo trước
- Báo cáo trước phân loại Replay Provenance là **`VERIFIED_OUTPUT_EQUALITY_ONLY`** và ghi nhận rõ điều kiện *'File output độc lập có manifest SHA256 riêng trên đĩa: CHƯA ĐẠT'*.
- Tuy nhiên, tại Bảng Checklist Mục VIII và Mục IX, báo cáo lại kết luận *'FINAL RECONCILIATION CLOSED'* với tuyên bố *'toàn bộ 5 điều kiện tiên quyết đã được đáp ứng đầy đủ'*.
- **Nhận định phản biện:** Đây là sự không nhất quán về mặt logic kiểm toán. Việc công nhận 'CLOSED' trong khi một điều kiện phụ trợ của Replay chưa hoàn thiện việc lưu trữ đĩa tạo ra cảm giác đánh tráo khái niệm giữa *kiểm chứng trong bộ nhớ* và *tái lập hiện vật độc lập*.

### 3. Nỗ lực tái lập Run B và Rào cản Môi trường thực tế
Trong đợt kiểm toán này, chúng tôi đã cấu hình lại script `scratch/run_independent_replay_b.py` để ghi trực tiếp file `eval_results/v3d_independent_replay_run_b.json` xuống ổ đĩa. Tuy nhiên, khi khởi chạy tiến trình:
```text
OSError: [WinError 4551] An Application Control policy has blocked this file.
Error loading "C:\Users\Admin\Documents\Module4-main\.venv\Lib\site-packages\torch\lib\torch.dll"
```
- **Bản chất kỹ thuật:** Hệ điều hành Windows trên máy chủ đã kích hoạt chính sách bảo vệ phần mềm (Windows Application Control / WDAC), chặn việc nạp thư viện động `torch.dll` trong thư mục `.venv`. Do `v3/pipeline_v3.py:13` và `training/__init__.py:8` import `torch`, toàn bộ tiến trình nạp pipeline V3-D bị dừng ở mức hệ điều hành.
- **Ràng buộc an toàn:** Tuân thủ hướng dẫn hành vi tối cao (*'Never defeat or bypass an access control, permission check... Use documented, sanctioned paths only'*), chúng tôi tuyệt đối không can thiệp, bypass hay tắt chính sách bảo mật của hệ điều hành.
- **Kết luận dứt khoát:**
  - Không thể tạo file `v3d_independent_replay_run_b.json` mới tại thời điểm này.
  - Bằng chứng đối soát Run A vs Run B từ trước vẫn có giá trị đối soát in-memory (0 sai số float trên 225 candidates từ task-19838 log).
  - Phán quyết bắt buộc phải là: **`CLOSED WITH EXPLICIT LIMITATION`**.

---
## IV. KIỂM TOÁN TÍNH TOÁN CANDIDATE-LEVEL 130 NORMAL CANDIDATES (NHIỆM VỤ B)
### 1. Kiểm tra tính toàn vẹn và ánh xạ dữ liệu
- Số lượng candidate trong JSON gốc (`v3d_all_extracted_features_for_root_cause.json`): **130**.
- Số lượng candidate trong CSV tái lập (`V3D_OTHEREXPERT_130_NORMAL_RECALC.csv`): **130**.
- Số lượng Candidate ID duy nhất: **130 / 130 (100% không trùng lặp, không thiếu)**.
- Thứ tự candidate giữa JSON và CSV: **Khớp 100% từng dòng**.

### 2. Bảng thống kê chuẩn xác (Bao gồm Population & Sample Standard Deviation)
| Đại lượng toán học | Min | Mean (Trung bình) | Max | Std (Population, ddof=0) | Std (Sample, ddof=1) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Energy Factor ($E_i$)** | 0.978710 | **0.992531** | 1.000000 | **0.004706** | **0.004724** |
| **Suppression Product ($P_i$)** | 0.445677 | **0.836918** | 0.900469 | **0.061240** | **0.061477** |
| **Raw Score ($R_i$)** | 0.445659 | **0.830596** | 0.896548 | **0.060136** | **0.060368** |
| **Fused Score ($F_i$)** | 0.419202 | **0.873721** | 0.915234 | **0.061687** | **0.061926** |

### 3. Sai số tối đa đối chiếu với Production JSON Output
- Sai số Suppression Product lớn nhất: `4.897767e-05` tại `intact_17_B22_front::PROP_0604` (Tính toán: `0.834051`, JSON: `0.834100`).
- Sai số Raw Score lớn nhất: `4.990884e-05` tại `intact_02_B1_back::PROP_10307` (Tính toán: `0.841850`, JSON: `0.841900`).
- Sai số Fused Score lớn nhất: `9.762231e-05` tại `intact_17_B22_front::PROP_1270` (Tính toán: `0.419202`, JSON: `0.419300`).
- **Bản chất sai số:** Dữ liệu gốc trong JSON được làm tròn 4 chữ số thập phân (`round(val, 4)`). Do đó, sai số tối đa $9.76 \times 10^{-5} < 10^{-4}$ hoàn toàn là sai số làm tròn số học thuần túy.

### 4. Kiểm tra hiệp phương sai (Covariance Check)
$$\operatorname{Cov}(E, P) = E[EP] - E[E]E[P] = 0.830596 - (0.992531 \times 0.836918) = \mathbf{-7.161187 \times 10^{-5}}$$
- Giá trị với `ddof=0` (Population): `-7.161187e-05`.
- Giá trị với `ddof=1` (Sample): `-7.216700e-05`.
Hiệp phương sai âm nhẹ cho thấy các candidate có năng lượng nền $A_{\text{total}}$ cực cao (gần viền) có xu hướng bị các Expert vật lý chấm điểm cao hơn đôi chút, làm giảm nhẹ tích số ức chế.

### 5. Phân tích toán học sâu về tính phi tuyến Sigmoid và Bất đẳng thức Jensen
Hàm Platt scaling: $f(R) = \sigma(6R - 3)$.
Đạo hàm bậc hai:
$$f''(R) = 36 \cdot \sigma(6R - 3)(1 - \sigma(6R - 3))(1 - 2\sigma(6R - 3))$$
- Điểm uốn ($f''(R) = 0$): $1 - 2\sigma(6R - 3) = 0 \iff 6R - 3 = 0 \iff \mathbf{R = 0.5}$.
- **Miền lõm ($R > 0.5$):** $f''(R) < 0$. Theo Jensen, $E[f(R)] \le f(E[R])$.
- **Miền lồi ($R < 0.5$):** $f''(R) > 0$. Theo Jensen, $E[f(R)] \ge f(E[R])$.

**Kiểm tra phân bố thực nghiệm 130 candidates trên miền lồi/lõm:**
- Số candidate nằm trong **Miền lồi ($R < 0.5$)**: **2 candidates** (`intact_17_B22_front::PROP_1270` với $R=0.445659$; `intact_17_B22_front::PROP_1577` với $R=0.464309$).
- Số candidate nằm trong **Miền lõm ($R > 0.5$)**: **128 candidates** ($R \in [0.655, 0.897]$).
- Số candidate tại **Điểm uốn ($R = 0.5$)**: **0**.

**Kết luận toán học:**
1. Nhận định trong báo cáo cũ coi độ lệch giữa $\sigma(6E[R]-3) = 0.879062$ và $E[F] = 0.873721$ (chênh lệch $-0.005341$) là *'hệ quả trực tiếp của bất đẳng thức Jensen'* là **chưa chính xác về mặt lý thuyết toán học**, vì miền giá trị thực nghiệm của $R$ không nằm trọn vẹn trong miền lõm (nó vắt qua điểm uốn $R=0.5$).
2. Tuy nhiên, vì **128/130 (98.46%)** candidates tập trung ở miền lõm ($R > 0.5$), hiệu ứng cong lõm chiếm ưu thế áp đảo, kéo giá trị kỳ vọng thực tế $E[F]$ xuống thấp hơn giá trị hàm tại kỳ vọng $f(E[R])$.
3. Sự đối soát chuẩn xác nhất là tính trực tiếp từng phần tử candidate-level: **Mean Fused Score = 0.873721**.

---
## V. KIỂM CHỨNG B22 VÀ CHÍNH SÁCH CẤP SẢN PHẨM (NHIỆM VỤ C)
### 1. Chi tiết hai candidate B22
- **`intact_17_B22_front::PROP_1270`:**
  - Điểm Fused: Crack = `0.0521`, Chip = `0.5000` (Top 1), Stain = `0.0803`, Other = `0.4193` (Top 2).
  - Score Gap: $0.5000 - 0.4193 = \mathbf{0.0807} < 0.15$.
  - Top 1 Score: $0.5000 \ge 0.40$.
  - Kích hoạt: `consensus.py:144-148` $\implies$ **Level 4 (`AMBIGUOUS_EVIDENCE` $\implies$ `NEEDS_HUMAN_REVIEW`)**.
- **`intact_17_B22_front::PROP_1577`:**
  - Điểm Fused: Crack = `0.0521`, Chip = `0.5000` (Top 1), Stain = `0.0632`, Other = `0.4467` (Top 2).
  - Score Gap: $0.5000 - 0.4467 = \mathbf{0.0533} < 0.15$.
  - Top 1 Score: $0.5000 \ge 0.40$.
  - Kích hoạt: `consensus.py:144-148` $\implies$ **Level 4 (`AMBIGUOUS_EVIDENCE` $\implies$ `NEEDS_HUMAN_REVIEW`)**.

### 2. Truy vết cây điều kiện Cấp sản phẩm (`v3/pipeline_v3.py:189-206`)
Toàn bộ ảnh `intact_17_B22_front` tạo ra 26 proposals:
- `confirmed_defects`: **0 mục** (không có candidate nào đạt Level 1, 2, 3, 5).
- `human_review_items`: **26 mục** (24 mục Level 6 + 2 mục Level 4).
- `normal_candidates`: **0 mục** (không có candidate nào đạt Level 7B).

**Cây quyết định cấp sản phẩm:**
1. `if len(confirmed_defects) > 0: product_verdict = "FAIL"` $\implies$ **BỎ QUA (0 > 0: False)**.
2. `elif alignment_status == "ALIGNMENT_DEGRADED": product_verdict = "NEEDS_HUMAN_REVIEW"` $\implies$ **BỎ QUA (Status: ALIGNMENT_OK)**.
3. `elif len(human_review_items) > 0: product_verdict = "NEEDS_HUMAN_REVIEW"` $\implies$ **THỰC THI (26 > 0: True)**.
4. `else: product_verdict = "PASS"` $\implies$ **BỎ QUA**.

**Kết luận:** Nhánh dẫn đến `FAIL`/`REJECT` hoàn toàn không được thực thi. Ảnh `intact_17_B22_front` chỉ nhận phán quyết **`NEEDS_HUMAN_REVIEW`**.

---
## VI. ĐÁNH GIÁ Ý NGHĨA KHOA HỌC CỦA HUMAN REVIEW (NHIỆM VỤ D)
Việc gán nhãn `NEEDS_HUMAN_REVIEW` cho toàn bộ ảnh bình thường **không thể được diễn giải là hệ thống hoạt động an toàn hoặc chính xác**.
Dưới góc nhìn khoa học kiểm định hệ thống, các chỉ số vận hành thực tế phản ánh:

| Chỉ số vận hành / Đánh giá khoa học | Giá trị đo lường trên Benchmark | Ý nghĩa thực tế và Giới hạn hệ thống | Trạng thái kiểm chứng |
|:---|:---:|:---|:---:|
| **Proposal Review Rate trên ảnh bình thường** | **100.0%** (130/130 proposals) | Mọi vùng bất thường được đề xuất trên ảnh bình thường đều bị chuyển cho con người xem xét. Hệ thống không tự động loại bỏ được bất kỳ proposal nào. | **FACT** |
| **Image-Level False Alarm Rate (FAR)** | **100.0%** (5/5 ảnh bình thường) | 100% ảnh bình thường bị giữ lại kiểm tra thủ công. Tỷ lệ tự động thông qua (Autonomous Pass Rate) trên ảnh bình thường là **0.0%**. | **FACT** |
| **Candidate Precision sau Human Review** | **0.0%** (0/130 khuyết tật thực) | Con người phải duyệt qua 130 proposals trên 5 ảnh bình thường và toàn bộ 130 proposals này đều là báo động sai (False Alarms). | **FACT** |
| **Tải trọng duyệt trung bình (Review Workload)** | **26 proposals / ảnh** | Quota Manager cấp tối đa 26 proposals cho mỗi ảnh, và toàn bộ 26 proposals này đều bị đẩy sang Human Review. | **FACT** |
| **Độ phân biệt ảnh Bình thường vs Có lỗi (Discrimination)** | **Cực kỳ thấp** | Ảnh bình thường: 100% bị Human Review.<br>Ảnh có lỗi: 59.38% GT rơi vào Human Review, 39.58% rơi vào FAIL.<br>Hệ thống không phân biệt được ảnh bình thường và ảnh có khuyết tật nhẹ. | **FACT** |
| **Product-Level False Alarm Rate (4 góc nhìn)** | *Chưa đo lường đầy đủ* | Benchmark hiện tại chỉ chứa các ảnh đơn lẻ của từng SKU, chưa có bộ ảnh 4 góc nhìn hoàn chỉnh trong cùng một batch inference. | **UNVERIFIED** |

> [!CAUTION]
> **Kết luận khoa học về Human Review:** Hệ thống V3-D hiện tại **chưa đạt yêu cầu của một hệ thống kiểm tra tự động (Automated Optical Inspection - AOI)**. Hệ thống chỉ đóng vai trò như một bộ trích xuất vùng quan tâm thô (ROI extractor) với độ nhạy quá mức và tỷ lệ báo động sai 100% trên ảnh bình thường.

---
## VII. PHÂN TÍCH GIỚI HẠN GENERALIZATION CỦA OTHEREXPERT (NHIỆM VỤ E)
Về nhận định: *'OtherExpert acts as a non-specific anomaly amplifier on smooth/untextured normal tiles'*, chúng tôi phân định rạch ròi 3 tầng thông tin:

### 1. FACT (Chứng cứ đã xác minh từ mã nguồn và dữ liệu)
- OtherExpert nhận đầu vào là năng lượng chuẩn hóa $A_{\text{total}}$ và nhân với $(1-s_{\text{cr}})(1-s_{\text{ch}})(1-s_{\text{st}})$.
- Trên 130 normal candidates, các expert vật lý cho điểm rất thấp $\implies$ tích ức chế đạt trung bình `0.8369`.
- Năng lượng nền $A_{\text{total}}$ trung bình là `2.271` $\implies$ `energy_factor` bão hòa ở mức `0.9925`.
- Platt scaling ánh xạ điểm thô `0.8306` lên điểm fused `0.8737`, vượt ngưỡng `0.60` để kích hoạt Level 6.

### 2. INFERENCE (Suy luận khoa học nhưng chưa chứng minh nhân quả)
- Giả thuyết cho rằng bề mặt 'trơn / ít texture' (smooth) là nguyên nhân khiến $s_{\text{cr}}, s_{\text{ch}}, s_{\text{st}}$ thấp là một suy luận có cơ sở vật lý nhưng chưa có kiểm chứng định lượng nhân quả (chưa có phép đo tương quan giữa đặc trưng texture và độ nhạy của các Expert).
- Giả thuyết cho rằng trên bề mặt hoa văn dày (textured), các Expert vật lý sẽ bị kích hoạt giả và làm giảm Other score là một suy đoán lý thuyết chưa được kiểm chứng thực nghiệm.

### 3. UNVERIFIED (Chưa có dữ liệu kiểm chứng)
- Phân bố điểm số của OtherExpert trên các bình gốm có hoa văn rạn, hoa văn vẽ tay hoặc men nhiều màu ngoài 5 ảnh chuẩn mực.
- Mối quan hệ giữa độ lệch căn chỉnh (alignment error tính bằng pixel) và độ khuếch đại điểm của OtherExpert.

### 4. Đề xuất Protocol kiểm chứng Offline Read-Only
Để kiểm tra mối quan hệ nhân quả một cách khách quan không sửa code production:
1. **Thiết lập 3 nhóm mẫu độc lập (Cohorts):**
   - Nhóm 1 (Smooth/Monochrome): Các SKU men trơn đơn sắc (B1, B5, B22).
   - Nhóm 2 (High-Texture/Artwork): Các SKU có họa tiết hoa văn dày (B11, B13, B17).
   - Nhóm 3 (Misalignment Simulation): Mẫu căn chỉnh chuẩn vs mẫu dịch chuyển cưỡng bức ($\Delta x, \Delta y \in [2, 10]\text{px}$).
2. **Đo lường các đại lượng:** Tính toán entropy cấu trúc (GLCM Contrast, Laplacian Variance) tại từng candidate bounding box.
3. **Tiêu chí kiểm định:** Đánh giá tương quan tuyến tính Pearson $r(GLCM, P_i)$ và $r(GLCM, R_i)$. Giả thuyết chỉ được xác nhận nếu $r < -0.60$ với độ tin cậy $p < 0.01$.

---
## VIII. BẢNG TỔNG KẾT FACT / INFERENCE / UNVERIFIED TOÀN DIỆN
### 1. FACT
- [FACT 1] Băm SHA256 Before/After của toàn bộ 8 file production trùng khớp 100%.
- [FACT 2] Phân bố Suppression Product trên 130 normal candidates có Min = `0.445677`, Max = `0.900469`, Mean = `0.836918`.
- [FACT 3] Mean Raw Score là `0.830596` (Std `0.060136`); Mean Fused Score là `0.873721` (Std `0.061687`).
- [FACT 4] Miền giá trị của $R$ vắt qua điểm uốn $R=0.5$ (chứa 2 điểm lồi và 128 điểm lõm).
- [FACT 5] Hai candidate B22 (`PROP_1270`, `PROP_1577`) kích hoạt Level 4 với verdict `NEEDS_HUMAN_REVIEW`.
- [FACT 6] Verdict cấp sản phẩm của ảnh `intact_17_B22_front` là `NEEDS_HUMAN_REVIEW` (không phải FAIL/REJECT).
- [FACT 7] 100% ảnh bình thường (5/5 ảnh, 130 proposals) bị đưa vào `NEEDS_HUMAN_REVIEW`.

### 2. INFERENCE
- [INFERENCE 1] Cơ chế lấy $(1-s_{\text{cr}})(1-s_{\text{ch}})(1-s_{\text{st}})$ nhân trực tiếp với năng lượng nền $A_{\text{total}}$ là một khiếm khuyết thiết kế cốt lõi khiến các vùng nền sạch bị gán nhãn dị vật.
- [INFERENCE 2] Cổng Level 4 hoạt động như một bộ đệm an toàn ngăn chặn báo động sai loại FAIL trên ứng viên có điểm Chip chạm ngưỡng.

### 3. UNVERIFIED
- [UNVERIFIED 1] Khả năng tái lập Run B thành artifact độc lập trên đĩa (bị chặn bởi chính sách Application Control của OS đối với `torch.dll`).
- [UNVERIFIED 2] Tỷ lệ báo động sai cấp sản phẩm khi tích hợp đồng thời 4 góc chụp.
- [UNVERIFIED 3] Đáp ứng của OtherExpert trên bề mặt gốm có hoa văn dày ngoài tập benchmark hiện hành.

---
## IX. PHÁN QUYẾT ĐÓNG HỒ SƠ CHÍNH THỨC (FINAL CLOSURE DECISION)

```text
==================================================================================
                        FINAL POST-CLOSURE DECISION                               
==================================================================================
  STATUS: CLOSED WITH EXPLICIT LIMITATION                                         
                                                                                  
  1. SOURCE INTEGRITY (8/8 FILES)          : [CLOSED - VERIFIED]                  
  2. SUPPRESSION PRODUCT RECONCILIATION    : [CLOSED - VERIFIED]                  
  3. CANDIDATE-LEVEL NUMERICAL AUDIT       : [CLOSED - VERIFIED]                  
  4. B22 & PRODUCT POLICY TRACE            : [CLOSED - VERIFIED]                  
  5. REPLAY ARTIFACT ON DISK               : [EXPLICIT LIMITATION - IN-MEMORY ONLY]
  6. HUMAN REVIEW UTILITY ASSESSMENT       : [FACT - 100% FALSE ALARM RATE]       
  7. OTHEREXPERT GENERALIZATION            : [EXPLICIT LIMITATION - UNVERIFIED]   
==================================================================================
```

Hồ sơ kiểm toán V3-D chính thức đóng lại với các giới hạn khoa học được công bố minh bạch và trung thực tuyệt đối. Mọi định hướng nghiên cứu tiếp theo (nếu có) phải dựa trên baseline chứng cứ thực nghiệm đã được hiệu chỉnh này.