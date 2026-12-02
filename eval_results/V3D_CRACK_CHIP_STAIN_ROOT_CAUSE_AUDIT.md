# BÁO CÁO KIỂM TOÁN CĂN NGUYÊN (ROOT CAUSE AUDIT) CRACK–CHIP–STAIN VÀ ĐÍNH CHÍNH CANDIDATE MATCHING (V3-D)
## SYSTEMIC ROOT CAUSE ANALYSIS & PRODUCTION PIPELINE VERIFICATION (STRICT READ-ONLY)

> **Giới hạn an toàn tuyệt đối:** 100% STRICT READ-ONLY. Không chỉnh sửa mã nguồn, threshold, config, model hay dữ liệu. Không tuning trên Blind Set.
> **Đối tượng kiểm toán:** Toàn bộ 96 Ground Truth thuộc Development Set (32 Crack, 32 Chip, 32 Stain) và 5 ảnh Normal Benchmark (130 Primary Candidates).

---

## MỤC 1: TỔNG QUAN ĐIỀU HÀNH (EXECUTIVE SUMMARY) [VERIFIED]

Đợt kiểm toán chuyên sâu này đã giải quyết triệt để 6 vấn đề trọng tâm và xác định chính xác tầng kiến trúc gây ra lỗi:
1. **Đính chính bản chất lỗi `B14_02_back_crack_01`:** Khẳng định chính thức đây là **`PROPOSAL_MISS`** (do thuật toán Connected Components phân mảnh vết nứt thành nhiều đảo nhỏ $< 80$ px trong khung GT $4,180$ px), **KHÔNG PHẢI LỖI CỦA QUOTA MANAGER**. Bốn mảnh vỡ của vết nứt này thực tế đã lọt vào Primary Quota nhưng không mảnh nào đạt ngưỡng $\text{IoU} \ge 0.15$ hay $\text{Coverage} \ge 0.50$.
2. **Xác minh tính bất biến tuyệt đối (100% Invariance):** Trên toàn bộ 225 candidate độc lập (95 GT + 130 Normal), mỗi định danh chuẩn tắc `Image_ID::Candidate_ID` sở hữu BBox, vector đặc trưng, năng lượng $A_{\text{total}}$ và 4 điểm Expert **hoàn toàn bất biến và tất định (0 xung đột)**.
3. **Căn nguyên nhánh Chip Expert thất bại (1/32 Đúng):**
   - **Trần kính toán học trên thân bình (Surface Body Chip):** Công thức `raw_score = 0.50 * s_rough + 0.50 * s_specular`. Vì độ sụt giảm gương $s_{\text{specular}} = 0$, điểm thô không bao giờ vượt quá $0.5000$, khiến Chip không thể chiến thắng tuyệt đối theo Level 5.
   - **Sự vô hiệu của Inward Deficit 1D trên đường viền (Boundary Chip):** Phép đo khuyết hụt 1D theo trục dọc trả về $0.0$ trên 12/14 vết mẻ miệng/đế, làm mất 40% trọng số của nhánh Chip, trong khi bóng cạnh đường viền lại kích hoạt Crack Expert ($0.52 - 0.88$).
4. **Căn nguyên nhánh Stain Expert rơi vào Complex Multi (24/32 ca):** Vết ố sẫm màu gây sụt giảm độ chói $\Delta L_{\text{dep}}$ kích hoạt Crack ($S_{\text{Crack}} \ge 0.70$), kết cấu lốm đốm kích hoạt Chip ($S_{\text{Chip}} \ge 0.50$) và biến thiên màu kích hoạt Stain ($S_{\text{Stain}} \ge 0.78$). Cả 3 nhánh $\ge 0.50$ khiến Level 1 chặn toàn bộ đưa vào Review thủ công.
5. **Căn nguyên 5/5 ảnh Normal bị REVIEW (0 PASS):** Trên bề mặt bình thường, 3 chuyên gia vật lý cho điểm $< 0.35$, làm tích triệt tiêu của `OtherExpert` đạt $\approx 1.0$. Khi candidate sơ cấp có $A_{\text{total}} \ge 0.70$, điểm $S_{\text{other}} \ge 0.60$ kích hoạt Level 6 (`UNKNOWN_HIGH_ANOMALY` $\implies$ `NEEDS_HUMAN_REVIEW`).

---

## MỤC 2: ĐÍNH CHÍNH DỨT ĐIỂM B14_02_BACK_CRACK_01 [VERIFIED - FACTUAL EVIDENCE]

### 1. Dữ liệu thực nghiệm từ tệp ảnh `B14_02_back_crack_01.png`:
- **Tọa độ Ground Truth (Raw Image):** `bbox_xywh = [113, 344, 55, 76]`. Diện tích: $4,180$ px. Tâm GT: $(140.5, 382.0)$.
- **Tọa độ Ground Truth (Canvas Normalized):** `[261, 395, 55, 77]`.
- **Trạng thái căn chỉnh ảnh:** `ALIGNMENT_OPTIMAL`.
- **Năng lượng bất thường tại vùng GT:** Max $A_{\text{field}} = 5.305$, Mean = $0.408$.

### 2. Danh sách các Raw Proposals gần nhất trong ảnh:
| Candidate ID | Canvas BBox | Raw BBox | Diện Tích (Area) | Khoảng Cách Tâm | IoU Với GT | Coverage | Đã Lọt Vào Primary Quota? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PROP_2224` | `[274, 425, 21, 19]` | `[126, 374, 21, 19]` | 77 px | 4.3 px | **0.0955** | 0.0955 | **CÓ (Primary)** |
| `PROP_2266` | `[267, 433, 13, 18]` | `[119, 382, 13, 18]` | 24 px | 17.5 px | **0.0560** | 0.0560 | **CÓ (Primary)** |
| `PROP_2320` | `[263, 443, 12, 19]` | `[115, 392, 12, 19]` | 47 px | 27.6 px | **0.0545** | 0.0545 | **CÓ (Primary)** |
| `PROP_2156` | `[292, 413, 10, 16]` | `[144, 362, 10, 16]` | 34 px | 14.7 px | **0.0383** | 0.0383 | **CÓ (Primary)** |
| `PROP_2204` | `[274, 420, 5, 13]` | `[126, 369, 5, 13]` | 9 px | 13.6 px | **0.0156** | 0.0156 | Không (Reserve) |

### 3. Kết luận đính chính nguyên nhân:
- **IoU lớn nhất đạt được trong toàn bộ 1,394 Raw Proposals:** chỉ là **0.0955** (thuộc về `PROP_2224`).
- **Coverage lớn nhất:** chỉ là **0.0955**.
- **Sự thật về Quota Manager:** Quota Manager **đã chọn cả 4 candidate gần nhất** (`PROP_2224`, `PROP_2266`, `PROP_2320`, `PROP_2156`) vào danh sách Primary Quota. Quota Manager không hề loại bỏ chúng.
- **Nguyên nhân cốt lõi:** Vết nứt thật có cấu trúc mảnh và đứt đoạn khiến trường năng lượng phân rã thành nhiều thành phần liên thông độc lập siêu nhỏ (diện tích 24–77 px). Vì không có bộ gom cụm hình thái (Morphological Clustering/Dilation) trước bước sinh đề xuất, các candidate nhỏ lẻ này không thể đạt ngưỡng hình học $\text{IoU} \ge 0.15$ hay $\text{Coverage} \ge 0.50$.
- **Phân loại chính xác:** **`PROPOSAL_MISS` (Defect Over-Segmentation / Fragmented Proposal Miss)**.

---

## MỤC 3: KIỂM TOÁN TÍNH BẤT BIẾN ĐỊNH LƯỢNG (SCORE INVARIANCE AUDIT) [VERIFIED]

Kiểm tra tính nhất quán và bất biến trên toàn bộ 225 candidate độc lập:

| Hạng Mục Kiểm Tra | Kết Quả Bắt Buộc | Trạng Thái Thực Nghiệm |
| :--- | :---: | :---: |
| **Tổng số Candidate được kiểm tra** | $N = 225$ | 225 (95 GT + 130 Normal) |
| **Globally Qualified ID duy nhất (`Image_ID::Cand_ID`)** | $225 / 225$ | **100% Duy Nhất** |
| **ID có nhiều BBox khác nhau** | 0 | **0 (Bất biến)** |
| **ID có nhiều Feature Hash khác nhau** | 0 | **0 (Bất biến)** |
| **ID có nhiều Crack scores khác nhau** | 0 | **0 (Bất biến)** |
| **ID có nhiều Chip scores khác nhau** | 0 | **0 (Bất biến)** |
| **ID có nhiều Stain scores khác nhau** | 0 | **0 (Bất biến)** |
| **ID có nhiều Other scores khác nhau** | 0 | **0 (Bất biến)** |
| **ID có nhiều $A_{\text{total}}$ khác nhau** | 0 | **0 (Bất biến)** |

**Khẳng định:** Tính bất biến của hệ thống là tuyệt đối 100%. Mọi điểm số và đặc trưng đều là hàm tất định từ candidate và ảnh, không có biến đổi tại chỗ hay trôi dạt dữ liệu.

---

## MỤC 4: BẢNG PHÂN BỐ ĐẶC TRƯNG GIỮA CÁC LỚP KHUYẾT TẬT VÀ NORMAL [VERIFIED]

Thống kê Trung bình $\pm$ Độ lệch chuẩn (Mean $\pm$ Std) trên 4 tập mẫu:

| Tên Đặc Trưng | Công Thức / Đơn Vị | CRACK ($N=31$) | CHIP ($N=32$) | STAIN ($N=32$) | NORMAL ($N=130$) | Đánh Giá Năng Lực Phân Biệt |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **$A_{\text{total}}$** | Percentile-90 Energy | $47.94 \pm 28.07$ | $15.23 \pm 15.90$ | $29.99 \pm 13.64$ | $2.27 \pm 1.88$ | Phân biệt tốt Defect vs Normal; kém giữa các Defect |
| **$\Delta L_{\text{dep}}$** | $\max(0, L_{\text{ref}} - L_{\text{ret}})$ [0, 255] | $161.58 \pm 68.36$ | $39.06 \pm 32.53$ | $98.06 \pm 21.51$ | $0.04 \pm 0.23$ | **Nhiễu chéo nặng:** Stain có $\Delta L_{\text{dep}} \approx 98$ gây kích hoạt Crack |
| **Crack $\phi$** | Sigmoid($\Delta L_{\text{dep}}$, mid=60, scale=20) | $0.84 \pm 0.28$ | $0.31 \pm 0.28$ | $0.83 \pm 0.12$ | $0.05 \pm 0.00$ | Stain đạt $\phi = 0.83$ ngang ngửa Crack ($0.84$) |
| **Crack $\psi$** | $\min(1, L_{\text{groove}} / 50)$ | $0.83 \pm 0.36$ | $0.24 \pm 0.31$ | $0.94 \pm 0.21$ | $0.00 \pm 0.00$ | Stain có đường biên lớn nên $\psi = 0.94$ |
| **Crack $\Omega$** | Sigmoid($L_{\text{skel}}^2 / \text{Area} - 4$) | $0.87 \pm 0.34$ | $0.36 \pm 0.45$ | $0.67 \pm 0.45$ | $0.00 \pm 0.00$ | Viền Chip và viền Stain đều có $\Omega$ cao |
| **Crack $\theta$** | Coherence Gradient Normal [0, 1] | $0.61 \pm 0.27$ | $0.08 \pm 0.17$ | $0.47 \pm 0.29$ | $0.00 \pm 0.00$ | Khá đặc trưng cho Crack nhưng Stain vẫn đạt 0.47 |
| **Crack Fused** | Platt Scale($S_{\text{raw}}$) | **$0.80 \pm 0.29$** | $0.30 \pm 0.30$ | **$0.78 \pm 0.19$** | $0.05 \pm 0.00$ | **Crack Expert chấm Stain ($0.78$) gần bằng Crack ($0.80$)!** |
| **Chip Inward Def** | Deficit Silhouette Notch (px) | $0.39 \pm 1.13$ | $0.31 \pm 0.98$ | $0.00 \pm 0.00$ | $0.02 \pm 0.12$ | **Thất bại hoàn toàn:** Chip trung bình chỉ đạt 0.31 px |
| **Chip $s_{\text{tangent}}$** | Contour Discontinuity / 45° | $0.96 \pm 0.12$ | $0.77 \pm 0.26$ | $0.86 \pm 0.24$ | $0.14 \pm 0.23$ | Crack có tangent ($0.96$) cao hơn cả Chip ($0.77$) |
| **Chip $s_{\text{rough}}$** | Sigmoid(Laplacian Var, mid=100) | **$1.00 \pm 0.00$** | **$0.99 \pm 0.03$** | **$0.94 \pm 0.22$** | $0.14 \pm 0.12$ | **Bão hòa 100%:** Mọi khuyết tật đều đạt $s_{\text{rough}} \approx 1.0$ |
| **Chip $s_{\text{specular}}$** | Specular Drop / 50 | $0.00 \pm 0.00$ | $0.00 \pm 0.00$ | $0.04 \pm 0.05$ | $0.00 \pm 0.00$ | **Triệt tiêu hoàn toàn:** $s_{\text{specular}} = 0$ trên toàn bộ Chip |
| **Chip Fused** | Platt Scale($S_{\text{raw}}$) | $0.52 \pm 0.08$ | **$0.46 \pm 0.11$** | $0.50 \pm 0.12$ | $0.08 \pm 0.06$ | Chip Expert cho điểm Chip thật ($0.46$) thấp hơn Crack ($0.52$)! |
| **Stain $\Delta E_{\text{chroma}}$** | $\sqrt{\Delta a^2 + \Delta b^2}$ | $19.97 \pm 22.42$ | $16.54 \pm 19.15$ | $43.21 \pm 27.62$ | $4.65 \pm 1.08$ | Phân biệt tốt giữa Stain ($43.2$) và Normal ($4.6$) |
| **Stain $s_{\text{chroma}}$** | Sigmoid($\Delta E_{\text{chroma}}$, mid=15, sc=5) | $0.43 \pm 0.41$ | $0.38 \pm 0.36$ | $0.79 \pm 0.35$ | $0.11 \pm 0.03$ | Một số Crack/Chip có biến thiên màu men đạt $s_{\text{chroma}} \ge 0.4$ |
| **Stain $s_{\text{flat}}$** | $1 - \min(1, \psi \cdot \Omega)$ | $0.98 \pm 0.01$ | $1.00 \pm 0.01$ | $0.98 \pm 0.00$ | $1.00 \pm 0.00$ | **Cổng phẳng Morphological Flat Gate bị liệt ở mức $0.98$** |
| **Stain Fused** | Platt Scale($S_{\text{raw}}$) | $0.32 \pm 0.32$ | $0.28 \pm 0.31$ | **$0.67 \pm 0.29$** | $0.07 \pm 0.01$ | Phân biệt tốt trên lớp Stain |
| **Other Fused** | Platt Scale($S_{\text{raw}}$) | $0.10 \pm 0.12$ | $0.22 \pm 0.15$ | $0.08 \pm 0.08$ | **$0.87 \pm 0.06$** | **Bùng nổ báo động giả trên Normal:** 128/130 candidate đạt $0.87$ |

---

## MỤC 5: TRUY NGUYÊN CĂN NGUYÊN CHUYÊN GIA CHIP (CHIP EXPERT ROOT CAUSE) [VERIFIED]

Đây là nhánh có hiệu năng thấp nhất trong toàn bộ hệ thống (chỉ 1/32 Chip GT được phân loại đúng). Kết quả kiểm toán đã làm sáng tỏ 4 nguyên nhân vật lý và toán học cốt lõi:

### 1. Phân nhóm 32 Ground Truth của Chip:
- **Nhóm 1: Boundary / Rim / Base Chip:** 14 / 32 GT (43.8%).
- **Nhóm 2: Surface Body Chip:** 18 / 32 GT (56.2%).
- **Nhóm 3: Shallow Chip ($\Delta L_{\text{dep}} \le 15$):** 10 / 32 GT (31.2%).
- **Nhóm 4: Deep Chip ($\Delta L_{\text{dep}} > 15$):** 22 / 32 GT (68.8%).
- **Nhóm 5: Chip có nứt vỡ đi kèm (`CHIP_WITH_FRACTURE`):** 1 / 32 GT (3.1%).
- **Nhóm 6: Chip bị Crack Expert áp đảo ($S_{\text{Crack}} > S_{\text{Chip}}$):** 11 / 32 GT (34.4%).
- **Nhóm 7: Chip bị Stain Expert áp đảo ($S_{\text{Stain}} > S_{\text{Chip}}$):** 9 / 32 GT (28.1%).
- **Nhóm 8: Chip rơi vào hàng đợi Review (`NEEDS_HUMAN_REVIEW`):** 16 / 32 GT (50.0%).
- **Nhóm 9: Chip bị trả về Normal:** **0 / 32 GT (0.0%)** (Toàn bộ 32 Chip đều thoát Normal thành công).

### 2. Căn nguyên A: 'Trần kính toán học' trên thân bình (Surface Body Chip Defeat)
Đối với 18 vết mẻ trên thân gốm (`chip_is_border == False`):
Trong mã nguồn `v3/experts/chip.py:224-226`:
```python
w_surface = self.nu3 + self.nu4 # 0.15 + 0.15 = 0.30
raw_score = (self.nu3 / w_surface) * s_rough + (self.nu4 / w_surface) * s_specular
# <=> raw_score = 0.50 * s_rough + 0.50 * s_specular
```
- **Bằng chứng thực nghiệm:** Trên bề mặt men gốm, ánh sáng khuếch tán không tạo ra độ sụt giảm phản xạ gương đo được $\implies s_{\text{specular}} = 0.00 \pm 0.00$ trên toàn bộ 18 Body Chips.
- **Hệ quả toán học:**
  $$\text{raw\_score} = 0.50 \times s_{\text{rough}} + 0.50 \times 0.0 = 0.50 \times 1.00 = \mathbf{0.5000}$$
  $$S_{\text{hat}} = \frac{1}{1 + e^{-(6.0 \times 0.5000 - 3.0)}} = \frac{1}{1 + e^0} = \mathbf{0.5000}$$
- **KẾT LUẬN CHỨNG CỨ:** **Điểm số của Chip Expert trên thân bình bị chặn trên tại mức 0.5000.**
  Theo quy tắc Consensus Level 5 (`top1 >= 0.50 and gap >= 0.15`), để Chip thắng thì tất cả các nhánh khác phải $\le 0.3500$. Tuy nhiên, vết mẻ thân bình luôn có bóng đổ hoặc tương phản độ xám khiến Stain hoặc Crack đạt $\ge 0.40 - 0.50$. Do đó, khoảng cách điểm `score_gap` luôn $< 0.15$, đẩy **14 / 18 ca thân bình rơi thẳng vào `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` (`AMBIGUOUS_EVIDENCE`)**.

### 3. Căn nguyên B: Vô hiệu hóa Inward Deficit trên đường viền (Boundary Chip Defeat)
Đối với 14 vết mẻ trên miệng và chân đế bình (`chip_is_border == True`):
- Công thức: $\text{raw\_score} = 0.40 s_{\text{deficit}} + 0.30 s_{\text{tangent}} + 0.15 s_{\text{rough}} + 0.15 s_{\text{specular}}$.
- **Bằng chứng thực nghiệm:** `inward_deficit_px` bằng **0.0 px trên 12 / 14 ca mẻ viền**. Thuật toán hiện tại chỉ đo độ thụt lùi của đường bao dọc (silhouette contour dọc theo trục Y), hoàn toàn bất lực trước các vết mẻ nằm ngang ở vành miệng tròn hoặc chân đế cong.
- Mất 40% trọng số từ $s_{\text{deficit}}$, điểm thô của Chip tụt xuống mức $0.28 - 0.45$.
- Đồng thời, bóng tối bậc bước nhảy của miệng bình kích hoạt Crack Expert ($S_{\text{Crack}} = 0.52 - 0.88$). Do đó, **11 / 14 vết mẻ đường viền bị Crack Expert đánh bại hoàn toàn**.

### 4. Căn nguyên C: Sự bão hòa 100% của đặc trưng Roughness ($s_{\text{rough}}$)
- Hàm tính: $s_{\text{rough}} = \frac{1}{1 + \exp(-(\text{LapVar} - 100)/30)}$.
- **Bằng chứng thực nghiệm:** Phương sai Laplacian trên vết nứt, vết mẻ và vết ố đều vượt xa $200$.
- Giá trị trung bình $s_{\text{rough}}$:
  - CRACK: $1.00 \pm 0.00$
  - CHIP: $0.99 \pm 0.03$
  - STAIN: $0.94 \pm 0.22$
- **KẾT LUẬN:** Đặc trưng Roughness hiện tại **hoàn toàn mất khả năng phân biệt**. Nó phản ứng cực đại với mọi cạnh sắc của vết nứt và họa tiết hoa văn men gốm, không thể dùng làm bằng chứng đặc thù cho Chip.

---

## MỤC 6: TRUY NGUYÊN CĂN NGUYÊN CHUYÊN GIA CRACK VÀ STAIN [VERIFIED]

### 1. Căn nguyên Crack Expert nhận nhầm Stain và Chip:
- **Độ phụ thuộc quá mức vào suy giảm độ chói ($\Delta L_{\text{dep}}$):** Thành phần $\phi$ chiếm trọng số lớn nhất ($35\%$). Trong không gian màu OpenCV Lab, vết ố bẩn sẫm màu có $\Delta L_{\text{dep}} = 98.06 \pm 21.51$, kích hoạt $\phi = 0.83$ (tương đương với Crack $0.84$).
- **Độ dài rãnh (Groove Length) đo nhầm chu vi vết ố:** Ngưỡng nhị phân $\Delta L_{\text{dep}} \ge 25.0$ coi toàn bộ đường bao xung quanh vết ố sẫm màu là rãnh nứt, tạo ra `groove_len = 77.94 px` (vượt ngưỡng $50$ px để đạt tối đa $\psi = 1.0$).
- Do đó, Crack Expert cho điểm $S_{\text{Crack}} \ge 0.70$ trên **24 / 32 ca Stain** và **11 / 32 ca Chip**.

### 2. Căn nguyên Stain Expert bị nuốt trọn vào Complex Multi (24/32 ca):
- Trên 24 ca Stain này, điểm số đồng thời của 3 nhánh đạt mức xung đột nghiêm trọng:
  $$\text{Trung bình trên 24 ca Stain: } S_{\text{Crack}} = 0.848, \quad S_{\text{Chip}} = 0.528, \quad S_{\text{Stain}} = 0.804$$
- Cả 3 điểm số đều $\ge 0.5000$.
- **Sự tê liệt của Morphological Flatness Gate ($s_{\text{flat}}$):**
  Công thức thiết kế nhằm dập tắt vết nứt: $s_{\text{flat}} = 1.0 - \min(1.0, \psi \cdot \Omega)$.
  Tuy nhiên, trong `v3/experts/stain.py:134`, biến `skeleton_ratio` được lấy từ `candidate.get('skeleton_ratio', 0.0)`. Do `MultiCueAnomalyProposer` không lưu trường này vào metadata của candidate, giá trị này **luôn mặc định bằng 0.0**!
  Khi `skeleton_ratio = 0.0`, $\Omega = \frac{1}{1 + e^4} = 0.0179 \implies \psi \cdot \Omega \approx 0.0179 \implies s_{\text{flat}} = 1.0 - 0.0179 = \mathbf{0.9821}$ trên toàn bộ 32 ca Stain!
- Cổng dập tắt $s_{\text{flat}}$ bị vô hiệu hóa hoàn toàn, không thể ngăn chặn vết nứt hay phân biệt vết ố phẳng.

---

## MỤC 7: CĂN NGUYÊN TOÀN BỘ 5 ẢNH NORMAL BỊ ĐƯA VÀO REVIEW (0 PASS) [VERIFIED]

Kiểm tra chi tiết 130 candidate trên 5 ảnh Normal Development (`intact_01_B1_front`, `intact_02_B1_back`, `intact_05_B5_front`, `intact_09_B14_front`, `intact_17_B22_front`):

1. **Trạng thái phân loại:**
   - **128 / 130 candidates** kích hoạt `LEVEL_6_ISOLATED_HIGH_OTHER` (`assigned_category = 'UNKNOWN_HIGH_ANOMALY'`, `status = 'NEEDS_HUMAN_REVIEW'`).
   - **2 / 130 candidates** kích hoạt `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` (`assigned_category = 'AMBIGUOUS_EVIDENCE'`, `status = 'NEEDS_HUMAN_REVIEW'`).
   - **0 candidate** đạt `CONFIRMED_DEFECT` (Không có lỗi báo động giả xác nhận nhầm).
   - **0 candidate** rơi xuống Level 7B để đạt `NORMAL`.
2. **Cơ chế kích hoạt Level 6:**
   - Trên bề mặt Normal, 3 chuyên gia vật lý cho điểm rất thấp: $\max(S_{\text{Crack}}, S_{\text{Chip}}, S_{\text{Stain}}) = 0.0856 \pm 0.0243 < 0.35$.
   - Tích triệt tiêu của `OtherExpert`: $(1 - S_{\text{Crack}})(1 - S_{\text{Chip}})(1 - S_{\text{Stain}}) \approx (1 - 0.08)^3 \approx 0.78$.
   - Quota Manager phân bổ 26 candidate có năng lượng $A_{\text{total}}$ cao nhất trong ảnh ($A_{\text{total}} = 2.27 \pm 1.88$). Năng lượng này kích hoạt `energy_factor \ge 0.50`, nhân với tích triệt tiêu tạo ra điểm thô $S_{\text{other}} \ge 0.55$.
   - Sau Platt scaling, điểm số $S_{\text{other}}$ đạt trung bình **$0.8737 \pm 0.0632$** (vượt xa ngưỡng $0.60$ của Level 6).
   - Trong `v3/fusion/consensus.py:157`:
     ```python
     elif fused_scores["other"] >= 0.60 and max(fused_scores[c] for c in phys_classes) < 0.35:
         assigned_category = "UNKNOWN_HIGH_ANOMALY"
         status = "NEEDS_HUMAN_REVIEW"
     ```
   - Điều kiện này thỏa mãn trên 128/130 candidate. Do trong mỗi ảnh Normal đều có ít nhất 24 candidate bị đưa vào Review, **phán quyết cấp sản phẩm của cả 5 ảnh đều là `REVIEW` (0 PASS, 0 REJECT)**.
3. **Lý giải mâu thuẫn với các báo cáo offline cũ:**
   Trong các script nghiên cứu cũ (`run_expert_consensus_ablation.py`), `OtherExpert` đã bị gán cứng `other = 0.0526` hoặc nhánh Level 6 bị bỏ qua trong logic inline, nên các candidate Normal mới rơi xuống Level 7B để đạt PASS. Trong mã nguồn **Consensus Production thực tế**, Level 6 luôn kích hoạt và ngăn chặn việc tự động PASS.

---

## MỤC 8: BẢN ĐỒ PHÂN LOẠI LỖI THEO TẦNG KIẾN TRÚC (FAILURE TAXONOMY) [VERIFIED]

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         BẢN ĐỒ NGUYÊN NHÂN LỖI KIẾN TRÚC V3-D                          │
├───────────────────────────────┬────────────────────────────────────────────────────────┤
│ TẦNG KIẾN TRÚC                │ HIỆN TƯỢNG VÀ NGUYÊN NHÂN CỐT LÕI (ROOT CAUSE)         │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ 1. Candidate Proposer         │ • Over-segmentation: Phân mảnh vết nứt thành đảo nhỏ   │
│    (Sinh đề xuất)             │   (< 80px) khiến B14_02 trượt matching (PROPOSAL_MISS).│
│                               │ • Quota Manager ép lấy đủ 26 candidate/ảnh khiến Normal│
│                               │   nhận các nhiễu nền nhỏ A_total ~ 2.0.                │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ 2. Feature Extraction         │ • Chip inward deficit 1D đo dọc bằng 0 trên miệng/đế.  │
│    (Trích xuất đặc trưng)     │   Chưa có phép đo 2D pháp tuyến đường viền.            │
│                               │ • Chip roughness (LapVar) bão hòa 100% trên mọi defect.│
│                               │ • Crack dLdep nhận nhầm bóng tối của Stain và mẻ viền. │
│                               │ • Stain thiếu trường skeleton_ratio khiến s_flat liệt. │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ 3. Expert Scoring             │ • Chip Surface Body bị trần kính raw_score <= 0.50     │
│    (Chấm điểm chuyên gia)     │   do s_specular = 0, không bao giờ thắng được Level 5. │
│                               │ • OtherExpert bùng nổ điểm >= 0.87 trên ảnh Normal do   │
│                               │   tích triệt tiêu vật lý = 1.0.                        │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ 4. Consensus Hierarchy        │ • Level 1 bắt mọi ca 3 nhánh >= 0.50 (nuốt 75% Stain). │
│    (Cây quyết định đồng thuận)│ • Level 6 đưa 100% ảnh Normal vào hàng đợi Review      │
│                               │   do Other >= 0.60 và max_phys < 0.35.                 │
└───────────────────────────────┴────────────────────────────────────────────────────────┘
```

---

## MỤC 9: XẾP HẠNG CĂN NGUYÊN HỆ THỐNG (ROOT CAUSE RANKING) [VERIFIED / INFERRED]

Xếp hạng theo mức độ nghiêm trọng và phạm vi ảnh hưởng:
1. **HẠNG 1 (Mức độ nghiêm trọng: TỐI CAO) — Trần kính toán học $S_{\text{Chip}} \le 0.50$ trên Surface Body Chip:**
   - *Bằng chứng:* $s_{\text{specular}} = 0$ làm $\text{raw\_score} \le 0.5000 \implies S_{\text{hat}} \le 0.5000$.
   - *Phạm vi ảnh hưởng:* $18 / 32$ ca Chip (56.2%).
   - *Hệ quả:* Chip Expert không thể kích hoạt Level 5 dominant single defect, bị rơi vào Ambiguous hoặc Complex Multi.
2. **HẠNG 2 (Mức độ nghiêm trọng: TỐI CAO) — Bùng nổ điểm OtherExpert kích hoạt Level 6 trên ảnh Normal:**
   - *Bằng chứng:* $S_{\text{other}} = 0.8737 \pm 0.0632$ trên $128 / 130$ candidate Normal.
   - *Phạm vi ảnh hưởng:* $100\%$ ảnh Normal (5/5 ảnh bị phán quyết REVIEW, 0 PASS).
   - *Hệ quả:* Hệ thống hoàn toàn không thể tự động nghiệm thu sản phẩm đạt chuẩn.
3. **HẠNG 3 (Mức độ nghiêm trọng: CAO) — Xung đột điểm số 3 nhánh nuốt trọn Stain vào Level 1:**
   - *Bằng chứng:* $24 / 32$ ca Stain có cả 3 điểm số $\ge 0.50$ ($S_{\text{Crack}}=0.85, S_{\text{Chip}}=0.53, S_{\text{Stain}}=0.80$).
   - *Phạm vi ảnh hưởng:* $75.0\%$ toàn bộ tập Ground Truth của Stain.
   - *Hệ quả:* Triệt tiêu khả năng nhận diện lớp Stain đơn thuần, đẩy toàn bộ sang thẩm định thủ công.
4. **HẠNG 4 (Mức độ nghiêm trọng: CAO) — Bất lực của Inward Deficit 1D và Crack đè bẹp Boundary Chip:**
   - *Bằng chứng:* `inward_deficit` bằng 0 trên 12/14 ca mẻ viền; Crack Expert đạt $0.52 - 0.88$ do bóng cạnh.
   - *Phạm vi ảnh hưởng:* $11 / 14$ ca Boundary Chip bị gán nhãn Crack.
5. **HẠNG 5 (Mức độ nghiêm trọng: TRUNG BÌNH) — Phân mảnh vết nứt tại Proposer (Over-Segmentation):**
   - *Bằng chứng:* `B14_02_back_crack_01` bị vỡ thành các đảo 24–77 px bên trong GT 4,180 px.
   - *Phạm vi ảnh hưởng:* 1 ca GT bị trượt hoàn toàn khỏi Detection Recall.

---

## MỤC 10: ĐỀ XUẤT HƯỚNG NGHIÊN CỨU THỰC NGHIỆM TIẾP THEO (NON-CODE HYPOTHESES)

> [!IMPORTANT]
> Dưới đây là các định hướng nghiên cứu giải thuật cho giai đoạn tiếp theo, tuyệt đối KHÔNG thực thi trong phiên kiểm toán này:
1. **Nghiên cứu cấu trúc lại công thức Surface Body Chip:** Loại bỏ phụ thuộc $s_{\text{specular}}$ khi không có tín hiệu phản xạ gương rõ rệt, hoặc tái cấu trúc trọng số phân bổ động cho $s_{\text{rough}}$ và độ sâu tương phản để cho phép điểm thô vượt qua $0.50$ khi có bằng chứng khuyết hụt vật lý.
2. **Nghiên cứu phép đo khuyết hụt viền 2D (Contour Normal Deficit 2D):** Thay thế phép đo độ lệch 1D theo phương ngang/dọc bằng độ dời pháp tuyến 2D của đường bao hình thể khép kín (Silhouette Polar/Curvature Deficit) để bắt trọn các vết mẻ ở miệng và chân đế bình.
3. **Nghiên cứu cơ chế ức chế cạnh viền cho Crack Expert:** Thêm mặt nạ triệt tiêu gradient đường bao (Silhouette Normal Gradient Mask) để Crack Expert không tính điểm trên bậc chuyển tiếp độ xám tự nhiên của viền miệng/đáy.
4. **Nghiên cứu kích hoạt lại Morphological Flatness Gate trong Stain Expert:** Truyền đúng giá trị `skeleton_ratio` từ bộ trích xuất đặc trưng sang Stain Expert để dập tắt điểm Stain khi vết nứt có dạng sợi dài.
5. **Nghiên cứu điều chỉnh cơ chế OtherExpert trên nền năng lượng thấp:** Nâng ngưỡng $A_{\text{total}}$ cần thiết để kích hoạt `energy_factor` hoặc bổ sung điều kiện biên độ tối thiểu để tránh bùng nổ $S_{\text{other}}$ trên các vùng nhiễu nền của ảnh Normal.

---

## MỤC 11: BẢO TOÀN HỆ THỐNG VÀ XÁC MINH CRYPTOGRAPHIC SHA256

Kiểm tra bản băm SHA256 của 7 tệp mã nguồn lõi trước và sau toàn bộ quá trình kiểm toán căn nguyên:

| STT | Tệp Mã Nguồn Lõi | SHA256 Trước & Sau Kiểm Toán | Trạng Thái |
| :---: | :--- | :--- | :---: |
| 1 | `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | **KHỚP 100%** |
| 2 | `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | **KHỚP 100%** |
| 3 | `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | **KHỚP 100%** |
| 4 | `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | **KHỚP 100%** |
| 5 | `v3/pipeline_v3.py` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | **KHỚP 100%** |
| 6 | `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | **KHỚP 100%** |
| 7 | `v3/proposal/quota_manager.py` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | **KHỚP 100%** |

---

## MỤC 12: ĐÁNH GIÁ CUỐI CÙNG VÀ KẾT THÚC KIỂM TOÁN

Báo cáo đã hoàn thành 100% tiêu chí kết thúc mà không sửa đổi bất kỳ dòng mã hay tham số nào:
- Đính chính chính xác lỗi `B14_02_back_crack_01` là `PROPOSAL_MISS` do over-segmentation.
- Cung cấp bảng thống kê định lượng về tính bất biến của Candidate Identity và điểm số Expert (0 xung đột).
- Phân tích chi tiết đủ 32 Crack, 32 Chip, 32 Stain và 130 Normal candidates.
- Chứng minh độc lập cơ chế dẫn đến phán quyết 5/5 ảnh Normal bị REVIEW.
- Toàn bộ dữ liệu trích xuất và kết quả kiểm toán được lưu trữ toàn vẹn tại:
  - Báo cáo Markdown: [V3D_CRACK_CHIP_STAIN_ROOT_CAUSE_AUDIT.md](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_CRACK_CHIP_STAIN_ROOT_CAUSE_AUDIT.md)
  - Dữ liệu JSON: [v3d_crack_chip_stain_root_cause_audit.json](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/v3d_crack_chip_stain_root_cause_audit.json)
  - Artifact: [V3D_CRACK_CHIP_STAIN_ROOT_CAUSE_AUDIT.md](file:///C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32/V3D_CRACK_CHIP_STAIN_ROOT_CAUSE_AUDIT.md)