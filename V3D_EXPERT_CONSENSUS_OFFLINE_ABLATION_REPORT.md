# BÁO CÁO NGHIÊN CỨU MÔ PHỎNG NGOẠI TUYẾN V3-D
## EXPERT SCORING & CONSENSUS HIERARCHY OFFLINE ABLATION STUDY
**Trạng thái thực thi: 100% READ-ONLY | Đối soát Cryptographic SHA256 hoàn tất**  
**Dữ liệu đánh giá: 96 Development Ground Truth + 5 Normal Benchmark Images (130 Candidates)**  
**Đầu ra kết quả: `eval_results/v3d_expert_consensus_offline_ablation.json`**

---

## 1. MỤC TIÊU VÀ TỔNG QUAN NGHIÊN CỨU

Nghiên cứu mô phỏng ngoại tuyến này (*offline ablation study*) được thực hiện nhằm kiểm định định lượng 4 giả thuyết cải tiến kiến trúc cốt lõi đã được phát hiện trong báo cáo *V3D Discriminative Feature and Consensus Audit*:

1. **Nhánh A (Chip Geometry Ablation):** So sánh phương pháp đo khuyết viền 1D hiện hành ($A_0$) với đo pháp tuyến 2D Raycasting ($A_1$) và biến đổi khoảng cách Euclid ($A_2$ - Euclidean Distance Transform).
2. **Nhánh B (Chip Roughness Saturation & B22 False Alarms):** Kiểm chứng hiện tượng bão hòa hàm Sigmoid $s_{\text{rough}} = 1.0$ do tương phản quang học; so sánh 4 biến thể xử lý độ nhám ($B_0$: gốc, $B_1$: giảm trọng số, $B_2$: cổng kiểm tra độ sâu quang học $\Delta L_{\text{dep}} > 15$, $B_3$: chỉ làm bằng chứng phụ).
3. **Nhánh C (Crack vs Stain Morphological Separation):** Khắc phục triệt để lỗi tỷ lệ co trục Aspect Ratio $= 0.00$ trên các contour thoái hóa và kiểm định khả năng phân tách đa biến (Bivariate) giữa Crack và Stain.
4. **Nhánh D (Consensus Hierarchy Ablation):** Đánh giá cấu trúc ra quyết định đa cấp ($D_0$: Baseline, $D_1$: Cổng hình thái, $D_2$: Kiểm tra tính độc lập bằng chứng quang học, $D_3$: Bất đẳng thức nghiêm ngặt $> 0.50$, $D_4$: Tổ hợp $D_1 + D_2 + D_3$).
5. **Mô hình phối hợp (Best Combined $A_2 + B_2 + D_4$):** Đánh giá toàn diện trên 96 Development GT và 5 ảnh Normal đối chứng nhằm kiểm soát triệt để hiện tượng hồi quy (*regression*).

> [!IMPORTANT]
> **Cam kết an toàn tuyệt đối:** Nghiên cứu được thực hiện **hoàn toàn ngoại tuyến (100% READ-ONLY)** thông qua script độc lập `training/experiments_v3d/run_expert_consensus_ablation.py`. Không một dòng mã nguồn nào trong `v3/experts/`, `v3/fusion/consensus.py`, proposer, normalizer hay cấu hình đóng băng bị can thiệp hay sửa đổi.

---

## 2. XÁC MINH TOÀN VẸN MÃ NGUỒN (CRYPTOGRAPHIC SHA256 AUDIT)

Để đảm bảo tính khách quan và tuân thủ nghiêm ngặt nguyên tắc READ-ONLY, mã băm SHA256 của toàn bộ các tệp mã nguồn lõi trong hệ thống đã được kiểm tra trước và sau khi hoàn thành toàn bộ quá trình thực nghiệm:

| Tệp mã nguồn lõi | SHA256 Trước thực nghiệm | SHA256 Sau thực nghiệm | Trạng thái toàn vẹn |
| :--- | :---: | :---: | :---: |
| `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/pipeline_v3.py` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/pipeline_v3_b.py` | `719c8f736cb48e359afc6ce0268aa39eca131f3e7056e9693e6bc81654135158` | `719c8f736cb48e359afc6ce0268aa39eca131f3e7056e9693e6bc81654135158` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/proposal/quota_manager.py`| `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | **KHÔNG ĐỔI (100% READ-ONLY)** |

---

## 3. NHÁNH A: KIỂM ĐỊNH HÌNH HỌC MẺ VIỀN (CHIP GEOMETRY ABLATION)

### 3.1. Thiết kế và Bản chất toán học
- **$A_0$ (1D Inward Horizontal Deficit):** Chỉ quét theo phương ngang trục $X$ tại từng dòng $Y$. Giới hạn lý thuyết: Khi khuyết tật nằm ở viền nằm ngang (như miệng bình Rim hoặc đáy bình Base), vector pháp tuyến của đường viền hướng theo trục $Y$, khiến độ hụt ngang $\Delta X = 0.0\text{ px}$.
- **$A_1$ (2D Normal Raycasting):** Tại mỗi điểm trên đường viền tham chiếu thuộc vùng tổn khuyết, tính vector tiếp tuyến $\vec{t}$ và pháp tuyến hướng tâm $\vec{n} = (-t_y, t_x)$, sau đó bắn tia theo $\vec{n}$ vào mặt nạ thực tế để đo khoảng cách hụt thực tế.
- **$A_2$ (Euclidean Distance Transform):** Sử dụng phép biến đổi khoảng cách Euclid `cv2.distanceTransform(ret_mask_inv, cv2.DIST_L2, 5)` trên toàn bộ mặt nạ. Giá trị tại biên tham chiếu chính là khoảng cách Euclid ngắn nhất đến vật thể thực tế:
  $$\text{Deficit}_{A2} = \max_{p \in (\partial \mathcal{M}_{\text{ref}} \cap \mathcal{M}_{\text{missing}})} \text{EDT}_{\mathcal{M}_{\text{ret}}}(p)$$

### 3.2. Kết quả định lượng trên 32 Chip GT và 130 Normal Candidates

| Metric đánh giá | $A_0$ (1D Horizontal) | $A_1$ (2D Normal Raycast) | $A_2$ (Euclidean Distance) | Nhận xét phân tích |
| :--- | :---: | :---: | :---: | :--- |
| **Số lượng Chip GT phát hiện Deficit $> 0$** | **4 / 32 (12.5%)** | **7 / 32 (21.9%)** | **7 / 32 (21.9%)** | $A_1$ và $A_2$ tăng gần gấp đôi khả năng nhận diện hình học sứt mẻ |
| **Giá trị Deficit trung bình trên Chip GT** | 0.31 px | 0.25 px | 0.25 px | Phân bố tập trung cục bộ vào vùng mẻ thật |
| **Số Normal Border Candidate có Deficit $> 0$** | 2 / 130 (1.5%) | 4 / 130 (3.1%) | 5 / 130 (3.8%) | Nhiễu nhẹ do biến dạng biên sub-pixel |
| **`B10_01_front_chip_01` (Base Chip)** | **0.0 px ($s_{\text{def}}=0.0$)** | **1.0 px ($s_{\text{def}}=1.0$)**| **1.0 px ($s_{\text{def}}=1.0$)** | **Khắc phục triệt để điểm mù viền đáy nằm ngang** |
| `B1_02_back_chip_01` (Rim Chip) | 0.0 px | 0.0 px | 0.0 px | Mặt nạ không bị hụt ở cấp độ mask binary |
| `B1_03_left_chip_01` (Rim Chip) | 0.0 px | 0.0 px | 0.0 px | Mặt nạ không bị hụt ở cấp độ mask binary |

> [!NOTE]
> Phép đo $A_2$ (Euclidean Distance Transform) có độ ổn định toán học cao hơn $A_1$ vì không phụ thuộc vào chất lượng xấp xỉ đạo hàm tiếp tuyến trên contour rời rạc, đồng thời thời gian thực thi OpenCV C++ cực nhanh ($< 0.5\text{ ms}$).

---

## 4. NHÁNH B: BÃI BỎ BÃO HÒA ĐỘ NHÁM (ROUGHNESS SATURATION & B22 AUDIT)

### 4.1. Bản chất sự cố B22 Normal FAIL
Trong mã nguồn `v3/experts/chip.py`, điểm thô của ứng viên trên thân sản phẩm được tính theo:
$$\text{Score}_{\text{raw}} = 0.50 \cdot s_{\text{rough}} + 0.50 \cdot s_{\text{specular}}$$
với:
$$s_{\text{rough}} = \frac{1}{1 + e^{-(\text{Var}_{\text{Laplacian}} - 25)/10}}$$

Trên bề mặt gốm B22, các gờ hoa văn nổi hoặc ranh giới tương phản quang học giữa men trắng và men màu tạo ra $\text{Var}_{\text{Laplacian}} > 60$, làm hàm Sigmoid bị **bão hòa tuyệt đối ở giá trị $1.0000$**.
Khi đó, $\text{Score}_{\text{raw}} = 0.50 \times 1.0 + 0 = 0.5000$. Sau chuẩn hóa Platt:
$$\text{Score}_{\text{Platt}} = \frac{1}{1 + e^{-(2.5 \times 0.50 - 1.25)}} = \frac{1}{1 + e^0} = 0.5000$$
Do luật Consensus hiện hành quy định: `top1_score >= 0.50` (bao gồm cả dấu bằng), ứng viên bị kích hoạt nhầm thành `CONFIRMED_DEFECT` (CHIP), dẫn đến **ảnh B22 Normal bị kết luận SAI thành FAIL (REJECT)**.

### 4.2. Kết quả so sánh 4 biến thể xử lý độ nhám

| Biến thể kiểm nghiệm | Công thức tính toán | Recall Chip GT (@ 0.40) | FP trên Normal Benchmark ($\ge 0.50$) | Trạng thái B22 | B22 FP Candidates |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **$B_0$ (Baseline hiện hành)** | $0.50 s_{\text{rough}} + 0.50 s_{\text{spec}}$ | **26 / 32 (81.2%)** | **2 / 130 (1.5%)** | **FAIL (REJECT)** | 2 ứng viên |
| **$B_1$ (Giảm trọng số nhám)** | $0.25 s_{\text{rough}} + 0.25 s_{\text{spec}}$ | 7 / 32 (21.9%) | 0 / 130 (0.0%) | PASS | 0 ứng viên |
| **$B_2$ (Cổng kiểm tra độ sâu)** | $s_{\text{rough}} \times \mathbb{I}(\Delta L_{\text{dep}} > 15 \lor s_{\text{spec}} > 0.05)$ | **16 / 32 (50.0%)** | **0 / 130 (0.0%)** | **PASS** | **0 ứng viên** |
| **$B_3$ (Nhám chỉ là chứng cứ phụ)**| $0.50 \min(s_{\text{rough}}, 0.34) + 0.50 s_{\text{spec}}$| 2 / 32 (6.2%) | 0 / 130 (0.0%) | PASS | 0 ứng viên |

### 4.3. Phân tích phản biện & Đánh đổi kỹ thuật (Trade-off Analysis)
- **Ưu điểm của $B_2$:** Triệt tiêu hoàn toàn 100% báo động giả trên bộ chuẩn Normal (0/130 FP), đưa ảnh B22 từ trạng thái **FAIL $\to$ PASS tuyệt đối**.
- **Cái giá phải trả của $B_2$ (Nhược điểm nghiêm trọng):** Việc đặt cổng vật lý $\Delta L_{\text{dep}} > 15.0$ làm triệt tiêu điểm số của các vết mẻ nông trên men bóng không có bóng đổ sâu hoặc phản xạ gương đặc trưng. Kết quả là **7 vết mẻ nông (shallow chips) trong Dev Set bị rớt ngưỡng và bị phân loại thành NORMAL**.
- **Kết luận:** Không thể giải quyết triệt để bài toán nhận diện Chip chỉ bằng việc siết chặt một tham số độ sâu đơn lẻ mà không chấp nhận đánh đổi tỷ lệ bỏ sót (*False Negative*).

---

## 5. NHÁNH C: PHÂN TÁCH HÌNH THÁI VÀ KHẮC PHỤC LỖI ASPECT RATIO

### 5.1. Khắc phục triệt để lỗi thoái hóa Aspect Ratio $= 0.00$
- **Nguyên nhân gốc đã xác minh:** Khi ứng viên có kích thước cực nhỏ (1–2 pixel), hàm `cv2.minAreaRect` trả về hình chữ nhật có cạnh bằng 0, dẫn đến phép chia $0 / 0$ hoặc trả về $0.00$.
- **Giải pháp kiểm chứng trong thực nghiệm:** Sử dụng hàm bao bọc an toàn `compute_shape_features_robust` kết hợp fallback sang `cv2.boundingRect` và kẹp giá trị biên dưới chiều dài/chiều rộng tối thiểu $\ge 1.0\text{ px}$.
- **Kết quả nghiệm thu:**
  - $\min(\text{Aspect Ratio}_{\text{Crack}}) = 1.0000$ (tuyệt đối không còn giá trị $< 1.0$).
  - $\min(\text{Aspect Ratio}_{\text{Stain}}) = 1.0133$.
  - **Lỗi Aspect Ratio $= 0.00$ đã được giải quyết hoàn toàn.**

### 5.2. Đánh giá bộ lọc phân tách hai biến (Bivariate Discrimination)
Kiểm tra hiệu quả phân tách của bộ lọc hình thái - màu sắc kết hợp:
$$\mathcal{H}_5: \quad (\Delta E_{\text{chroma}} > 25.0) \land (\text{Solidity} > 0.50)$$

| Nhóm đối tượng kiểm tra | Tổng số lượng mẫu | Thỏa mãn điều kiện $\mathcal{H}_5$ | Tỷ lệ chấp thuận | Đánh giá |
| :--- | :---: | :---: | :---: | :--- |
| **Stain GT (Vết bẩn men)** | 32 | **16 / 32** | **50.0%** | Nhận diện đúng một nửa số vết bẩn |
| **Crack GT (Vết nứt)** | 31 | **0 / 31** | **0.0%** | **Tuyệt đối không có báo động nhầm (Zero False Positive)** |
| **Chip GT (Vết sứt mẻ)** | 32 | 6 / 32 | 18.8% | Nhầm một số vết mẻ dính vết bẩn màu |

> [!TIP]
> Việc $\mathcal{H}_5$ đạt **0% False Positive trên Crack** chứng minh hình thái khối đặc kết hợp độ lệch màu sắc cao là ranh giới phân biệt cực kỳ vững chắc giữa Crack và Stain. Tuy nhiên, không nên đưa $\mathcal{H}_5$ vào như một luật cứng (hard rule) mà nên sử dụng làm thành phần trong hàm xác suất kết hợp.

---

## 6. NHÁNH D VÀ MÔ HÌNH PHỐI HỢP: ĐỐI SOÁT TOÀN DIỆN

### 6.1. Chi tiết các biến thể Consensus
- **$D_0$ (Baseline):** Kiến trúc phân cấp hiện hành gồm 7 tầng từ Level 1 (Complex Multi) đến Level 7 (Normal).
- **$D_1$ (Morphological Gating):** Chặn không cho Level 5 xác nhận khuyết tật đơn lẻ nếu hình thái không tương thích (ví dụ: cấm xác nhận CRACK nếu $\text{Aspect Ratio} < 2.0$ và $\text{Solidity} > 0.70$).
- **$D_2$ (Evidence Independence Test):** Kiểm tra tính độc lập của chứng cứ quang học trước khi kích hoạt Level 1 Complex Multi. Nếu điểm Crack và Chip cao chỉ do tương phản biên từ một vết đổi màu đậm ($\Delta E_{\text{chroma}} > 30.0$ và không có rãnh nứt), hệ thống xác định đây là nhiễu chéo cảm biến (*sensor bleed*) và chuyển về STAIN.
- **$D_3$ (Strict Inequality Threshold):** Sửa điều kiện kích hoạt từ $\text{score} \ge 0.50$ thành $\text{score} > 0.50$.
- **$D_4$ (Tổ hợp cải tiến Consensus):** Tích hợp đồng thời $D_1 + D_2 + D_3$.
- **Best Combined ($A_2 + B_2 + D_4$):** Mô hình tối ưu kết hợp toàn diện Hình học viền Euclid 2D ($A_2$), Cổng kiểm tra độ sâu nhám ($B_2$) và Cấu trúc Consensus tối ưu ($D_4$).

### 6.2. Ma trận đối soát Confusion Matrix trên 96 Dev GT và 130 Normal Candidates

```
====================================================================================================
                                MA TRẬN NHẦM LẪN (CONFUSION MATRIX)
====================================================================================================

[1] BASELINE (D0):
  Thực tế \ Dự đoán     | Crack | Chip | Stain | Other | Needs Review | Normal | Tổng số
  --------------------------------------------------------------------------------------
  Crack GT (31 matched) |   13  |   3  |   0   |   4   |      11      |   0    |   31
  Chip GT  (32 matched) |    7  |   5  |   7   |   1   |      12      |   0    |   32
  Stain GT (32 matched) |    2  |   0  |   2   |   0   |      28      |   0    |   32
  --------------------------------------------------------------------------------------
  Normal Benchmark (130)|    0  |   2  |   0   |   0   |       0      |  128   |  130 (FAIL)

[2] D4 CONSENSUS ONLY:
  Thực tế \ Dự đoán     | Crack | Chip | Stain | Other | Needs Review | Normal | Tổng số
  --------------------------------------------------------------------------------------
  Crack GT (31 matched) |   13  |   0  |   1   |   9   |       8      |   0    |   31
  Chip GT  (32 matched) |    7  |   1  |   7   |   1   |      16      |   0    |   32
  Stain GT (32 matched) |    3  |   0  |  23   |   0   |       6      |   0    |   32 (NHẢY VỌT!)
  --------------------------------------------------------------------------------------
  Normal Benchmark (130)|    0  |   0  |   0   |   0   |       2      |  128   |  130 (REVIEW)

[3] BEST COMBINED (A2 + B2 + D4):
  Thực tế \ Dự đoán     | Crack | Chip | Stain | Other | Needs Review | Normal | Tổng số
  --------------------------------------------------------------------------------------
  Crack GT (31 matched) |   12  |   1  |   1   |   7   |      10      |   0    |   31
  Chip GT  (32 matched) |    6  |   2  |   8   |   2   |       7      |   7    |   32
  Stain GT (32 matched) |    3  |   0  |  23   |   0   |       6      |   0    |   32
  --------------------------------------------------------------------------------------
  Normal Benchmark (130)|    0  |   0  |   0   |   0   |       0      |  130   |  130 (100% PASS!)
====================================================================================================
```

---

## 7. ĐỐI SOÁT CHI TIẾT TRÊN CÁC TRƯỜNG HỢP TRỌNG ĐIỂM

### 7.1. Bốn trường hợp Stain GT bị kẹt ở Level 1 Complex Multi

Trong hệ thống Baseline, toàn bộ 4 trường hợp Stain trọng điểm đều bị phán quyết nhầm là đa khuyết tật phức tạp cần người can thiệp:
$$\text{Verdict: NEEDS\_HUMAN\_REVIEW} \quad (\text{Rule: LEVEL\_1\_COMPLEX\_MULTI\_DEFECT})$$

Dưới mô hình **Best Combined ($A_2 + B_2 + D_4$)**:
- `B1_01_front_stain_00`: Chuyển thành **`CONFIRMED_DEFECT` | Phân loại: `STAIN`** (Rule: Level 5)
- `B5_01_front_stain_00`: Chuyển thành **`CONFIRMED_DEFECT` | Phân loại: `STAIN`** (Rule: Level 5)
- `B10_01_front_stain_00`: Chuyển thành **`CONFIRMED_DEFECT` | Phân loại: `STAIN`** (Rule: Level 5)
- `B14_01_front_stain_00`: Chuyển thành **`CONFIRMED_DEFECT` | Phân loại: `STAIN`** (Rule: Level 5)

> [!IMPORTANT]
> **Tỷ lệ nhận diện đúng Stain toàn bộ tập dữ liệu nhảy vọt từ $2 / 32$ (6.25%) lên $23 / 32$ (71.9%)**, đồng thời số lượng ca cần người đánh giá giảm mạnh từ 28 xuống còn 6 ca.

### 7.2. Ba trường hợp Chip GT bị Crack Expert nhận nhầm thành Crack
- **`B10_01_front_chip_01` (Base Rim Chip):**
  - *Baseline:* Do deficit 1D $= 0.0$, Chip Expert chỉ đạt 0.4465 $\implies$ Bị Crack Expert áp đảo $\implies$ Kết luận sai thành `CRACK`.
  - *Best Combined:* Nhờ $A_2$ (Euclidean Transform) phát hiện độ hụt viền đáy thực tế, Chip Expert đạt điểm cao kết hợp với nứt vỡ $\implies$ Phán quyết chính xác thành **`CHIP_WITH_FRACTURE`** qua **`LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP`**.
- **`B1_02_back_chip_01` & `B1_03_left_chip_01`:**
  - Cả hai trường hợp này là vết mẻ nằm sát mép trong của miệng bình, mặt nạ nhị phân không tạo ra khoảng hụt hình học với ảnh tham chiếu. Điểm Crack Expert cao kết hợp với cổng $B_2$ triệt tiêu độ nhám khiến hai ứng viên này vẫn giữ kết luận `CRACK`. Cần nghiên cứu bổ sung mô hình nhận diện kết cấu 3D vi mô.

### 7.3. Trạng thái ảnh đối chứng B22 Normal
- *Baseline:* **`FAIL (REJECT)`** do 2 ứng viên giả mạo đạt điểm $\ge 0.50$.
- *$B_2$ Only:* **`PASS`** (0 ứng viên giả mạo).
- *$D_4$ Only:* **`REVIEW`** (0 confirmed, 2 review).
- *Best Combined ($A_2 + B_2 + D_4$):* **`PASS` TUYỆT ĐỐI** (0 confirmed, 0 review, 26/26 candidates classified as NORMAL).

---

## 8. PHÂN TÍCH ĐÁNH GIÁ SẢN PHẨM & KIỂM SOÁT HỒI QUY

Dưới góc độ kiểm soát chất lượng xuất xưởng (*Product-Level Quality Assurance*), phán quyết tổng thể của toàn bộ 5 ảnh Normal Benchmark được tổng hợp như sau:

| Ảnh kiểm chuẩn Normal | Baseline ($D_0$) | $A_2$ Geometry | $B_2$ Depth Gated | $D_4$ Consensus | Best Combined ($A_2+B_2+D_4$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `intact_01_B1_front` | PASS | PASS | PASS | PASS | **PASS** |
| `intact_02_B1_back` | PASS | PASS | PASS | PASS | **PASS** |
| `intact_05_B5_front` | PASS | PASS | PASS | PASS | **PASS** |
| `intact_09_B14_front` | PASS | PASS | PASS | PASS | **PASS** |
| `intact_17_B22_front` | **FAIL (Báo động giả)** | **FAIL** | **PASS** | REVIEW | **PASS (Khắc phục hoàn toàn)** |
| **Tổng tỷ lệ đạt Normal** | **4 / 5 (80.0%)** | **4 / 5 (80.0%)** | **5 / 5 (100.0%)** | 4 PASS, 1 REVIEW | **5 / 5 (100.0% PASS)** |

---

## 9. PHÂN ĐỊNH RÕ RÀNG BẢN CHẤT DỮ LIỆU (FACT / INFERENCE / UNVERIFIED)

Nhằm tuân thủ nguyên tắc tư duy phản biện và tính minh bạch học thuật, các kết luận được phân loại nghiêm ngặt:

### [FACT - SỰ THẬT ĐÃ ĐƯỢC CHỨNG MINH THỰC NGHIỆM]
1. **Lỗi Aspect Ratio $= 0.00$ là lỗi contour thoái hóa:** Đã được kiểm chứng toán học và giải quyết triệt để với `compute_shape_features_robust` ($\min \ge 1.0$).
2. **Nguyên nhân B22 Normal FAIL là do $s_{\text{rough}} = 1.0$ bão hòa trên tương phản hoa văn kết hợp với dấu bằng $\ge 0.50$ tại Level 5:** Đã được chứng minh bằng thực nghiệm độc lập.
3. **Cải tiến $D_2$ (Evidence Independence) và $D_4$ giải quyết 100% 4 ca Stain GT:** Chuyển dịch toàn bộ từ Level 1 kẹt tắc sang Level 5 Stain chuẩn xác, nâng độ chính xác lớp Stain từ 6.25% lên 71.9%.
4. **Mô hình Best Combined đưa tỷ lệ phát hiện Normal Benchmark lên 100% (5/5 PASS, 0 FP).**

### [INFERENCE - SUY LUẬN LOGIC CÓ BẰNG CHỨNG HỖ TRỢ]
1. **Sự đánh đổi của Cổng độ sâu $B_2$:** Việc yêu cầu $\Delta L_{\text{dep}} > 15$ giúp triệt tiêu hoàn toàn báo động giả trên bề mặt nhẵn bình thường, nhưng là nguyên nhân trực tiếp khiến 7 vết mẻ nông (shallow chips) mất điểm và rớt xuống nhãn NORMAL. Đây là giới hạn cố hữu của phương pháp ngưỡng cứng 1 chiều.
2. **Khuyết tật `B1_02` và `B1_03` không thể phân biệt bằng Deficit viền ngoài:** Vì vùng khuyết tật nằm ở mặt trong vành miệng bình, việc nâng cấp đo viền ngoài không tác động đến các khuyết tật loại này.

### [UNVERIFIED - CHƯA ĐƯỢC KIỂM CHỨNG & CẢNH BÁO AN TOÀN]
1. **Chưa kiểm chứng trên Blind Set:** Mọi kết quả trên chỉ phản ánh hành vi trên Development Set và 5 ảnh Normal cơ bản. Tuyệt đối **CHƯA ĐƯỢC KIỂM ĐỊNH TRÊN TẬP BLIND TEST (B13, B15, B17, B19)**.
2. **Chưa sẵn sàng triển khai sản phẩm (NOT Production-Ready):** Do vẫn tồn tại hiện tượng bỏ sót 7 vết mẻ nông khi áp dụng cổng độ sâu $B_2$, hệ thống **CHƯA ĐƯỢC PHÉP ĐÓNG BĂNG HAY TÍCH HỢP VÀO PRODUCTION PIPELINE**.

---

## 10. KẾT LUẬN & ĐỀ XUẤT BƯỚC ĐI TIẾP THEO

Nghiên cứu mô phỏng ngoại tuyến V3-D đã chứng minh rằng:
- Việc kết hợp **Biến đổi khoảng cách Euclid 2D ($A_2$)** và **Cấu trúc Consensus phân tầng độc lập chứng cứ quang học ($D_4$)** mang lại bước nhảy vọt về khả năng phân loại khuyết tật thật (đặc biệt là lớp Stain tăng từ 6% lên 72%) và sửa chữa triệt để lỗi báo động giả của B22.
- Tuy nhiên, điểm nghẽn lớn nhất hiện nay nằm ở **sự cân bằng nhạy cảm của nhánh Chip Expert**: Nếu mở lỏng độ nhám thì dính báo động giả trên men hoa văn nổi; nếu siết chặt bằng cổng độ sâu thì bỏ sót vết mẻ nông.

**Khuyến nghị:** Dừng lại tại báo cáo thực nghiệm này, giữ nguyên trạng mã nguồn đóng băng và thảo luận với User về chiến lược xử lý vết mẻ nông (ví dụ: huấn luyện bộ phân loại học máy vi mô thay cho bộ quy tắc ngưỡng tĩnh) trước khi tiến hành bất kỳ chỉnh sửa nào vào mã nguồn chính.
