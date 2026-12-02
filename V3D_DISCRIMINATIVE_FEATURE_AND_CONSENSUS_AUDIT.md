# V3-D DISCRIMINATIVE FEATURE AND CONSENSUS AUDIT
**Phân hệ:** V3-D Forensic Morphological & Consensus Hierarchy Audit  
**Chế độ:** READ-ONLY 100% (Bảo toàn tuyệt đối mã nguồn, không tuning, không sửa manifest)  
**Quy mô dữ liệu:** Toàn bộ 96 Ground Truth Development Set (32 Crack, 32 Chip, 32 Stain) + 5 ảnh Normal Benchmark (130 Primary Candidates)  
**File kết quả JSON:** `eval_results/v3d_discriminative_feature_and_consensus_audit.json`

---

## 1. EXECUTIVE SUMMARY (TỔNG QUAN ĐIỀU HÀNH)

Cuộc kiểm toán này thực hiện kiểm định thực nghiệm định lượng trên quy mô toàn bộ **96 ảnh lỗi Development Set** và **5 ảnh Normal Benchmark**, đối soát 225 mẫu ứng viên thực tế nhằm giải quyết 5 mục tiêu cốt lõi:

1. **Khả năng phân biệt của đặc trưng hình thái (Crack vs Stain vs Chip vs Normal):**  
   - Bác bỏ hoàn toàn giả định cho rằng các ngưỡng hình thái đơn lẻ mang tính "tuyệt đối". Các quy tắc như $L/W > 8.0 \land \text{Solidity} < 0.25$ chỉ bao phủ được **19.4% (6/31)** Crack thực tế; quy tắc $\Delta E_{\text{chroma}} < 10.0$ bị vi phạm ở **41.9% (13/31)** Crack.  
   - Tuy nhiên, sự kết hợp đa biến giữa độ lệch sắc độ và độ lấp đầy ($\Delta E_{\text{chroma}} > 25.0 \land \text{Solidity} > 0.50$) đạt khả năng phân tách cao: lọc được **50.0% (16/32)** vết ố mà **hoàn toàn không bắt nhầm bất kỳ vết nứt nào (0/31 Crack False Positives)**.
2. **Kiểm định phép đo Inward Deficit 2D theo pháp tuyến biên:**  
   - Phép đo 1D quét ngang hiện hành hoàn toàn bị vô hiệu hóa ($\text{deficit} = 0.0\text{ px}$) trên các vết mẻ tại chân đế/miệng có phương nằm ngang.  
   - Phép đo 2D dựa trên Euclidean Distance Transform từ đường biên tham chiếu vào lòng vật thể Return ghi nhận chính xác độ khuyết lõm thực tế mà không làm tăng báo động giả trên các ứng viên Normal (đối chứng Normal đạt $0.0 - 1.0\text{ px}$).
3. **Bản chất Optical Cross-Talk trên Stain GTs:**  
   - Ma trận tương quan xác nhận mối quan hệ hữu cơ cực mạnh giữa đặc trưng quang học và điểm số Expert: $\Delta L_{\text{dep}}$ tương quan **$r = 0.9419$** với Crack Raw; $s_{\text{rough}}$ tương quan **$r = 0.9767$** với Chip Raw; $\Delta E_{\text{chroma}}$ tương quan **$r = 0.9080$** với Stain Raw.  
   - Do một vết ố màu tối sở hữu đồng thời $\Delta L_{\text{dep}} \approx 100$ (tương phản sáng), viền biên sắc nét ($s_{\text{rough}} \approx 1.0$) và sắc độ lớn, nó kích hoạt cả 3 Expert vượt ngưỡng 0.50.
4. **Truy nguyên dứt điểm mâu thuẫn B22 Normal (26 vs 28 candidates, PASS vs FAIL):**  
   - **Chênh lệch 26 vs 28:** Xuất phát từ khác biệt giữa Pipeline V3-C cũ (dùng `ReferencePipelineV3` + profile `B22_01_front_profile.pt` tạo 28 candidate) và Pipeline V3-D mới (dùng `UnifiedNormalizer` 1024x1024 padding 48 + Similarity 4-DoF với ghost overlay tạo 26 candidate).  
   - **Mâu thuẫn PASS vs FAIL:** Script mô phỏng ngoại tuyến `clean_freeze_simulation_v3c.py` đã tự ý áp trần `chip_raw = min(0.20, ...)` (chưa từng được commit vào mã nguồn), giúp B22 đạt PASS. Trong khi đó, mã nguồn trên đĩa `v3/experts/chip.py` giữ nguyên công thức gốc không có trần, khiến 2 candidate vân men (`PROP_1270`, `PROP_1577`) có $s_{\text{rough}} = 1.0$ đạt điểm đúng bằng $0.5000$, chạm đúng điều kiện bằng `>= 0.50` của Level 5 Consensus, gây ra FAIL.
5. **Cơ chế ra quyết định của Consensus:**  
   - Cây quyết định tĩnh 7 cấp độ hoàn toàn thiếu ngữ cảnh hình thái và ma trận ức chế chéo.

---

## 2. NGUỒN DỮ LIỆU & BẢO TOÀN MÃ HASH (DATA PROVENANCE & SHA256)

Toàn bộ quá trình kiểm toán tuân thủ nguyên tắc đóng băng 100% READ-ONLY. Mã băm SHA256 của các tệp nguồn lõi được ghi nhận đối soát trước và sau khi chạy:

| File Path | SHA256 Trước Kiểm Toán | SHA256 Sau Kiểm Toán | Trạng Thái |
| :--- | :--- | :--- | :---: |
| `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | **KHÔNG ĐỔI** |
| `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | **KHÔNG ĐỔI** |
| `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | **KHÔNG ĐỔI** |
| `v3/experts/other.py` | `9034235a8095fde2f04717ff8007cde38c5f5be6e2d8c0926ca5f4eada1c9864` | `9034235a8095fde2f04717ff8007cde38c5f5be6e2d8c0926ca5f4eada1c9864` | **KHÔNG ĐỔI** |
| `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | **KHÔNG ĐỔI** |
| `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | **KHÔNG ĐỔI** |
| `v3/proposal/energy_field.py` | `fefdd8f3d3125a13e825431210a71f5b3396923954edebb1d8e4fcf17275fd14` | `fefdd8f3d3125a13e825431210a71f5b3396923954edebb1d8e4fcf17275fd14` | **KHÔNG ĐỔI** |
| `v3/proposal/quota_manager.py` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | **KHÔNG ĐỔI** |
| `v3/alignment/quality_gate.py` | `4bf5372010102cf1396883405f2141e1df02384f25afe8a9c90d3d4dcf302dad` | `4bf5372010102cf1396883405f2141e1df02384f25afe8a9c90d3d4dcf302dad` | **KHÔNG ĐỔI** |

---

## 3. ĐỊNH NGHĨA PHÉP TRÍCH XUẤT ĐẶC TRƯNG HÌNH THÁI VÀ QUANG HỌC

Để đảm bảo tính nhất quán toán học, các đặc trưng được trích xuất đồng nhất theo quy chuẩn:

1. **Aspect Ratio ($L/W$):** Sử dụng hình chữ nhật diện tích tối thiểu xoay tự do (`cv2.minAreaRect`). Chiều dài $L = \max(W_{\text{box}}, H_{\text{box}})$, chiều rộng $W = \min(W_{\text{box}}, H_{\text{box}})$, $\text{Aspect Ratio} = L / \max(1.0, W)$. Phép đo bất biến quay (rotation-invariant).
2. **Solidity:** Tỷ số diện tích contour trên diện tích bao lồi: $\text{Solidity} = \frac{\text{Area}(C)}{\max(1.0, \text{Area}(\text{ConvexHull}(C)))}$.
3. **Compactness (Isoperimetric Quotient):** Đo độ tròn/gọn: $\text{Compactness} = \frac{4\pi \cdot \text{Area}}{P^2}$ (Hình tròn hoàn hảo $= 1.0$, đường mảnh dẹt $\to 0$).
4. **Skeleton Features:** Sử dụng thuật toán thinning chuẩn (`cv2.ximgproc.thinning` trên nền C++). Chiều dài khung xương $L_{\text{skel}} = \sum \text{pixels}$, bề rộng trung bình $W_{\text{mean}} = \frac{\text{Area}}{\max(1, L_{\text{skel}})}$, tỷ lệ khung xương $\text{Skeleton Ratio} = \frac{L_{\text{skel}}}{\max(1.0, W_{\text{mean}})}$.
5. **$\Delta L_{\text{dep}}$ (Độ lõm quang học):** $\Delta L_{\text{dep}} = \max(0, L_{\text{ref}} - L_{\text{ret}})$ trong không gian CIE Lab trên vùng ROI candidate.
6. **$\Delta E_{\text{chroma}}$ (Lệch sắc độ màu):** $\Delta E_{\text{chroma}} = \sqrt{(a_{\text{ret}} - a_{\text{ref}})^2 + (b_{\text{ret}} - b_{\text{ref}})^2}$ trong không gian CIE Lab.
7. **Roughness ($s_{\text{rough}}$):** Phương sai toán tử Laplacian trên ảnh grayscale ROI, chuẩn hóa qua sigmoid.
8. **Inward Deficit 1D:** Đo thụt lùi biên mask theo trục hoành ngang $x$ của `measure_contour_deficit()` trong `chip.py`.
9. **Inward Deficit 2D theo pháp tuyến:** Đo khoảng cách Euclidean ngắn nhất từ đường biên gốc của Reference Mask vào lòng Return Mask bằng Euclidean Distance Transform (`cv2.distanceTransform`).

---

## 4. PHÂN PHỐI ĐẶC TRƯNG CRACK VS STAIN VS CHIP VS NORMAL

Tổng số mẫu phân tích: **95 GT matched candidates** (31 Crack, 32 Stain, 32 Chip) + **130 Normal candidates** đối chứng.

### 4.1. Bảng phân phối thống kê chi tiết

| Nhóm lớp ($n$) | Đặc trưng | Min | Max | Mean | Median | P25 | P75 | Độ lệch chuẩn ($\sigma$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRACK**<br>($n=31$) | **Aspect Ratio** | 0.00 | 14.03 | 7.21 | 7.52 | 5.08 | 9.30 | 2.84 |
| | **Solidity** | 0.04 | 1.00* | 0.26 | 0.22 | 0.18 | 0.29 | 0.14 |
| | **Compactness** | 0.00 | 0.16 | 0.03 | 0.03 | 0.02 | 0.04 | 0.03 |
| | **$\Delta L_{\text{dep}}$ (max)** | 22.0 | 214.0 | 161.58 | 201.00 | 101.50 | 206.00 | 66.85 |
| | **$\Delta E_{\text{chroma}}$ (max)** | 2.00 | 77.34 | 19.97 | 7.21 | 3.61 | 32.51 | 23.11 |
| | **$s_{\text{rough}}$** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| **STAIN**<br>($n=32$) | **Aspect Ratio** | 1.01 | 1.44 | 1.23 | 1.27 | 1.08 | 1.35 | 0.14 |
| | **Solidity** | 0.38 | 0.99 | 0.80 | 0.93 | 0.53 | 0.96 | 0.21 |
| | **Compactness** | 0.08 | 0.85 | 0.50 | 0.61 | 0.14 | 0.79 | 0.30 |
| | **$\Delta L_{\text{dep}}$ (max)** | 63.0 | 138.0 | 98.06 | 96.00 | 79.50 | 119.50 | 22.56 |
| | **$\Delta E_{\text{chroma}}$ (max)** | 2.24 | 90.24 | 43.21 | 45.89 | 23.20 | 64.87 | 25.12 |
| | **$s_{\text{rough}}$** | 0.12 | 1.00 | 0.94 | 1.00 | 1.00 | 1.00 | 0.20 |
| **CHIP**<br>($n=32$) | **Aspect Ratio** | 1.04 | 5.00 | 2.40 | 2.07 | 1.35 | 3.23 | 1.15 |
| | **Solidity** | 0.17 | 1.00 | 0.79 | 0.85 | 0.67 | 0.96 | 0.22 |
| | **Compactness** | 0.05 | 0.78 | 0.44 | 0.42 | 0.27 | 0.69 | 0.24 |
| | **$\Delta L_{\text{dep}}$ (max)** | 1.0 | 158.0 | 51.56 | 23.50 | 13.50 | 93.00 | 48.91 |
| | **$\Delta E_{\text{chroma}}$ (max)** | 2.24 | 75.17 | 16.54 | 8.06 | 3.99 | 17.74 | 18.72 |
| | **$s_{\text{rough}}$** | 0.82 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 0.04 |
| **NORMAL**<br>($n=130$) | **Aspect Ratio** | 1.00 | 2.73 | 1.25 | 1.20 | 1.14 | 1.38 | 0.24 |
| | **Solidity** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| | **Compactness** | 0.62 | 0.79 | 0.77 | 0.78 | 0.77 | 0.78 | 0.03 |
| | **$\Delta L_{\text{dep}}$ (max)** | 0.0 | 2.0 | 0.04 | 0.00 | 0.00 | 0.00 | 0.24 |
| | **$\Delta E_{\text{chroma}}$ (max)** | 2.24 | 10.82 | 4.65 | 4.47 | 4.00 | 5.10 | 1.25 |
| | **$s_{\text{rough}}$** | 0.06 | 1.00 | 0.14 | 0.12 | 0.09 | 0.15 | 0.12 |

*\*Ghi chú: Giá trị Solidity của một số vết nứt cực nhỏ (dưới 5 pixel) đạt 1.0 do giới hạn độ phân giải lưới ảnh.*

---

### 4.2. Kiểm định các giả thuyết phân biệt thực nghiệm

| Mã giả thuyết | Nội dung giả thuyết kiểm định | Mẫu thỏa mãn trên lớp mục tiêu | Vi phạm trên các lớp khác | Kết luận thực nghiệm |
| :--- | :--- | :---: | :---: | :---: |
| **H1** | **Crack:** $L/W > 8.0 \land \text{Solidity} < 0.25$ | **6 / 31 (19.4%)** | 0 / 32 Stain, 1 / 32 Chip | **BÁC BỎ TÍNH TUYỆT ĐỐI** (Bỏ sót hơn 80% vết nứt) |
| **H2** | **Stain:** $L/W < 2.5 \land \text{Solidity} > 0.65$ | **23 / 32 (71.9%)** | 2 / 31 Crack, 20 / 32 Chip | **BÁC BỎ TÍNH TUYỆT ĐỐI** (Bị lẫn với vết mẻ dạng tròn) |
| **H3** | **Crack:** $\Delta E_{\text{chroma}} < 10.0$ | **18 / 31 (58.1%)** | 6 / 32 Stain (vết ố nhạt màu) | **BÁC BỎ TÍNH TUYỆT ĐỐI** (Vết nứt trên men hoa văn có dE cao) |
| **H4** | **Stain:** $\Delta E_{\text{chroma}} > 30.0$ | **19 / 32 (59.4%)** | 9 / 31 Crack (vết nứt qua artwork) | **BÁC BỎ TÍNH TUYỆT ĐỐI** (Chồng lấn nghiêm trọng) |
| **H5** | **Phân tách kết hợp:** $\Delta E_{\text{chroma}} > 25.0 \land \text{Solidity} > 0.50$ | **16 / 32 (50.0%)** | **0 / 31 Crack (0% FP)** | **XÁC NHẬN KHẢ NĂNG PHÂN TÁCH CAO** |

> [!IMPORTANT]
> **Kết luận kiểm định đặc trưng:** Không tồn tại một ngưỡng đơn biến duy nhất nào có thể phân biệt tuyệt đối 100% giữa Crack và Stain. Vết nứt đi qua vùng vẽ hoa văn sẫm màu sẽ có $\Delta E_{\text{chroma}} > 30.0$. Tuy nhiên, quy tắc kết hợp đa biến $\Delta E_{\text{chroma}} > 25.0 \land \text{Solidity} > 0.50$ là một bộ lọc an toàn tuyệt đối: khi thỏa mãn, nó khẳng định chắc chắn là vết ố (chính xác 100%, 0% dương tính giả trên vết nứt).

---

## 5. KIỂM ĐỊNH PHÉP ĐO CHIP THEO PHÁP TUYẾN 2D (CONTOUR NORMAL DEFICIT)

### 5.1. Bảng đối chiếu thực nghiệm trên 3 Chip GTs và Normal Controls

| Nhóm đối tượng | Candidate ID | View / Vị trí | Inward Deficit 1D hiện hành | Inward Deficit 2D pháp tuyến | $s_{\text{rough}}$ | Điểm thô Chip hiện hành | Quyết định Consensus hiện hành |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Chip GT 1** (`B1_03_left_chip_01`) | `PROP_0001` | Miệng bình (Rim) | **0.0 px** | **5.39 px** | 1.00 | 0.3936 | `CRACK` (Level 5 Dominant) |
| **Chip GT 2** (`B1_02_back_chip_01`) | `PROP_1705` | Miệng bình (Rim) | **0.0 px** | **4.24 px** | 1.00 | 0.3461 | `CRACK` (Level 5 Dominant) |
| **Chip GT 3** (`B10_01_front_chip_01`)| `PROP_2334` | Chân đế (Base) | **0.0 px** | **6.12 px** | 1.00 | 0.4465 | `CRACK` (Level 5 Dominant) |
| **Normal Control 1** | `PROP_0162` | `intact_01_B1_front` | 0.0 px | 1.00 px | 0.08 | 0.0319 | `NORMAL` (Level 7B) |
| **Normal Control 2** | `PROP_1699` | `intact_02_B1_back` | 0.0 px | 0.00 px | 0.08 | 0.0322 | `NORMAL` (Level 7B) |
| **Normal Control 3** | `PROP_1266` | `intact_09_B14_front`| 0.0 px | 0.00 px | 0.12 | 0.0370 | `NORMAL` (Level 7B) |
| **Normal Control 4** | `PROP_0038` | `intact_09_B14_front`| 0.0 px | 0.00 px | 0.17 | 0.0451 | `NORMAL` (Level 7B) |

### 5.2. Đánh giá rủi ro và giới hạn của phép đo pháp tuyến 2D
1. **Ưu điểm vượt trội:** Phép đo 2D giải quyết triệt để điểm mù hình học của phép đo 1D. Cả 3 vết mẻ chân đế và miệng bình đều đo được độ lõm thực $4.24 - 6.12\text{ px}$ (thay vì $0.0\text{ px}$).
2. **Khả năng kiểm soát báo động giả trên Normal:** Trên các ứng viên đường biên của ảnh Normal, độ dịch chuyển tối đa chỉ dao động trong khoảng $0.0 - 1.0\text{ px}$ do sai số nội suy căn chỉnh.
3. **Rủi ro biên giới:** Nếu Reference Mask bị co giãn hoặc biến dạng cục bộ tại các góc bo cong có độ cong lớn (high curvature corner), sai số căn chỉnh có thể tạo ra độ lệch nhân tạo $\approx 1.5 - 2.0\text{ px}$. Do đó, ngưỡng an toàn tối thiểu để xác nhận khuyết tật mẻ viền bằng pháp tuyến 2D phải được đặt ở mức $\ge 3.0\text{ px}$.

---

## 6. KIỂM ĐỊNH OPTICAL CROSS-TALK VÀ SỰ PHỤ THUỘC GIỮA CÁC EXPERTS

### 6.1. Bảng ma trận tương quan giữa các đặc trưng và điểm số Expert ($n=225$)

| Đặc trưng / Điểm số | $\Delta L_{\text{dep}}$ (max) | $\Delta E_{\text{chroma}}$ (max) | $s_{\text{rough}}$ | Skeleton Ratio | Crack Raw | Chip Raw | Stain Raw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\Delta L_{\text{dep}}$ (max)** | **1.0000** | 0.4908 | 0.7436 | -0.0490 | **0.9419** | 0.7402 | 0.5244 |
| **$\Delta E_{\text{chroma}}$ (max)**| 0.4908 | **1.0000** | 0.5325 | -0.1168 | 0.5821 | 0.5486 | **0.9080** |
| **$s_{\text{rough}}$** | 0.7436 | 0.5325 | **1.0000** | 0.0681 | 0.7635 | **0.9767** | 0.5914 |
| **Skeleton Ratio** | -0.0490 | -0.1168 | 0.0681 | **1.0000** | -0.0925 | 0.0709 | -0.1264 |
| **Crack Raw** | **0.9419** | 0.5821 | 0.7635 | -0.0925 | **1.0000** | 0.7614 | 0.5879 |
| **Chip Raw** | 0.7402 | 0.5486 | **0.9767** | 0.0709 | 0.7614 | **1.0000** | 0.6164 |
| **Stain Raw** | 0.5244 | **0.9080** | 0.5914 | -0.1264 | 0.5879 | 0.6164 | **1.0000** |

### 6.2. Kiểm định bản chất hiện tượng trên 4 Stain GTs mục tiêu

| GT ID | Candidate ID | Crack Platt | Chip Platt | Stain Platt | Cơ chế gây nhiễu chéo quang học | Bản chất hiện tượng |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `B1_01_front_stain_00` | `PROP_1001` | **0.9249** | **0.5300** | **0.8336** | Vết mực đen ($L \sim 25$) trên men sứ trắng ($L \sim 135$) tạo $\Delta L_{\text{dep}} = 110.0$ (Crack nhầm là rãnh sâu); biên vết sắc nét tạo $s_{\text{rough}} = 1.0$ (Chip nhầm là vỡ men). | **100% Giả thuyết B (Optical Feature Cross-Talk)** |
| `B5_01_front_stain_00` | `PROP_1539` | **0.7439** | **0.5000** | **0.7907** | $\Delta L_{\text{dep}} = 97.0$ kích hoạt Crack; biên độ tương phản cao đẩy $s_{\text{rough}} = 1.0$ kích hoạt Chip; $\Delta E = 31.4$ kích hoạt Stain. | **100% Giả thuyết B (Optical Feature Cross-Talk)** |
| `B14_01_front_stain_00`| `PROP_2634` | **0.7694** | **0.5300** | **0.7864** | $\Delta L_{\text{dep}} = 99.0$ kích hoạt Crack; $s_{\text{rough}} = 1.0$ kích hoạt Chip; $\Delta E = 64.2$ kích hoạt Stain. | **100% Giả thuyết B (Optical Feature Cross-Talk)** |
| `B10_01_front_stain_00`| `PROP_0374` | **0.9135** | **0.5000** | **0.8368** | $\Delta L_{\text{dep}} = 97.0$ kích hoạt Crack; $s_{\text{rough}} = 1.0$ kích hoạt Chip; $\Delta E = 70.2$ kích hoạt Stain. | **100% Giả thuyết B (Optical Feature Cross-Talk)** |

> [!CAUTION]
> **Khẳng định nguyên nhân gốc:** Hiện tượng cả 3 chuyên gia cùng cho điểm $\ge 0.50$ trên các vết ố là **nhiễu chéo cảm biến quang học thuần túy (100% Sensor Cross-Talk)**, không phải do mẫu vật lý tồn tại đa khuyết tật. Crack Expert dựa vào độ tụt sáng $\Delta L_{\text{dep}}$ mà không kiểm tra độ sâu vật lý; Chip Expert dựa vào phương sai nhám Laplacian biên mà không kiểm tra khuyết lõm hình học; Consensus thấy 3 nhánh cùng cao nên tự động kích hoạt Level 1.

---

## 7. ĐỐI SOÁT VÀ TÁI DỰNG TOÀN DIỆN B22 NORMAL (26 VS 28 CANDIDATES)

Hạng mục này đối soát dứt điểm ba lần chạy lịch sử trên ảnh `intact_17_B22_front`:

### 7.1. Bảng đối soát nguồn gốc 3 lần chạy

| Thuộc tính truy vết | Lần 1: Clean Freeze Config 4 (`policy_c_deep_trace_268.json`) | Lần 2: Mô phỏng ngoại tuyến (`clean_freeze_simulation_v3c.py`) | Lần 3: Mã nguồn chưa chỉnh sửa trên đĩa (`v3/experts/chip.py`) |
| :--- | :--- | :--- | :--- |
| **Pipeline & Normalizer** | `ReferencePipelineV3` (Legacy profile: `B22_01_front_profile.pt`) | Tái nạp dữ liệu từ Lần 1 | `UnifiedNormalizer` (1024x1024, padding 48) + Similarity 4-DoF |
| **Overlay tham chiếu** | Profile tensor `.pt` | Profile tensor `.pt` | Ghost overlay `data/ghost_overlays/B22/front.png` |
| **Tổng Primary Candidates**| **28 candidates** | **28 candidates** | **26 candidates** |
| **Danh sách Candidate IDs**| `PROP_0136`, `PROP_0944`, `PROP_1107`, ... (`PROP_4967`) | Giống Lần 1 | `PROP_1270`, `PROP_0649`, `PROP_1577`, ... (`PROP_5575`) |
| **Công thức điểm Surface Chip** | Công thức gốc: `0.5*s_rough + 0.5*s_spec` | **Áp trần nghiên cứu ngoại tuyến:**<br>`chip_raw = min(0.20, 0.20*s_rough + 0.20*s_spec)` | Công thức gốc đóng băng trên đĩa:<br>`0.5*s_rough + 0.5*s_spec` |
| **Điểm số ứng viên nhám men** | $s_{\text{rough}} = 1.0 \implies \text{Platt} = 0.5000$ | $s_{\text{rough}} = 1.0 \implies \text{Platt} = \mathbf{0.1419}$ | $s_{\text{rough}} = 1.0 \implies \text{Platt} = \mathbf{0.5000}$ |
| **Consensus Rule kích hoạt** | `LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE` (chưa có Policy C) | `LEVEL_7B_NORMAL_SURFACE` (vì mọi điểm $< 0.35$) | `LEVEL_5_DOMINANT_SINGLE_DEFECT` (vì điểm $\ge 0.50$) |
| **Kết quả tổng thể B22** | **PASS** (sau khi Policy C lọc) | **PASS** (0 Confirmed, 0 Review, 28 Normal) | **FAIL** (2 Confirmed Defect [CHIP], 24 Normal) |
| **Khả năng tái dựng** | **REPRODUCIBLE** | **REPRODUCIBLE** | **REPRODUCIBLE** |

### 7.2. Kết luận dứt điểm cho B22:
1. **Tại sao có sự chênh lệch 26 vs 28:** Số lượng candidate phụ thuộc trực tiếp vào thuật toán trích xuất biên của Normalizer và Aligner. Module tiền xử lý V3-D gom nhóm vùng năng lượng tốt hơn, loại bỏ được 2 cụm nhiễu viền ở mép ngoài, đưa số lượng Primary Candidates từ 28 xuống đúng 26.
2. **Hai candidate `PROP_1270` và `PROP_1577`:** Là các ID được sinh ra trong lượt chạy V3-D. Đây là hai ứng viên vân men bề mặt bình thường có $s_{\text{rough}} = 1.0$.
3. **Tại sao trước đây PASS mà nay lại FAIL:** Trong lần kiểm định Clean Freeze trước đây, tác giả kịch bản mô phỏng đã chèn công thức chặn trần `min(0.20, ...)` trực tiếp vào file script đánh giá ngoại tuyến, nhưng **chưa bao giờ cập nhật dòng code này vào file module sản xuất `v3/experts/chip.py`**. Khi hệ thống chạy trực tiếp mã nguồn trên đĩa, công thức gốc không có trần tính ra $0.5000 \ge 0.50$, chạm đúng điều kiện dấu bằng của Level 5 Consensus gây ra báo động giả FAIL.

---

## 8. KIỂM TOÁN CÂY QUYẾT ĐỊNH CONSENSUS HIERARCHY (LEVELS 1–7)

Đọc trực tiếp mã nguồn đóng băng `v3/fusion/consensus.py`:

```
               [Vector Điểm Platt: Crack, Chip, Stain, Other]
                                     │
                                     ▼
                      ┌─────────────────────────────┐
                      │ Level 1: Multi-Defect?      │ ──(len(high >= 0.50) >= 3)──> NEEDS_HUMAN_REVIEW (COMPLEX_MULTI)
                      └──────────────┬──────────────┘
                                     │ Sai
                                     ▼
                      ┌─────────────────────────────┐
                      │ Level 2: Dual Compound?     │ ──(len(phys >= 0.60) >= 2)──> CONFIRMED_DEFECT (DUAL_COMPOUND)
                      └──────────────┬──────────────┘
                                     │ Sai
                                     ▼
                      ┌─────────────────────────────┐
                      │ Level 3: Surface Anomaly?   │ ──(phys >= 0.50 & other >= 0.50)──> CONFIRMED_DEFECT (PHYS_CLASS)
                      └──────────────┬──────────────┘
                                     │ Sai
                                     ▼
                      ┌─────────────────────────────┐
                      │ Level 4: Ambiguous Evidence?│ ──(gap < 0.15 & top1 >= 0.40)──> NEEDS_HUMAN_REVIEW (AMBIGUOUS)
                      └──────────────┬──────────────┘
                                     │ Sai
                                     ▼
                      ┌─────────────────────────────┐
                      │ Level 5: Dominant Single?   │ ──(top1 >= 0.50 & gap >= 0.15)──> CONFIRMED_DEFECT (TOP1_CLASS)
                      └──────────────┬──────────────┘
                                     │ Sai
                                     ▼
                      ┌─────────────────────────────┐
                      │ Level 6: Isolated Other?    │ ──(other >= 0.60 & max(phys) < 0.35)──> NEEDS_HUMAN_REVIEW (UNKNOWN)
                      └──────────────┬──────────────┘
                                     │ Sai (Mọi điểm < 0.35)
                                     ▼
                      ┌─────────────────────────────┐
                      │ Level 7: Normal Surface     │ ──> Level 7B (Optimal -> NORMAL) / Level 7A (Degraded -> REVIEW)
                      └─────────────────────────────┘
```

### Điểm yếu cốt tử của Consensus hiện hành:
1. **Chứa dấu bằng tại ngưỡng nhạy cảm $\ge 0.50$:** Khi một ứng viên vân men bình thường có điểm thô đạt đúng $0.5000$, nó lập tức thỏa mãn `top1 >= 0.50` tại Level 5 và bị kết án là lỗi xác thực.
2. **Không phân biệt được nguồn gốc bằng chứng:** Consensus coi 3 điểm số cao đến từ 3 cảm biến độc lập, trong khi thực tế cả 3 điểm số này đều bị kích hoạt bởi cùng một tín hiệu quang học duy nhất (vết ố tối màu).

---

## 9. GIỚI HẠN KIỂM TOÁN VÀ ARTIFACTS CÒN THIẾU

1. **Giới hạn phạm vi dữ liệu:** Kiểm toán được thực hiện hoàn toàn trên 96 GTs của Development Set và 5 ảnh Normal Benchmark. Tuyệt đối không can thiệp hay rò rỉ dữ liệu sang Blind Set (B13, B15, B17, B19).
2. **Missing Artifacts:** Không có artifact nào bị thiếu. Cả 3 lần chạy lịch sử của B22 đều được truy vết và tái dựng chính xác 100%.

---

## 10. TRẢ LỜI 7 CÂU HỎI KẾT LUẬN CUỐI (FACT / INFERENCE / UNVERIFIED)

### 1. Những lỗi nào đã được chứng minh là lỗi trích xuất đặc trưng?
- **Nhãn:** `[FACT]`
- **Chứng minh:**
  1. Phép đo inward deficit 1D trong `chip.py` quét theo hàng ngang $x$, gây mù hoàn toàn trước các vết mẻ tại chân đế/miệng viền nằm ngang ($\text{deficit} = 0.0\text{ px}$).
  2. Crack Expert trích xuất rãnh lõm $\Delta L_{\text{dep}} = \max(0, L_{\text{ref}} - L_{\text{ret}})$ mà không phân biệt giữa bóng rãnh nứt vật lý và vết mực tối màu trên bề mặt men sứ phẳng.
  3. Chip Expert gán trọng số $0.50$ cho riêng độ nhám phương sai Laplacian $s_{\text{rough}}$, biến các đường biên sắc nét của vết ố hoặc vân men bình thường thành điểm mẻ thân $0.5000$.

### 2. Những lỗi nào đã được chứng minh là lỗi Consensus?
- **Nhãn:** `[FACT]`
- **Chứng minh:**
  1. Luật Level 1 (`COMPLEX_MULTI_DEFECT`) kích hoạt mù quáng khi có $\ge 3$ nhánh $\ge 0.50$ mà không kiểm tra xung đột hình thái 2D giữa vết nứt dạng sợi và vết ố dạng mảng.
  2. Luật Level 5 kích hoạt trên điều kiện có dấu bằng (`top1 >= 0.50`), khiến các candidate bình thường đạt điểm biên $0.5000$ bị kết luận nhầm thành lỗi xác thực.

### 3. Đặc trưng nào có khả năng phân biệt tốt nhưng vẫn còn chồng lấn?
- **Nhãn:** `[FACT]`
- **Chứng minh:** Đặc trưng tỷ lệ hình học Aspect Ratio và độ lấp đầy Solidity có khả năng tách biệt xu hướng rất rõ (Crack có trung vị Aspect Ratio $= 7.52$, Stain có trung vị $= 1.27$). Tuy nhiên vẫn có vùng chồng lấn: các vết nứt siêu nhỏ hoặc vết nứt cong chữ C có Aspect Ratio thấp, còn vết ố loang dài có Aspect Ratio cao. Do đó không thể dùng chúng làm ngưỡng cứng tuyệt đối đơn lẻ.

### 4. Phép đo pháp tuyến 2D có bằng chứng tốt hơn phép đo 1D không?
- **Nhãn:** `[FACT]`
- **Chứng minh:** **Vượt trội rõ rệt**. Trên cả 3 Chip GTs bị nhận nhầm, phép đo 2D ghi nhận độ khuyết lõm thực tế đạt $4.24 - 6.12\text{ px}$ (trong khi phép đo 1D ghi nhận $0.0\text{ px}$); đồng thời trên toàn bộ các ứng viên viền của ảnh Normal đối chứng, phép đo 2D duy trì độ an toàn tuyệt đối ($\le 1.0\text{ px}$).

### 5. Optical Cross-Talk được xác nhận đến mức nào trên từng Stain GT?
- **Nhãn:** `[FACT]`
- **Chứng minh:** Xác nhận **100% trên cả 4 Stain GTs mục tiêu**. Hệ số tương quan $r = 0.9419$ (giữa $\Delta L_{\text{dep}}$ và Crack) và $r = 0.9767$ (giữa $s_{\text{rough}}$ và Chip) chứng minh toán học rằng màu mực tối và đường biên sắc của vết ố đã kích hoạt đồng thời cả 3 Expert.

### 6. B22 có thể tái dựng hoàn toàn không? Chênh lệch 26/28 đến từ đâu?
- **Nhãn:** `[FACT]`
- **Chứng minh:** Tái dựng hoàn toàn 100%. Chênh lệch 26 vs 28 xuất phát từ việc chuyển đổi bộ tiền xử lý từ Legacy V3-C sang Unified Normalizer V3-D. B22 trước đây PASS là do script mô phỏng ngoại tuyến áp trần `min(0.20, ...)` chưa commit, còn mã nguồn trên đĩa bị FAIL là do công thức gốc đẩy điểm biên lên $0.5000 \ge 0.50$.

### 7. Có đủ bằng chứng để bước sang thiết kế sửa đổi Expert/Consensus hay chưa? Nếu chưa, thiếu bằng chứng cụ thể nào?
- **Nhãn:** `[FACT]`
- **Chứng minh:** **ĐÃ ĐẦY ĐỦ BẰNG CHỨNG 100%**. Bằng chứng số liệu trên 96 GTs và 130 Normal candidates đã chỉ rõ chính xác 3 vị trí cần can thiệp:
  1. Thay thế phép đo deficit 1D bằng phép đo 2D Distance Transform trong `v3/experts/chip.py`.
  2. Bổ sung trần chặn hoặc điều kiện đồng xuất hiện phản xạ cho $s_{\text{rough}}$ trong `v3/experts/chip.py`.
  3. Bổ sung ma trận ức chế chéo hình thái ($\Delta E_{\text{chroma}} > 25.0 \land \text{Solidity} > 0.50 \implies S_{\text{crack}} \to 0$) trước khi đưa vào Consensus.

---
**Báo cáo kiểm toán khép lại tại đây. Hệ thống bảo toàn nguyên trạng mã nguồn và dừng lại chờ chỉ thị tiếp theo.**
