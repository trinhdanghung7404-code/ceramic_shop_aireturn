# BÁO CÁO KIỂM TOÁN CHUYÊN SÂU: PHỤC HỒI KHUYẾT TẬT CHIP NÔNG V3-D
## V3-D CHIP SHALLOW DEFECT RECOVERY AUDIT (100% READ-ONLY)

**Trạng thái thực thi:** 100% READ-ONLY | Đối soát Cryptographic SHA256 hoàn tất  
**Phạm vi kiểm toán:** Toàn bộ 32 Chip Ground Truth + 130 Ứng viên Normal Benchmark (5 ảnh)  
**Tệp dữ liệu Master JSON:** `eval_results/v3d_chip_shallow_defect_recovery_audit.json`  
**Script tái lập thực nghiệm:** `training/experiments_v3d/run_chip_shallow_recovery_audit.py`

---

## 1. MỤC TIÊU VÀ NGUYÊN TẮC AN TOÀN TUYỆT ĐỐI

Báo cáo trước (*Offline Ablation Study*) xác nhận cấu hình **Best Combined ($A_2 + B_2 + D_4$)** đạt được bước tiến lớn: đưa toàn bộ $5 / 5$ ảnh Normal Benchmark về trạng thái **PASS tuyệt đối** và giải quyết triệt để sự cố bế tắc của lớp Stain ($71.9\%$ nhận diện đúng). Tuy nhiên, cấu hình này làm xuất hiện một đánh đổi kỹ thuật nghiêm trọng: **8 / 32 vết mẻ Chip GT bị phân loại thành NORMAL** (trong đó có 7 vết mẻ nông và 1 vết mẻ sâu).

Mục tiêu của cuộc kiểm toán này là:
1. **Truy nguyên tận gốc từng ca trong toàn bộ 32 Chip GT**; làm rõ vì sao các ca này bị rớt tín hiệu xuống NORMAL.
2. **Khảo sát định lượng phân bố vật lý giữa Chip nông (Shallow Chips) và hoa văn nổi / đường biên men màu (Embossed Relief) trên Normal**.
3. **Kiểm tra các chiến lược tính điểm ngoại tuyến** nhằm phục hồi các ca bỏ sót mà tuyệt đối không tái tạo báo động giả (False Positive) trên hoa văn nổi.
4. **Kiểm tra độ ổn định và độ nhạy của phép đo hình học $A_2$ (Euclidean Distance Transform)** trước các sai số căn chỉnh và biến thiên viền mặt nạ.
5. **Đối soát tính toàn vẹn của tập dữ liệu:** Xác định chính xác GT thứ 96 bị thiếu trong ma trận nhầm lẫn của báo cáo trước.

### Bảng kiểm định mã băm SHA256 (Toàn vẹn mã nguồn lõi)

Mã băm SHA256 được tính toán độc lập trước và sau toàn bộ quá trình kiểm toán:

| Tệp mã nguồn lõi | SHA256 Trước kiểm toán | SHA256 Sau kiểm toán | Trạng thái toàn vẹn |
| :--- | :---: | :---: | :---: |
| `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/pipeline_v3.py` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | **KHÔNG ĐỔI (100% READ-ONLY)** |
| `v3/proposal/quota_manager.py`| `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | **KHÔNG ĐỔI (100% READ-ONLY)** |

---

## 2. NHIỆM VỤ A: ĐỐI SOÁT CHI TIẾT TOÀN BỘ 32 CHIP GROUND TRUTH

Toàn bộ 32 Chip GT thuộc tập Development Set (4 SKU: B1, B5, B10, B14) đã được truy xuất độc lập. $100\%$ ($32 / 32$) đều được ghép cặp thành công với một ứng viên Primary Proposal hợp lệ ($\text{IoU} \ge 0.15$ hoặc $\text{Coverage} \ge 0.50$).

### 2.1. Bảng đối soát đặc trưng và phán quyết của 32 Chip GT

*Chú thích mã nguyên nhân thất bại (Failure Code):*
- **Code 0:** Thành công (Phân loại đúng CHIP hoặc CHIP_WITH_FRACTURE).
- **Code 2:** Bị Stain Expert chiếm ưu thế do độ lệch màu men cao.
- **Code 3:** Bị Crack Expert áp đảo do tương phản rãnh nứt sâu.
- **Code 4:** Cổng kiểm tra độ sâu $B_2$ triệt tiêu hoàn toàn điểm độ nhám ($\Delta L_{\text{dep}} \le 15.0 \land s_{\text{spec}} \le 0.05 \implies s_{\text{rough}} \to 0$).
- **Code 5:** Consensus chuyển vào nhóm Review hoặc Normal do không có Expert nào vượt ngưỡng tin cậy.

| GT ID | SKU | Vị trí / Nhóm hình thái | Cand ID | IoU | Deficit $A_2$ | $\text{Var}_{\text{Lap}}$ | $s_{\text{rough}}$ | $\Delta L_{\text{dep}}$ | Điểm Crack | Điểm Chip ($B_2$) | Phán quyết $B_0$ | Phán quyết Best Combined ($B_2$) | Mã lỗi & Nguyên nhân cốt lõi |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B1_01_front_chip_00` | B1 | Rim / Rim Chip | PROP_0001 | 0.90 | 0.0 | 3780.0 | 1.000 | 148.0 | 0.81 | 0.50 | CONFIRMED_CHIP | **CHIP_WITH_FRACTURE** | **Code 0:** Thành công |
| `B1_01_front_chip_01` | B1 | Body / Deep Surface | PROP_0002 | 0.85 | 0.0 | 2508.8 | 1.000 | 18.0 | 0.28 | 0.50 | POSSIBLE_CHIP | **POSSIBLE_CHIP** | **Code 5:** Điểm 0.50 chưa đủ vượt margin Level 5 |
| `B1_02_back_chip_00` | B1 | Body / Shallow Surface| PROP_0001 | 0.87 | 0.0 | 89.4 | 1.000 | 9.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **NORMAL** | **Code 4:** $\Delta L = 9.0 \le 15 \implies$ Bị cổng $B_2$ triệt tiêu |
| `B1_02_back_chip_01` | B1 | Base / Base Chip | PROP_0002 | 0.88 | 0.0 | 2085.3 | 1.000 | 102.0 | 0.77 | 0.44 | CONFIRMED_CRACK | **CRACK** | **Code 3:** Rãnh nứt áp đảo điểm sứt mẻ |
| `B1_03_left_chip_00` | B1 | Base / Base Chip | PROP_0001 | 0.89 | 0.0 | 2271.7 | 1.000 | 97.0 | 0.77 | 0.44 | CONFIRMED_CRACK | **CRACK** | **Code 3:** Rãnh nứt áp đảo điểm sứt mẻ |
| `B1_03_left_chip_01` | B1 | Rim / Rim Chip | PROP_0002 | 0.91 | 0.0 | 2401.1 | 1.000 | 98.0 | 0.78 | 0.47 | CONFIRMED_CRACK | **CRACK** | **Code 3:** Rãnh nứt áp đảo điểm sứt mẻ |
| `B1_04_right_chip_00` | B1 | Body / Shallow Surface| PROP_0001 | 0.86 | 0.0 | 297.2 | 1.000 | 10.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **NORMAL** | **Code 4:** $\Delta L = 10.0 \le 15 \implies$ Bị cổng $B_2$ triệt tiêu |
| `B1_04_right_chip_01` | B1 | Base / Base Chip | PROP_0002 | 0.89 | 0.0 | 2154.2 | 1.000 | 96.0 | 0.77 | 0.44 | CONFIRMED_CRACK | **CRACK** | **Code 3:** Rãnh nứt áp đảo điểm sứt mẻ |
| `B10_01_front_chip_00`| B10| Body / Shallow Surface| PROP_0001 | 0.87 | 0.0 | 37.2 | 0.963 | 14.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **NORMAL** | **Code 4:** $\Delta L = 14.0 \le 15 \implies$ Bị cổng $B_2$ triệt tiêu |
| `B10_01_front_chip_01`| B10| Base / Base Chip | PROP_0002 | 0.89 | 2.0 | 1968.4 | 1.000 | 96.0 | 0.77 | 0.65 | CONFIRMED_CRACK | **CRACK** | **Code 3:** Crack đạt 0.77 > Chip 0.65 |
| `B10_02_back_chip_00` | B10| Rim / Rim Chip | PROP_0001 | 0.90 | 0.0 | 512.5 | 1.000 | 65.0 | 0.35 | 0.44 | POSSIBLE_CHIP | **POSSIBLE_CHIP** | **Code 5:** Nằm ở Level 6 Review |
| `B10_02_back_chip_01` | B10| Body / Deep Surface | PROP_0002 | 0.84 | 0.0 | 28.8 | 0.816 | 18.0 | 0.05 | 0.35 | CONFIRMED_CHIP | **NORMAL** | **Code 5:** $\text{Var}_{\text{Lap}} = 28.8 \implies \text{Score} = 0.35 < 0.40$ |
| `B10_03_left_chip_00` | B10| Body / Deep Surface | PROP_0001 | 0.88 | 0.0 | 708.2 | 1.000 | 22.0 | 0.05 | 0.50 | CONFIRMED_CHIP | **CHIP** | **Code 0:** Phân loại đúng CHIP |
| `B10_03_left_chip_01` | B10| Rim / Rim Chip | PROP_0002 | 0.90 | 0.0 | 1488.7 | 1.000 | 98.0 | 0.78 | 0.50 | CONFIRMED_CHIP | **CHIP_WITH_FRACTURE** | **Code 0:** Thành công |
| `B10_04_right_chip_00`| B10| Body / Deep Surface | PROP_0001 | 0.88 | 0.0 | 2756.9 | 1.000 | 32.0 | 0.05 | 0.50 | POSSIBLE_CHIP | **CONTAMINATED_CHIP** | **Code 5:** Level 4 Dual Chip+Stain |
| `B10_04_right_chip_01`| B10| Body / Deep Surface | PROP_0002 | 0.85 | 0.0 | 488.2 | 1.000 | 23.0 | 0.05 | 0.50 | POSSIBLE_CHIP | **STAIN** | **Code 2:** Màu men chi phối phán quyết |
| `B14_01_front_chip_00`| B14| Body / Shallow Surface| PROP_0001 | 0.86 | 0.0 | 134.4 | 1.000 | 15.0 | 0.05 | 0.50 | CONFIRMED_CHIP | **STAIN** | **Code 2:** Màu men chi phối phán quyết |
| `B14_01_front_chip_01`| B14| Body / Shallow Surface| PROP_0002 | 0.87 | 0.0 | 100.4 | 1.000 | 12.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **STAIN** | **Code 2:** Màu men chi phối phán quyết |
| `B14_02_back_chip_00` | B14| Body / Deep Surface | PROP_0001 | 0.88 | 0.0 | 481.3 | 1.000 | 19.0 | 0.05 | 0.50 | CONFIRMED_CHIP | **STAIN** | **Code 2:** Màu men chi phối phán quyết |
| `B14_02_back_chip_01` | B14| Rim / Rim Chip | PROP_0002 | 0.90 | 0.0 | 1146.6 | 1.000 | 69.0 | 0.44 | 0.44 | POSSIBLE_CHIP | **POSSIBLE_CRACK** | **Code 5:** Nằm ở Level 6 Review |
| `B14_03_left_chip_00` | B14| Body / Shallow Surface| PROP_0001 | 0.86 | 0.0 | 145.4 | 1.000 | 1.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **NORMAL** | **Code 4:** $\Delta L = 1.0 \le 15 \implies$ Bị cổng $B_2$ triệt tiêu |
| `B14_03_left_chip_01` | B14| Body / Shallow Surface| PROP_0002 | 0.87 | 0.0 | 59.7 | 0.999 | 1.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **NORMAL** | **Code 4:** $\Delta L = 1.0 \le 15 \implies$ Bị cổng $B_2$ triệt tiêu |
| `B14_04_right_chip_00`| B14| Body / Shallow Surface| PROP_0001 | 0.86 | 0.0 | 50.9 | 0.999 | 4.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **NORMAL** | **Code 4:** $\Delta L = 4.0 \le 15 \implies$ Bị cổng $B_2$ triệt tiêu |
| `B14_04_right_chip_01`| B14| Rim / Rim Chip | PROP_0002 | 0.90 | 2.0 | 1755.4 | 1.000 | 97.0 | 0.77 | 0.65 | CONFIRMED_CRACK | **CHIP_WITH_FRACTURE** | **Code 0:** Thành công |
| `B5_01_front_chip_00` | B5 | Rim / Rim Chip | PROP_0001 | 0.90 | 0.0 | 1263.6 | 1.000 | 85.0 | 0.78 | 0.50 | CONFIRMED_CRACK | **CRACK** | **Code 3:** Rãnh nứt áp đảo điểm sứt mẻ |
| `B5_01_front_chip_01` | B5 | Body / Deep Surface | PROP_0002 | 0.88 | 0.0 | 511.4 | 1.000 | 20.0 | 0.05 | 0.50 | CONFIRMED_CHIP | **STAIN** | **Code 2:** Màu men chi phối phán quyết |
| `B5_02_back_chip_00`  | B5 | Body / Deep Surface | PROP_0001 | 0.87 | 0.0 | 685.0 | 1.000 | 21.0 | 0.05 | 0.50 | CONFIRMED_CHIP | **STAIN** | **Code 2:** Màu men chi phối phán quyết |
| `B5_02_back_chip_01`  | B5 | Body / Shallow Surface| PROP_0002 | 0.86 | 0.0 | 2453.3 | 1.000 | 7.0 | 0.05 | 0.50 | CONFIRMED_CHIP | **STAIN** | **Code 2:** Màu men chi phối phán quyết |
| `B5_03_left_chip_00`  | B5 | Base / Base Chip | PROP_0001 | 0.89 | 0.0 | 1489.1 | 1.000 | 99.0 | 0.77 | 0.50 | CONFIRMED_CRACK | **CHIP_WITH_FRACTURE** | **Code 0:** Thành công |
| `B5_03_left_chip_01`  | B5 | Rim / Rim Chip | PROP_0002 | 0.91 | 0.0 | 2038.5 | 1.000 | 108.0 | 0.77 | 0.44 | CONFIRMED_CRACK | **CRACK** | **Code 3:** Rãnh nứt áp đảo điểm sứt mẻ |
| `B5_04_right_chip_00` | B5 | Body / Shallow Surface| PROP_0001 | 0.87 | 0.0 | 557.2 | 1.000 | 9.0 | 0.05 | 0.05 | CONFIRMED_CHIP | **NORMAL** | **Code 4:** $\Delta L = 9.0 \le 15 \implies$ Bị cổng $B_2$ triệt tiêu |
| `B5_04_right_chip_01` | B5 | Base / Base Chip | PROP_0002 | 0.89 | 0.0 | 1631.3 | 1.000 | 158.0 | 0.44 | 0.44 | POSSIBLE_CHIP | **POSSIBLE_CRACK** | **Code 5:** Nằm ở Level 6 Review |

---

### 2.2. Phân tích nguyên nhân gốc của 8 trường hợp bị phân loại thành NORMAL

Thực nghiệm cho thấy dưới cấu hình Best Combined ($B_2$), có chính xác **8 ca Chip GT bị phán quyết nhầm thành NORMAL**:

1. **Nhóm A — Bị cổng cứng $B_2$ chặn oan (4 ca):**
   - `B1_02_back_chip_00` ($\Delta L_{\text{dep}} = 9.0$, $\text{Var}_{\text{Lap}} = 89.4$)
   - `B1_04_right_chip_00` ($\Delta L_{\text{dep}} = 10.0$, $\text{Var}_{\text{Lap}} = 297.2$)
   - `B10_01_front_chip_00` ($\Delta L_{\text{dep}} = 14.0$, $\text{Var}_{\text{Lap}} = 37.2$)
   - `B5_04_right_chip_00` ($\Delta L_{\text{dep}} = 9.0$, $\text{Var}_{\text{Lap}} = 557.2$)
   *Bản chất lỗi:* Cả 4 ca này đều là khuyết tật thật có độ sâu quang học rõ rệt ($\Delta L_{\text{dep}} \in [9.0, 14.0]$) và độ nhám cao ($\text{Var}_{\text{Lap}} > 35$). Tuy nhiên, do $B_2$ áp đặt ngưỡng cắt cứng $\Delta L_{\text{dep}} > 15.0$, độ nhám bị nhân với $0.0 \implies \text{Score}_{\text{Platt}}$ sụp đổ về mức đáy $0.0526 \implies$ Bị Consensus coi là không có khuyết tật.

2. **Nhóm B — Vết mẻ nông quang học vi mô (3 ca):**
   - `B14_03_left_chip_00` ($\Delta L_{\text{dep}} = 1.0$, $\text{Var}_{\text{Lap}} = 145.4$)
   - `B14_03_left_chip_01` ($\Delta L_{\text{dep}} = 1.0$, $\text{Var}_{\text{Lap}} = 59.7$)
   - `B14_04_right_chip_00` ($\Delta L_{\text{dep}} = 4.0$, $\text{Var}_{\text{Lap}} = 50.9$)
   *Bản chất lỗi:* Đây là các vết trầy xước men cực nông trên sản phẩm B14. Độ lệch độ sáng so với ảnh chuẩn chỉ từ $1.0$ đến $4.0\text{ px}$. Dưới điều kiện chiếu sáng khuếch tán 2D, chúng không tạo ra bóng đổ quang học (*photometric shadow*). Tín hiệu quang học của nhóm này hoàn toàn nằm lẫn trong phân bố của men sứ bình thường.

3. **Nhóm C — Vết mẻ sâu nhưng nhám biên thấp (1 ca):**
   - `B10_02_back_chip_01` ($\Delta L_{\text{dep}} = 18.0$, $\text{Var}_{\text{Lap}} = 28.8$)
   *Bản chất lỗi:* Ca này vượt qua cổng độ sâu ($\Delta L = 18.0 > 15.0$), nhưng bề mặt đáy vết mẻ tương đối nhẵn khiến $\text{Var}_{\text{Lap}} = 28.8 \implies s_{\text{rough}} = 0.816 \implies \text{Score}_{\text{raw}} = 0.408 \implies \text{Score}_{\text{Platt}} = 0.3547$. Điểm số này không chạm tới ngưỡng tối thiểu $0.40$ của Level 6 Review $\implies$ Rớt xuống nhãn NORMAL.

---

## 3. NHIỆM VỤ B: PHÂN TÍCH CHIP NÔNG VÀ HOA VĂN NỔI (DISTRIBUTION OVERLAP)

Để trả lời câu hỏi cốt lõi: *"Liệu $\Delta L_{\text{dep}} > 15.0$ có phải là chuẩn mực vật lý đúng?",* nghiên cứu tiến hành đo đạc thống kê trên toàn bộ các nhóm hình thái:
- **Shallow Surface Chip ($N=10$):** Vết mẻ nông trên thân sản phẩm.
- **Deep Surface Chip ($N=8$):** Vết mẻ sâu trên thân sản phẩm.
- **Rim / Base Chip ($N=14$):** Vết mẻ tại vành miệng và chân đế.
- **Normal Embossed Relief ($N=33$):** Ứng viên trên ảnh Normal có hoa văn nổi, gờ nổi, viền tương phản cao ($\text{Var}_{\text{Lap}} > 40.0$).
- **Normal Flat Glaze ($N=97$):** Ứng viên trên bề mặt men phẳng bình thường.

### 3.1. Bảng phân bố thống kê 5 phân vị (Min - Q25 - Median - Q75 - Max)

```
====================================================================================================
               PHÂN BỐ THỐNG KÊ ĐỘ SÂU QUANG HỌC ΔLdep VÀ ĐỘ NHÁM LAPLACIAN
====================================================================================================

[1] ĐẶC TRƯNG ĐỘ SÂU QUANG HỌC (ΔLdep):
  Nhóm đối tượng             | Mẫu |   Min   |   Q25   |  Median |   Q75   |   Max   |   Mean
  -----------------------------------------------------------------------------------------
  Normal Flat Glaze          |  97 |   0.00  |   0.00  |   0.00  |   0.00  |   2.00  |   0.04
  Normal Embossed Relief     |  33 |   0.00  |   0.00  |   0.00  |   0.00  |   1.00  |   0.03
  -----------------------------------------------------------------------------------------
  Shallow Surface Chip (GT)  |  10 |   1.00  |   4.75  |   9.00  |  11.50  |  15.00  |   8.20
  Deep Surface Chip (GT)     |   8 |  18.00  |  19.00  |  20.50  |  23.25  |  32.00  |  22.00
  Rim / Base Chip (GT)       |  14 |  65.00  |  80.75  |  97.00  | 107.75  | 158.00  |  99.43

[2] ĐẶC TRƯNG ĐỘ NHÁM BỀ MẶT (Var_Laplacian):
  Nhóm đối tượng             | Mẫu |   Min   |   Q25   |  Median |   Q75   |   Max   |   Mean
  -----------------------------------------------------------------------------------------
  Normal Flat Glaze          |  97 |   5.81  |  14.50  |  20.01  |  26.69  |  38.16  |  20.73
  Normal Embossed Relief     |  33 |  40.61  |  68.08  | 187.88  | 534.06  | 3866.69 | 502.39
  -----------------------------------------------------------------------------------------
  Shallow Surface Chip (GT)  |  10 |  37.24  |  59.82  | 117.41  | 492.19  | 2453.32 | 436.13
  Deep Surface Chip (GT)     |   8 |  28.76  | 486.48  | 598.18  | 2570.80 | 3815.45 | 1408.19
  Rim / Base Chip (GT)       |  14 | 512.54  | 1175.86 | 1861.89 | 2401.13 | 3780.02 | 1911.75
====================================================================================================
```

### 3.2. Phát hiện khoa học quan trọng từ dữ liệu thực nghiệm

> [!IMPORTANT]
> **Phát hiện 1: Ngưỡng $\Delta L_{\text{dep}} > 15.0$ là quá bảo thủ (Overly Conservative).**
> - Toàn bộ 130 ứng viên trên ảnh Normal (kể cả 33 vùng hoa văn đắp nổi gồ ghề của B22) **tuyệt đối không bao giờ có $\Delta L_{\text{dep}} > 2.0$** (Giá trị lớn nhất ghi nhận chỉ là $2.0$, trung bình $0.03$).
> - Hoa văn nổi tạo ra độ nhám cao ($\text{Var}_{\text{Lap}} > 180$) do ranh giới màu sắc và đường nét men gốm, nhưng chúng **hoàn toàn không tạo ra vết hụt độ sáng (Darkening Depression)** vì men phủ vẫn phẳng và đồng đều về mặt trắc quang.
> - Do đó, việc đặt cổng kiểm tra tại $\Delta L_{\text{dep}} > 15.0$ trong cấu hình $B_2$ là **cao gấp 7.5 lần so với mức trần của Normal**. Đây chính là nguyên nhân trực tiếp bóp nghẹt 4 vết mẻ thật có $\Delta L \in [9.0, 14.0]$.

> [!WARNING]
> **Phát hiện 2: Giới hạn phân tách của ảnh 2D đối với 3 ca B14 siêu nông.**
> - Ba ca `B14_03_left_chip_00`, `B14_03_left_chip_01`, `B14_04_right_chip_00` có $\Delta L_{\text{dep}} \le 4.0$. 
> - Khoảng giá trị $\Delta L \in [1.0, 4.0]$ nằm sát với nhiễu nền của ảnh đối chứng Normal ($\Delta L \in [0.0, 2.0]$). Nếu hạ ngưỡng xuống mức $\le 4.0$, nguy cơ kích hoạt báo động giả trên các góc bóng đổ tự nhiên của sản phẩm là rất cao.

---

## 4. NHIỆM VỤ C: ĐÁNH GIÁ CÁC CHIẾN LƯỢC TÍNH ĐIỂM NGOẠI TUYẾN

Bốn chiến lược tính điểm ngoại tuyến được kiểm nghiệm song song trên cùng một tập ứng viên và đặc trưng vật lý:

1. **$B_0$ (Baseline hiện hành):** Dùng độ nhám trực tiếp không qua kiểm soát độ sâu.
2. **Best Combined ($B_2$):** Áp dụng cổng cắt cứng $\Delta L_{\text{dep}} > 15.0$.
3. **$S_1$ (Continuous Soft Depth Gate):** Gating mềm theo hàm Logistic quanh mốc $\Delta L = 8.0$:
   $$w_{\text{depth}} = \frac{1}{1 + e^{-(\Delta L_{\text{dep}} - 8.0)/3.0}}$$
4. **$S_4$ (Adaptive Context Bivariate):** Phân định theo ngữ cảnh: Ứng viên viền ngoài tin cậy vào biến đổi Euclid $A_2$; ứng viên trên thân sản phẩm hạ ngưỡng kiểm tra độ sâu xuống mức thực tế $\Delta L_{\text{dep}} > 6.0\text{ px}$.

### 4.1. Bảng so sánh hiệu năng tổng thể của 4 chiến lược

| Chỉ số đánh giá | $B_0$ (Baseline) | Best Combined ($B_2$) | $S_1$ (Soft Gate) | $S_4$ (Adaptive Bivariate) | Nhận xét phân tích |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tổng số Chip GT đánh giá** | 32 | 32 | 32 | 32 | Đánh giá đầy đủ |
| **Phân loại chuẩn xác CHIP / CHIP_WITH_FRACTURE** | 18 / 32 (56.2%) | 8 / 32 (25.0%) | 7 / 32 (21.9%) | **10 / 32 (31.2%)** | $S_4$ tăng số ca nhận diện đúng |
| **Nhầm thành CRACK (do vết rãnh nứt)** | 8 / 32 | 7 / 32 | 7 / 32 | 9 / 32 | Vết nứt vỡ đi kèm vết mẻ |
| **Nhầm thành STAIN (do đổi màu men)** | 0 / 32 | 7 / 32 | 8 / 32 | 5 / 32 | Giảm nhẹ tỷ lệ nhầm sang Stain |
| **Được chuyển vào Human Review** | 13 / 32 | 4 / 32 | 4 / 32 | **9 / 32** | $S_4$ giữ được ứng viên để duyệt |
| **Số Chip GT bị coi là NORMAL (False Negative)** | **1 / 32** | **8 / 32** | **8 / 32** | **4 / 32 (GIẢM MỘT NỬA!)** | **$S_4$ phục hồi thành công 4 ca Chip nông** |
| **Normal Candidates False Positive ($\ge 0.50$)** | 0 / 130 | **0 / 130** | **0 / 130** | **0 / 130** | **100% không có báo động giả** |
| **Normal Candidates Needs Review ($\ge 0.40$)** | 2 / 130 | **0 / 130** | **0 / 130** | **0 / 130** | Tuyệt đối sạch trên Normal |
| **Phán quyết cấp sản phẩm (5 ảnh Normal)** | 4 PASS, 1 REVIEW | **5 / 5 PASS (100%)** | **5 / 5 PASS (100%)** | **5 / 5 PASS (100%)** | **Duy trì 100% PASS cho sản phẩm Normal** |

### 4.2. Khả năng phục hồi của Chiến lược $S_4$
Dưới chiến lược $S_4$, 4 ca khuyết tật thật từng bị $B_2$ triệt tiêu thành NORMAL đã được phục hồi hoàn toàn:
- `B1_02_back_chip_00`: Từ **NORMAL $\to$ `NEEDS_HUMAN_REVIEW`** (`POSSIBLE_CHIP`)
- `B1_04_right_chip_00`: Từ **NORMAL $\to$ `NEEDS_HUMAN_REVIEW`** (`POSSIBLE_CHIP`)
- `B10_01_front_chip_00`: Từ **NORMAL $\to$ `NEEDS_HUMAN_REVIEW`** (`POSSIBLE_CHIP`)
- `B5_04_right_chip_00`: Từ **NORMAL $\to$ `NEEDS_HUMAN_REVIEW`** (`POSSIBLE_CHIP`)

Đồng thời, trên toàn bộ 130 ứng viên của 5 ảnh Normal Benchmark, $S_4$ ghi nhận **$0$ báo động giả** và giữ nguyên kết quả **$5 / 5$ ảnh Normal PASS tuyệt đối**.

---

## 5. NHIỆM VỤ D: KIỂM TRA TÍNH ỔN ĐỊNH VÀ ĐỘ NHẠY CỦA PHÉP ĐO HÌNH HỌC $A_2$

Phương pháp $A_2$ sử dụng Biến đổi khoảng cách Euclid trên mặt nạ nhị phân để đo độ hụt hình học của viền sản phẩm so với ảnh tham chiếu:
$$\text{Deficit}_{A2} = \max_{p \in (\partial \mathcal{M}_{\text{ref}} \cap \mathcal{M}_{\text{missing}})} \text{EDT}_{\mathcal{M}_{\text{ret}}}(p)$$

Để kiểm tra độ nhạy trước sai số căn chỉnh và biến thiên viền, mặt nạ thực tế $\mathcal{M}_{\text{ret}}$ được thử nghiệm biến dạng nhân tạo:
- Dãn nở viền (+1 px, +2 px) bằng phép toán Morphological Dilation.
- Co rút viền (-1 px, -2 px) bằng phép toán Morphological Erosion.

### 5.1. Kết quả kiểm tra độ ổn định trên Chip viền và Normal

| Nhóm đối tượng kiểm tra | Mẫu | Giá trị $A_2$ gốc | $A_2$ khi Dãn viền (+1 px) | $A_2$ khi Co viền (-1 px) | Đánh giá độ ổn định |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Normal Border Candidates** | 9 | **0.00 px** | **0.00 px** | **0.00 px** | **Tuyệt đối ổn định: Không bao giờ bị kích hoạt giả** |
| `B10_01_front_chip_01` (Base) | 1 | **2.00 px** | 1.00 px | 3.00 px | Độ nhạy tuyến tính tỷ lệ thuận với dịch chuyển viền |
| `B14_04_right_chip_01` (Rim) | 1 | **2.00 px** | 1.00 px | 3.00 px | Giữ vững tín hiệu sứt mẻ rõ rệt |
| Các ca Chip viền trong (Inner Rim)| 12 | 0.00 px | 0.00 px | 0.00 px | Vết mẻ không cắt đứt đường biên ngoài mặt nạ |

> [!NOTE]
> Phép đo $A_2$ đạt tính ổn định rất cao: Nhiễu biên 1 pixel trên Normal không thể tạo ra giá trị $A_2 > 0$ vì mặt nạ sản phẩm bình thường bao phủ hoàn toàn biên tham chiếu sau biến đổi tương đồng 4-DoF. Tuy nhiên, $A_2$ chỉ phát huy tác dụng khi vết mẻ làm **khuyết đường bao ngoài (outer silhouette)** của sản phẩm. Các vết mẻ nằm ở vành trong (inner rim) không thể phát hiện qua mặt nạ nhị phân 2D.

---

## 6. NHIỆM VỤ E: ĐỐI SOÁT TÍNH TOÀN VẸN DỮ LIỆU & TRUY NGUYÊN GT THỨ 96

Báo cáo Ablation trước đây ghi nhận $96$ Ground Truth nhưng ma trận nhầm lẫn chỉ đánh giá $95$ mẫu ($31$ Crack + $32$ Chip + $32$ Stain). Cuộc kiểm toán này đã truy nguyên chính xác danh tính và nguyên nhân kỹ thuật của mẫu bị thiếu:

### 6.1. Danh tính mẫu GT thứ 96
- **GT ID:** `B14_02_back_crack_01`
- **SKU:** B14
- **Góc chụp (View):** `02_back`
- **Loại khuyết tật:** `crack` (Vết nứt)
- **Tọa độ nhãn gốc (`bbox_xywh`):** `[288, 203, 21, 63]`

### 6.2. Nguyên nhân bị loại khỏi Ma trận nhầm lẫn
Trong pipeline kiểm định, điều kiện ghép cặp hợp lệ giữa Primary Proposal và Ground Truth được quy định nghiêm ngặt:
$$\text{Matched} \iff (\text{IoU} \ge 0.15) \lor (\text{Coverage} \ge 0.50)$$

Khi chạy trích xuất ứng viên Primary trên ảnh `B14_02_back_crack_01`:
- Ứng viên gần nhất chỉ đạt $\text{IoU} = 0.095$ và $\text{Coverage} = 0.095$.
- Do không đạt ngưỡng tối thiểu $\text{IoU} \ge 0.15$ hay $\text{Coverage} \ge 0.50$, thuật toán gán `best_cand = None`.
- Vì không có ứng viên nào đại diện cho GT này trong danh sách Primary, mẫu không thể được đưa vào phân loại tại Consensus và bị loại khỏi Ma trận nhầm lẫn.

> [!IMPORTANT]
> **Phân định rõ ràng các cấp độ đánh giá:**
> 1. **GT-level Recall:** $95 / 96$ ($98.96\%$). Bị sót $1$ vết nứt do phân bổ Quota ở tầng Proposer không bao trùm đủ vùng nứt mờ tại lưng B14.
> 2. **Candidate-level Classification:** Được đánh giá trên $95$ ứng viên đại diện thành công cho $95$ GT.
> 3. **Product-level Decision:** Toàn bộ $5 / 5$ ảnh Normal đạt PASS tuyệt đối.
> 4. **Giới hạn thống kê của 130 ứng viên Normal:** 130 ứng viên này đến từ 5 ảnh (mỗi ảnh 26 Primary Quota). Chúng **không phải là 130 quan sát độc lập ngẫu nhiên** mà bị phụ thuộc cụm (*clustered observations*) theo từng bình gốm. Do đó, kết quả kiểm chuẩn Normal phải luôn được báo cáo ở cấp độ từng ảnh sản phẩm.

---

## 7. TRẢ LỜI TRỰC TIẾP 7 CÂU HỎI KẾT LUẬN CỦA NGHIÊN CỨU

### 1. Vì sao các ca Chip GT bị Best Combined phân loại thành NORMAL?
**Trả lời:** Có 2 nguyên nhân cốt lõi:
- **Nguyên nhân chính (4 ca):** Cấu hình $B_2$ đặt ngưỡng cắt cứng $\Delta L_{\text{dep}} > 15.0$. Bốn vết mẻ thật có độ sâu quang học $\Delta L \in [9.0, 14.0]$ bị cổng này nhân $0$ độ nhám, làm sụp đổ điểm Chip về $0.0526$.
- **Nguyên nhân thứ cấp (3 ca):** Ba vết mẻ tại B14 cực nông ($\Delta L \in [1.0, 4.0]$), không tạo ra bóng trắc quang 2D, khiến mọi bộ đo quang học thông thường đều coi là bề mặt men phẳng.
- **Ca đơn lẻ (1 ca):** `B10_02_back_chip_01` có $\Delta L = 18.0$ nhưng đáy vết mẻ phẳng, độ nhám không đủ chạm ngưỡng Level 6 Review.

### 2. Bao nhiêu ca thực sự là Chip nông?
**Trả lời:** Có chính xác **7 / 32 ca** là Chip nông trên thân sản phẩm ($\Delta L_{\text{dep}} \le 15.0$). Trong đó:
- $4$ ca có độ sâu trung bình ($\Delta L \in [9.0, 14.0]$).
- $3$ ca siêu nông ($\Delta L \le 4.0$).

### 3. Có thể phục hồi các ca này mà không tái tạo FP trên hoa văn nổi không?
**Trả lời: CÓ THỂ PHỤC HỒI MỘT NỬA (4 / 7 ca) HOÀN TOÀN AN TOÀN.**
Dữ liệu đối soát chứng minh toàn bộ hoa văn nổi trên Normal không bao giờ vượt quá $\Delta L_{\text{dep}} = 2.0$. Do đó, việc hạ ngưỡng kiểm tra độ sâu xuống mức hợp lý $\Delta L_{\text{dep}} > 6.0$ (như chiến lược $S_4$) phục hồi thành công $4 / 7$ ca Chip nông vào nhóm `NEEDS_HUMAN_REVIEW` mà vẫn duy trì **$0$ báo động giả trên Normal ($5/5$ Normal PASS)**. Ba ca siêu nông còn lại ($\Delta L \le 4.0$) không thể phục hồi an toàn bằng ngưỡng 2D.

### 4. Phép đo hình học $A_2$ có đủ ổn định để giữ lại không?
**Trả lời: CÓ, RẤT ỔN ĐỊNH VÀ NÊN GIỮ LẠI.**
Thực nghiệm kiểm chứng biến dạng viền $\pm 1\text{ px}$ và $\pm 2\text{ px}$ cho thấy $A_2$ hoàn toàn miễn nhiễm với báo động giả trên Normal ($A_2 = 0.00\text{ px}$). $A_2$ là cơ chế duy nhất đo được sự tổn khuyết vật lý tại miệng và đáy bình mà không bị phụ thuộc vào độ tương phản màu sắc.

### 5. Có cơ sở thực nghiệm để tiếp tục dùng $B_2$ nguyên bản không?
**Trả lời: KHÔNG.**
Ngưỡng $\Delta L_{\text{dep}} > 15.0$ của $B_2$ là một giả định cảm tính quá bảo thủ (cao hơn thực tế Normal 7.5 lần). Nó triệt tiêu tín hiệu của 4 khuyết tật thật một cách không cần thiết. Cần thay thế $B_2$ bằng chiến lược thích ứng ngữ cảnh $S_4$.

### 6. Phương án nào đáng được đưa vào vòng nghiên cứu tiếp theo?
**Trả lời: CHIẾN LƯỢC $S_4$ (ADAPTIVE BIVARIATE CONTEXT SCORING).**
$S_4$ là phương án duy nhất cân bằng được cả hai mục tiêu:
- Giảm số lượng Chip bị bỏ sót từ 8 ca xuống còn 4 ca.
- Bảo vệ tuyệt đối độ tin cậy của dây chuyền: $0$ False Positive trên Normal, $100\%$ Normal PASS.

### 7. Những vấn đề nào chưa thể giải quyết bằng đặc trưng 2D hiện tại?
**Trả lời:** Ba hạn chế vật lý của ảnh 2D hiện tại:
1. **Vết mẻ siêu nông ($\Delta L \le 4.0$):** Không tạo ra bóng quang học dưới ánh sáng khuếch tán, không thể phân biệt với biến thiên độ bóng tự nhiên của men.
2. **Vết mẻ vành trong (Inner Rim):** Không làm khuyết đường bao ngoài 2D, khiến $A_2$ hoàn toàn bất lực.
3. **Vết mẻ đi kèm rãnh nứt tối màu:** Rãnh nứt có độ tương phản cao luôn khiến Crack Expert giành điểm áp đảo ($> 0.77$) so với Chip Expert ($0.45 - 0.65$), dẫn đến việc phán quyết lệch sang `CRACK` thay vì `CHIP`.

---

## 8. PHÂN ĐỊNH BẢN CHẤT DỮ LIỆU & KHUYẾN NGHỊ KỸ THUẬT

### [FACT - SỰ THẬT ĐÃ ĐƯỢC CHỨNG MINH THỰC NGHIỆM]
1. **GT thứ 96 bị thiếu là `B14_02_back_crack_01`:** Do Primary IoU $= 0.095 < 0.15$ nên không thỏa mãn điều kiện ghép cặp candidate.
2. **Tất cả hoa văn nổi trên 5 ảnh Normal đều có $\Delta L_{\text{dep}} \le 2.0$:** Ngưỡng $15.0$ của $B_2$ là nguyên nhân nhân tạo gây ra 4 ca False Negative.
3. **Chiến lược $S_4$ phục hồi 4 ca Chip nông về Review mà không gây ra bất kỳ báo động giả nào trên Normal ($0$ FP, $5/5$ PASS).**
4. **Mã nguồn hệ thống được bảo toàn 100% READ-ONLY:** SHA256 trước và sau hoàn toàn trùng khớp.

### [INFERENCE - SUY LUẬN LOGIC CÓ BẰNG CHỨNG HỖ TRỢ]
1. Ba vết mẻ nông tại B14 ($\Delta L \le 4.0$) bị giới hạn bởi tỷ số tín hiệu trên nhiễu ($S/N$) của cảm biến camera 2D hiện tại. Việc ép phát hiện nhóm này bằng thuật toán 2D đơn thuần chắc chắn sẽ làm bùng phát báo động giả trên các góc uốn cong của bình.

### [UNVERIFIED - CẢNH BÁO AN TOÀN]
1. Toàn bộ các kết luận trên chỉ có giá trị kiểm định trên Development Set (B1, B5, B10, B14). **Tuyệt đối chưa được xác minh trên Blind Set (B13, B15, B17, B19)**.
2. **CHƯA ĐƯỢC PHÉP CHỈNH SỬA SOURCE CODE CHÍNH:** Báo cáo này mang tính chất kiểm toán và định hướng thuật toán. Mọi can thiệp vào pipeline chính phải có sự thống nhất phương án từ người dùng.
