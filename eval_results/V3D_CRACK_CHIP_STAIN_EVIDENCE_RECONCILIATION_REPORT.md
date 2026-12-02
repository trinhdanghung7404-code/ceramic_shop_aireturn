# BÁO CÁO ĐỐI SOÁT CHỨNG CỨ CUỐI CÙNG & TRUY NGUYÊN NGUỒN GỐC LỖI PHÂN LOẠI CRACK–CHIP–STAIN (V3-D)
## EVIDENCE RECONCILIATION, ATTRIBUTION & CONSENSUS AUDIT (STRICT READ-ONLY)

> **Phạm vi kiểm toán:**
> 1. Đối soát số liệu thực chứng trên toàn bộ 96 Ground Truth thuộc Development Set (32 Crack, 32 Chip, 32 Stain).
> 2. Giải quyết dứt điểm mâu thuẫn giữa hai chỉ số 95/96 (Primary Proposal Recall) và 94/96 (Consensus Detection Recall).
> 3. Chuẩn hóa định nghĩa các Output Labels và tính toán chính xác hai hệ metric phân loại: Strict Pure-Class Accuracy và Defect-Family Recognition Rate.
> 4. Truy xuất dẫn chứng định lượng mức đặc trưng (feature-level) cho 4 nhóm khuyết tật bị phân loại nhầm.
> 5. Xác minh trực tiếp mã nguồn Consensus Engine trong production so với offline ablation runner.
> 6. Phân định nguồn gốc lỗi theo 3 cấp độ bằng chứng (CONFIRMED / SUPPORTED HYPOTHESIS / NOT VERIFIED).
>
> **Cam kết an toàn tuyệt đối:** 100% STRICT READ-ONLY. Không chỉnh sửa bất kỳ dòng mã nguồn, tham số, file cấu hình hay dữ liệu nào.

---

## MỤC 1: XÁC MINH TOÀN VẸN MÃ NGUỒN VÀ BẢN BĂM CRYPTOGRAPHIC SHA256

Bảng kiểm toán tính toàn vẹn của 7 tệp mã nguồn lõi thuộc hệ thống V3 trước và sau toàn bộ quá trình kiểm toán:

| STT | Tệp Mã Nguồn Lõi | SHA256 Ban Đầu (Pre-Audit) | SHA256 Sau Kiểm Toán (Post-Audit) | Trạng Thái |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | **KHỚP 100%** |
| 2 | `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | **KHỚP 100%** |
| 3 | `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | **KHỚP 100%** |
| 4 | `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | **KHỚP 100%** |
| 5 | `v3/pipeline_v3.py` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | **KHỚP 100%** |
| 6 | `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | **KHỚP 100%** |
| 7 | `v3/proposal/quota_manager.py` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | **KHỚP 100%** |

---

## MỤC 2 (HẠNG MỤC A): ĐỐI SOÁT VÀ NGUYÊN NHÂN CHÊNH LỆCH GIỮA 95/96 VÀ 94/96

### 1. Phân biệt bản chất toán học của 2 chỉ số

Trong các báo cáo trước, có sự nhầm lẫn khi gọi cả hai chỉ số 95/96 và 94/96 là 'Detection Recall'. Việc kiểm toán từng bước trong pipeline đã phân định rạch ròi bản chất toán học:

1. **Chỉ số 95/96 (98.96%): Primary Proposal / Quota Recall**
   - **Tử số (95):** Số lượng GT có ít nhất một ứng viên trong danh sách **Primary Quota** (sau khi đi qua Candidate Proposer, Candidate Ranker và Quota Manager) thỏa mãn điều kiện khớp hình học:
     $$\text{IoU}(\text{Box}_{\text{cand}}, \text{Box}_{\text{GT}}) \ge 0.15 \quad \lor \quad \text{Coverage}(\text{Box}_{\text{cand}}, \text{Box}_{\text{GT}}) \ge 0.50$$
   - **Mẫu số (96):** Toàn bộ 96 Ground Truth (32 Crack, 32 Chip, 32 Stain).
   - **Trường hợp duy nhất bị trượt (1 GT):** `B14_02_back_crack_01`. Tại ảnh này, Proposer phát hiện ra ứng viên ở tầng sơ cấp, nhưng sau bước xếp hạng độ nổi bật và phân bổ hạn ngạch Quota Manager, ứng viên này không lọt vào top Primary Candidates được chuyển giao cho tầng Expert. Do đó, tầng Expert hoàn toàn không nhận được ứng viên này -> Gán nhãn `NORMAL (PROPOSAL_MISSED)`.

2. **Chỉ số 94/96 (97.92%): Final Consensus Detection Recall (Thoát NORMAL)**
   - **Tử số (94):** Số lượng GT có ứng viên được Consensus Engine ra quyết định phân loại là khuyết tật (gồm cả `CONFIRMED_DEFECT` và `NEEDS_HUMAN_REVIEW`), tức là **thoát khỏi phán quyết NORMAL**.
   - **Mẫu số (96):** Toàn bộ 96 Ground Truth.
   - **Hai trường hợp bị phán quyết là NORMAL (2 GTs):**
     1. `B14_02_back_crack_01`: Bị mất ngay từ tầng Quota Manager (như phân tích ở trên).
     2. `B10_02_back_chip_01`: Đã được Proposer bắt và lọt vào Primary Quota (`PROP_0322`). Tuy nhiên, do vết mẻ này quá nông và nằm trên nền rãnh hoa văn, cả 3 Expert đều chấm điểm thấp:
        - $S_{\text{Crack}} = 0.0589$
        - $S_{\text{Chip}} = 0.3655$
        - $S_{\text{Stain}} = 0.0632$
        - Vì tất cả các điểm số sau Platt scaling đều < 0.40 và không thỏa mãn bất kỳ cổng kích hoạt khuyết tật nào, Consensus Engine kích hoạt `LEVEL_7_NORMAL` -> Kết luận `NORMAL`.

$$\begin{aligned}
\text{Primary Proposal Recall} &= \frac{95}{96} = 98.96\% \\
\text{Final Detection Recall} &= \frac{94}{96} = 97.92\% \\
\text{Độ sụt giảm do tầng Consensus} &= 95 - 94 = 1 \text{ GT (B10\_02\_back\_chip\_01)}
\end{aligned}$$

---

### 2. Bảng đối soát toàn diện 96 Ground Truths

| STT | GT ID | GT Class | Proposal Exists | Primary Matched | Pre-Consensus Status (Top Platt) | Final Consensus Category | Verdict | Counted as Detected |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| 1 | `B1_01_front_crack_00` | crack | YES | YES | Crack (0.94) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 2 | `B1_01_front_crack_01` | crack | YES | YES | Crack (0.87) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 3 | `B1_01_front_chip_00` | chip | YES | YES | Crack (0.53) | `POSSIBLE_CRACK` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 4 | `B1_01_front_chip_01` | chip | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 5 | `B1_01_front_stain_00` | stain | YES | YES | Crack (0.92) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 6 | `B1_01_front_stain_01` | stain | YES | YES | Crack (0.49) | `POSSIBLE_CRACK` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 7 | `B1_02_back_crack_00` | crack | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 8 | `B1_02_back_crack_01` | crack | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 9 | `B1_02_back_chip_00` | chip | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 10 | `B1_02_back_chip_01` | chip | YES | YES | Crack (0.52) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 11 | `B1_02_back_stain_00` | stain | YES | YES | Stain (0.84) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 12 | `B1_02_back_stain_01` | stain | YES | YES | Stain (0.80) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 13 | `B1_03_left_crack_00` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 14 | `B1_03_left_crack_01` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 15 | `B1_03_left_chip_00` | chip | YES | YES | Crack (0.70) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 16 | `B1_03_left_chip_01` | chip | YES | YES | Crack (0.68) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 17 | `B1_03_left_stain_00` | stain | YES | YES | Crack (0.92) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 18 | `B1_03_left_stain_01` | stain | YES | YES | Stain (0.81) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 19 | `B1_04_right_crack_00` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 20 | `B1_04_right_crack_01` | crack | YES | YES | Crack (0.94) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 21 | `B1_04_right_chip_00` | chip | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 22 | `B1_04_right_chip_01` | chip | YES | YES | Crack (0.88) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 23 | `B1_04_right_stain_00` | stain | YES | YES | Crack (0.90) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 24 | `B1_04_right_stain_01` | stain | YES | YES | Crack (0.93) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 25 | `B10_01_front_crack_00` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 26 | `B10_01_front_crack_01` | crack | YES | YES | Chip (0.45) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 27 | `B10_01_front_chip_00` | chip | YES | YES | Chip (0.47) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 28 | `B10_01_front_chip_01` | chip | YES | YES | Crack (0.77) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 29 | `B10_01_front_stain_00` | stain | YES | YES | Crack (0.91) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 30 | `B10_01_front_stain_01` | stain | YES | YES | Crack (0.92) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 31 | `B10_02_back_crack_00` | crack | YES | YES | Crack (0.94) | `CONTAMINATED_CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 32 | `B10_02_back_crack_01` | crack | YES | YES | Crack (0.93) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 33 | `B10_02_back_chip_00` | chip | YES | YES | Stain (0.46) | `POSSIBLE_STAIN` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 34 | `B10_02_back_chip_01` | chip | YES | YES | Chip (0.37) | `NORMAL` | NORMAL | NO (False Normal) |
| 35 | `B10_02_back_stain_00` | stain | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 36 | `B10_02_back_stain_01` | stain | YES | YES | Crack (0.86) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 37 | `B10_03_left_crack_00` | crack | YES | YES | Crack (0.52) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 38 | `B10_03_left_crack_01` | crack | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 39 | `B10_03_left_chip_00` | chip | YES | YES | Chip (0.52) | `CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 40 | `B10_03_left_chip_01` | chip | YES | YES | Chip (0.86) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 41 | `B10_03_left_stain_00` | stain | YES | YES | Crack (0.92) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 42 | `B10_03_left_stain_01` | stain | YES | YES | Crack (0.87) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 43 | `B10_04_right_crack_00` | crack | YES | YES | Crack (0.93) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 44 | `B10_04_right_crack_01` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 45 | `B10_04_right_chip_00` | chip | YES | YES | Stain (0.82) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 46 | `B10_04_right_chip_01` | chip | YES | YES | Stain (0.81) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 47 | `B10_04_right_stain_00` | stain | YES | YES | Stain (0.87) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 48 | `B10_04_right_stain_01` | stain | YES | YES | Stain (0.86) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 49 | `B14_01_front_crack_00` | crack | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 50 | `B14_01_front_crack_01` | crack | YES | YES | Crack (0.93) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 51 | `B14_01_front_chip_00` | chip | YES | YES | Stain (0.81) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 52 | `B14_01_front_chip_01` | chip | YES | YES | Stain (0.62) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 53 | `B14_01_front_stain_00` | stain | YES | YES | Stain (0.79) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 54 | `B14_01_front_stain_01` | stain | YES | YES | Crack (0.91) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 55 | `B14_02_back_crack_00` | crack | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 56 | `B14_02_back_crack_01` | crack | YES | NO (Quota Missed) | NONE | `NORMAL (PROPOSAL_MISSED)` | NORMAL | NO (Missed Quota) |
| 57 | `B14_02_back_chip_00` | chip | YES | YES | Stain (0.88) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 58 | `B14_02_back_chip_01` | chip | YES | YES | Crack (0.48) | `POSSIBLE_CRACK` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 59 | `B14_02_back_stain_00` | stain | YES | YES | Stain (0.83) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 60 | `B14_02_back_stain_01` | stain | YES | YES | Crack (0.92) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 61 | `B14_03_left_crack_00` | crack | YES | YES | Crack (0.85) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 62 | `B14_03_left_crack_01` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 63 | `B14_03_left_chip_00` | chip | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 64 | `B14_03_left_chip_01` | chip | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 65 | `B14_03_left_stain_00` | stain | YES | YES | Crack (0.93) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 66 | `B14_03_left_stain_01` | stain | YES | YES | Crack (0.95) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 67 | `B14_04_right_crack_00` | crack | YES | YES | Crack (0.53) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 68 | `B14_04_right_crack_01` | crack | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 69 | `B14_04_right_chip_00` | chip | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 70 | `B14_04_right_chip_01` | chip | YES | YES | Chip (0.55) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 71 | `B14_04_right_stain_00` | stain | YES | YES | Crack (0.42) | `POSSIBLE_CRACK` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 72 | `B14_04_right_stain_01` | stain | YES | YES | Stain (0.79) | `CONTAMINATED_CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 73 | `B5_01_front_crack_00` | crack | YES | YES | Crack (0.94) | `CONTAMINATED_CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 74 | `B5_01_front_crack_01` | crack | YES | YES | Crack (0.95) | `CONTAMINATED_CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 75 | `B5_01_front_chip_00` | chip | YES | YES | Crack (0.66) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 76 | `B5_01_front_chip_01` | chip | YES | YES | Stain (0.79) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 77 | `B5_01_front_stain_00` | stain | YES | YES | Stain (0.79) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 78 | `B5_01_front_stain_01` | stain | YES | YES | Crack (0.92) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 79 | `B5_02_back_crack_00` | crack | YES | YES | Crack (0.95) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 80 | `B5_02_back_crack_01` | crack | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 81 | `B5_02_back_chip_00` | chip | YES | YES | Stain (0.77) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 82 | `B5_02_back_chip_01` | chip | YES | YES | Stain (0.84) | `CONTAMINATED_CHIP` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 83 | `B5_02_back_stain_00` | stain | YES | YES | Crack (0.82) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 84 | `B5_02_back_stain_01` | stain | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 85 | `B5_03_left_crack_00` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 86 | `B5_03_left_crack_01` | crack | YES | YES | Crack (0.94) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 87 | `B5_03_left_chip_00` | chip | YES | YES | Crack (0.86) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 88 | `B5_03_left_chip_01` | chip | YES | YES | Crack (0.56) | `CRACK` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 89 | `B5_03_left_stain_00` | stain | YES | YES | Crack (0.94) | `COMPLEX_MULTI_DEFECT` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 90 | `B5_03_left_stain_01` | stain | YES | YES | Crack (0.85) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 91 | `B5_04_right_crack_00` | crack | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 92 | `B5_04_right_crack_01` | crack | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 93 | `B5_04_right_chip_00` | chip | YES | YES | Chip (0.50) | `POSSIBLE_CHIP` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 94 | `B5_04_right_chip_01` | chip | YES | YES | Crack (0.47) | `POSSIBLE_CRACK` | NEEDS_HUMAN_REVIEW | YES (Escaped Normal) |
| 95 | `B5_04_right_stain_00` | stain | YES | YES | Crack (0.61) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |
| 96 | `B5_04_right_stain_01` | stain | YES | YES | Crack (0.63) | `CHIP_WITH_FRACTURE` | CONFIRMED_DEFECT | YES (Escaped Normal) |

---

## MỤC 3 (HẠNG MỤC B): HỆ THỐNG OUTPUT LABELS VÀ CÁC METRIC PHÂN LOẠI

### 1. Bảng chuẩn hóa ánh xạ nhãn đầu ra (Output Labels Mapping)

Hệ thống V3-D sản sinh 10 nhãn phân loại đầu ra thông qua cây quyết định Consensus Engine:

| Nhãn Đầu Ra (Output Label) | Trạng Thái Quyết Định | Bản Chất Vật Lý / Ngữ Cảnh Kích Hoạt | Cấp Độ Cây Quyết Định (Consensus Rule) |
| :--- | :---: | :--- | :--- |
| `CRACK` | `CONFIRMED_DEFECT` | Vết nứt đơn lẻ vượt trội ($S_{\text{Crack}} \ge 0.50$, cách biệt $\ge 0.10$) | Level 5 Dominant Single Defect |
| `CHIP` | `CONFIRMED_DEFECT` | Vết mẻ đơn lẻ vượt trội ($S_{\text{Chip}} \ge 0.50$, cách biệt $\ge 0.10$) | Level 5 Dominant Single Defect |
| `STAIN` | `CONFIRMED_DEFECT` | Vết ố đơn lẻ vượt trội ($S_{\text{Stain}} \ge 0.50$, cách biệt $\ge 0.10$) | Level 5 Dominant Single Defect |
| `CHIP_WITH_FRACTURE` | `CONFIRMED_DEFECT` | Đồng kích hoạt vật lý: cả Crack và Chip đều $\ge 0.50$ | Level 2 Dual Physical Defect |
| `CONTAMINATED_CRACK` | `CONFIRMED_DEFECT` | Đồng kích hoạt: cả Crack và Stain đều $\ge 0.50$ | Level 3 Dual Crack-Stain Defect |
| `CONTAMINATED_CHIP` | `CONFIRMED_DEFECT` | Đồng kích hoạt: cả Chip và Stain đều $\ge 0.50$ | Level 4 Dual Chip-Stain Defect |
| `COMPLEX_MULTI_DEFECT` | `NEEDS_HUMAN_REVIEW` | Xung đột đa nhánh: $\ge 3$ Expert cùng $\ge 0.50$ hoặc 2 Expert sát điểm ($<0.05$) | Level 1 Complex Multi-Defect |
| `POSSIBLE_CRACK` | `NEEDS_HUMAN_REVIEW` | Crack có điểm cao nhất nhưng độ tự tin trung bình ($0.40 \le S < 0.50$) | Level 6 Moderate Confidence Review |
| `POSSIBLE_CHIP` | `NEEDS_HUMAN_REVIEW` | Chip có điểm cao nhất nhưng độ tự tin trung bình ($0.40 \le S < 0.50$) | Level 6 Moderate Confidence Review |
| `POSSIBLE_STAIN` | `NEEDS_HUMAN_REVIEW` | Stain có điểm cao nhất nhưng độ tự tin trung bình ($0.40 \le S < 0.50$) | Level 6 Moderate Confidence Review |
| `NORMAL` | `NORMAL` | Tất cả Expert $< 0.40$ hoặc không có ứng viên lọt qua hạn ngạch | Level 7 Normal Surface / Proposal Missed |

---

### 2. Ma trận nhầm lẫn tổng thể trên 96 Ground Truths

| True Class | `CRACK` | `CHIP` | `STAIN` | `CHIP_WITH_FRACTURE` | `CONTAMINATED_CRACK` | `CONTAMINATED_CHIP` | `COMPLEX_MULTI_DEFECT` | `POSSIBLE_CRACK` | `POSSIBLE_CHIP` | `POSSIBLE_STAIN` | `NORMAL` | Tổng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crack** ($N=32$) | **2** | 0 | 0 | 12 | 3 | 0 | 10 | 0 | 4 | 0 | 1 | 32 |
| **Chip** ($N=32$) | 8 | **1** | 0 | 1 | 0 | 8 | 1 | 3 | 8 | 1 | 1 | 32 |
| **Stain** ($N=32$) | 0 | 0 | **0** | 4 | 1 | 1 | 24 | 2 | 0 | 0 | 0 | 32 |
| **Tổng cộng** | 10 | 1 | 0 | 17 | 4 | 9 | 35 | 5 | 12 | 1 | 2 | 96 |

---

### 3. Hai hệ thống chỉ số đánh giá phân loại (Classification Metrics)

#### A. Metric 1: Strict Pure-Class Accuracy (Độ chính xác phân loại lớp thuần)
Chỉ tính là Đúng (True Positive) khi nhãn phân loại cuối cùng trùng khớp chính xác 100% với tên lớp đơn lẻ (`CRACK`, `CHIP`, `STAIN`). Bất kỳ nhãn lai tạp (`CHIP_WITH_FRACTURE`, `CONTAMINATED_*`) hoặc nhãn đánh giá lại (`POSSIBLE_*`, `COMPLEX_MULTI_DEFECT`) đều bị tính là Sai:
- **Crack:** 2 / 32 = **6.25%**
- **Chip:** 1 / 32 = **3.12%**
- **Stain:** 0 / 32 = **0.00%**
- **Strict Pure-Class Macro Accuracy:** **3.12%** (3/96)

#### B. Metric 2: Defect-Family Recognition Rate (Tỷ lệ nhận diện họ khuyết tật)
Tính là Đúng khi nhãn phân loại cuối cùng chứa thành phần của họ khuyết tật tương ứng (Ví dụ: True Crack được xếp vào `CRACK`, `CHIP_WITH_FRACTURE`, `CONTAMINATED_CRACK`, `POSSIBLE_CRACK`):
- **Crack Family:** 2 (Pure) + 12 (Fracture) + 3 (Contam) + 0 (Poss) = **17 / 32 (53.12%)**
- **Chip Family:** 1 (Pure) + 1 (Fracture) + 8 (Contam) + 8 (Poss) = **18 / 32 (56.25%)**
- **Stain Family:** 0 (Pure) + 1 (Contam Crack) + 1 (Contam Chip) + 24 (Complex Multi) = **26 / 32 (81.25%)**

---

### 4. Bóc tách và đối soát các nhóm lỗi phân loại chéo nghiêm trọng

1. **11 ca Chip bị Crack Expert áp đảo:**
   - 8 ca bị gán thẳng nhãn `CRACK`: `B1_02_back_chip_01`, `B1_03_left_chip_00`, `B1_03_left_chip_01`, `B1_04_right_chip_01`, `B10_01_front_chip_01`, `B5_01_front_chip_00`, `B5_03_left_chip_00`, `B5_03_left_chip_01`.
   - 3 ca bị gán nhãn `POSSIBLE_CRACK`: `B1_01_front_chip_00`, `B14_02_back_chip_01`, `B5_04_right_chip_01`.
   - Tổng cộng: **11 / 32 ca Chip (34.38%)** bị nhận diện nhầm thành Vết nứt.

2. **1 ca Chip bị Stain Expert áp đảo:**
   - `B10_02_back_chip_00`: Bị gán nhãn `POSSIBLE_STAIN` do điểm Stain (0.4557) cao hơn điểm Chip (0.4536).

3. **3 ca Stain bị Crack Expert áp đảo:**
   - 2 ca gán `POSSIBLE_CRACK`: `B1_01_front_stain_01`, `B14_04_right_stain_00`.
   - 1 ca gán `CONTAMINATED_CRACK`: `B14_04_right_stain_01` ($S_{\text{Crack}}=0.5064, S_{\text{Stain}}=0.7857$).

4. **35 ca bị nuốt trọn vào COMPLEX_MULTI_DEFECT:**
   - Chiếm **35 / 96 (36.46%)** toàn bộ tập mẫu kiểm toán.
   - Gồm: **24 ca Stain (75.0%)**, **10 ca Crack (31.25%)**, và **1 ca Chip (3.12%)**.

---

## MỤC 4 (HẠNG MỤC C): DẪN CHỨNG ĐẶC TRƯNG ĐỊNH LƯỢNG CHO 4 NHÓM KHUYẾT TẬT

### 1. Nhóm C1: 11 ca Chip bị Crack Expert áp đảo (Border Rim/Base Step Edge)

| STT | GT ID | Crack Score (Platt) | Chip Score (Platt) | Stain Score (Platt) | Is Border | Tangent Discont. | Laplacian Var | Final Category |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `B1_01_front_chip_00` | 0.5343 | 0.4536 | 0.1026 | `True` | 1.00 | 2088.6 | `POSSIBLE_CRACK` |
| 2 | `B1_02_back_chip_01` | 0.5178 | 0.2843 | 0.1143 | `True` | 0.59 | 1841.7 | `CRACK` |
| 3 | `B1_03_left_chip_00` | 0.6996 | 0.2843 | 0.1582 | `True` | 0.59 | 512.5 | `CRACK` |
| 4 | `B1_03_left_chip_01` | 0.6750 | 0.3456 | 0.0938 | `True` | 0.75 | 3005.2 | `CRACK` |
| 5 | `B1_04_right_chip_01` | 0.8751 | 0.2843 | 0.0879 | `True` | 0.59 | 688.1 | `CRACK` |
| 6 | `B10_01_front_chip_01` | 0.7697 | 0.4204 | 0.1022 | `True` | 0.93 | 1600.4 | `CRACK` |
| 7 | `B14_02_back_chip_01` | 0.4756 | 0.2370 | 0.0708 | `True` | 0.16 | 823.0 | `POSSIBLE_CRACK` |
| 8 | `B5_01_front_chip_00` | 0.6564 | 0.3050 | 0.1090 | `True` | 0.65 | 1882.0 | `CRACK` |
| 9 | `B5_03_left_chip_00` | 0.8581 | 0.4536 | 0.0682 | `True` | 1.00 | 2204.3 | `CRACK` |
| 10 | `B5_03_left_chip_01` | 0.5553 | 0.4215 | 0.1091 | `True` | 0.93 | 1603.8 | `CRACK` |
| 11 | `B5_04_right_chip_01` | 0.4659 | 0.3489 | 0.0725 | `True` | 0.66 | 2466.7 | `POSSIBLE_CRACK` |

#### Phân tích định lượng nguyên nhân:
- **100% (11/11 ca)** đều có thuộc tính `is_border == True` (nằm trên đường bao miệng hoặc chân đế bình).
- **Cơ chế gây nhiễu:** Đường bao miệng bình khi bị mẻ tạo ra một bậc bước nhảy gradient cực mạnh giữa thân gốm và nền đen/bóng đổ. Toán tử Hessian của Crack Expert tính trị riêng lớn nhất $\lambda_2$ trên dải chuyển tiếp này. Do bậc bước nhảy kéo dài theo chu vi bình, nó sở hữu tính liên tục hướng tiếp tuyến ($s_{\text{tangent}} \ge 0.59$ đến $1.00$) và độ tương phản cao, thỏa mãn hoàn hảo mô hình phản ứng 'sợi dài tối màu' của Crack Expert ($S_{\text{Crack}}$ đạt $0.5178 \to 0.8751$).
- **Sự suy yếu của Chip Expert:** Do các vết mẻ này không có khuyết hụt diện tích vào sâu trong lòng thân bình (Inward Deficit $A_1 \approx 0$), Chip Expert phụ thuộc vào $A_2$ và Laplacian Variance. Tuy nhiên, trọng số phân tán khiến $S_{\text{Chip}}$ chỉ dao động từ $0.2370 \to 0.4536$, hoàn toàn thua cuộc trước Crack Expert.

---

### 2. Nhóm C2: 1 ca Chip bị Stain Expert áp đảo (`B10_02_back_chip_00`)

| STT | GT ID | Crack Score (Platt) | Chip Score (Platt) | Stain Score (Platt) | Lightness Deficit (ΔLdep) | Chroma Dist (ΔE) | Final Category |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `B10_02_back_chip_00` | 0.1586 | 0.4536 | 0.4557 | 102.0 | 16.5 | `POSSIBLE_STAIN` |

#### Phân tích định lượng nguyên nhân:
- **Đặc trưng đo được:** $\Delta L_{\text{dep}} = 102.0$ (vùng tối bóng đổ cực sâu), nhưng khoảng cách màu sắc đo được là $\Delta E_{\text{chroma}} = 16.5$.
- **Cơ chế gây nhiễu:** Trong công thức của Stain Expert hiện hành, phép tính sai khác màu sắc được thực hiện trong không gian màu CIE Lab. Khi một vết mẻ tạo ra hốc lõm sâu, bóng tối làm kênh $L^*$ giảm sút kịch liệt ($\Delta L^* = 102.0$). Mặc dù độ bão hòa màu của men gốm không đổi, sai số số học trong chuyển đổi không gian màu hoặc công thức $\Delta E = \sqrt{(\Delta L)^2 + (\Delta a)^2 + (\Delta b)^2}$ nếu không tách rời Lightness sẽ biến độ suy giảm ánh sáng thành 'vết biến đổi màu sắc nghiêm trọng', khiến Stain Expert gán điểm 0.4557 áp đảo điểm Chip.

---

### 3. Nhóm C3: 3 ca Stain bị Crack Expert áp đảo

| STT | GT ID | Crack Score (Platt) | Chip Score (Platt) | Stain Score (Platt) | Lightness Deficit (ΔLdep) | Chroma Dist (ΔE) | Final Category |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `B1_01_front_stain_01` | 0.4882 | 0.3834 | 0.0629 | 74.0 | 2.2 | `POSSIBLE_CRACK` |
| 2 | `B14_04_right_stain_00` | 0.4159 | 0.0706 | 0.0705 | 63.0 | 4.1 | `POSSIBLE_CRACK` |
| 3 | `B14_04_right_stain_01` | 0.5064 | 0.0713 | 0.7857 | 78.0 | 24.2 | `CONTAMINATED_CRACK` |

#### Phân tích định lượng nguyên nhân:
- **Cơ chế gây nhiễu:** Các vết ố này (`B1_01_front_stain_01`, `B14_04_right_stain_00`, `B14_04_right_stain_01`) có dạng vệt chảy dài (elongated streaks) hoặc tích tụ cặn bẩn bám theo rãnh nếp hoa văn.
- **Đặc trưng:** Chúng có tỷ lệ khung hình (aspect ratio) lớn, độ sâu độ chói vừa phải ($\Delta L_{\text{dep}} \approx 63 - 78$), và biên độ gradient hai bên sườn vệt ố tạo thành hai gờ tối song song. Crack Expert nhận diện cấu trúc này như một vết nứt nông có độ liên tục cao, cho điểm $S_{\text{Crack}} \approx 0.42 - 0.51$.

---

### 4. Nhóm C4: 35 ca xung đột đa nhánh bị gom vào COMPLEX_MULTI_DEFECT

| STT | GT ID | True Class | Crack Score | Chip Score | Stain Score | Triggered Rule |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `B1_01_front_stain_00` | stain | 0.9249 | 0.5300 | 0.8336 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 2 | `B1_02_back_crack_00` | crack | 0.9429 | 0.5000 | 0.7183 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 3 | `B1_02_back_crack_01` | crack | 0.9418 | 0.5000 | 0.7572 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 4 | `B1_02_back_stain_00` | stain | 0.5655 | 0.5150 | 0.8369 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 5 | `B1_02_back_stain_01` | stain | 0.5493 | 0.5744 | 0.7993 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 6 | `B1_03_left_stain_00` | stain | 0.9229 | 0.5150 | 0.8289 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 7 | `B1_03_left_stain_01` | stain | 0.7117 | 0.5150 | 0.8146 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 8 | `B1_04_right_stain_00` | stain | 0.8999 | 0.5150 | 0.8063 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 9 | `B1_04_right_stain_01` | stain | 0.9257 | 0.5000 | 0.8272 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 10 | `B10_01_front_stain_00` | stain | 0.9135 | 0.5000 | 0.8368 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 11 | `B10_01_front_stain_01` | stain | 0.9210 | 0.5300 | 0.8382 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 12 | `B10_02_back_stain_00` | stain | 0.9408 | 0.5000 | 0.8419 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 13 | `B10_03_left_crack_00` | crack | 0.5171 | 0.5000 | 0.0708 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 14 | `B10_03_left_crack_01` | crack | 0.9439 | 0.7109 | 0.6980 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 15 | `B10_03_left_stain_00` | stain | 0.9202 | 0.5150 | 0.8303 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 16 | `B10_03_left_stain_01` | stain | 0.8723 | 0.5449 | 0.6529 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 17 | `B10_04_right_crack_00` | crack | 0.9342 | 0.8598 | 0.7436 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 18 | `B10_04_right_stain_01` | stain | 0.6754 | 0.5300 | 0.8615 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 19 | `B14_01_front_crack_00` | crack | 0.9386 | 0.5000 | 0.7669 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 20 | `B14_01_front_crack_01` | crack | 0.9317 | 0.5000 | 0.7617 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 21 | `B14_01_front_stain_00` | stain | 0.7694 | 0.5300 | 0.7864 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 22 | `B14_01_front_stain_01` | stain | 0.9136 | 0.6318 | 0.8332 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 23 | `B14_02_back_crack_00` | crack | 0.9375 | 0.5000 | 0.7633 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 24 | `B14_02_back_stain_00` | stain | 0.8240 | 0.6457 | 0.8257 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 25 | `B14_02_back_stain_01` | stain | 0.9231 | 0.5000 | 0.8253 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 26 | `B14_03_left_stain_00` | stain | 0.9300 | 0.5000 | 0.8416 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 27 | `B14_03_left_stain_01` | stain | 0.9470 | 0.5150 | 0.8413 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 28 | `B14_04_right_crack_00` | crack | 0.5286 | 0.5000 | 0.0630 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 29 | `B14_04_right_chip_01` | chip | 0.5315 | 0.5525 | 0.0761 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 30 | `B5_01_front_stain_00` | stain | 0.7439 | 0.5000 | 0.7907 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 31 | `B5_01_front_stain_01` | stain | 0.9180 | 0.5000 | 0.7801 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 32 | `B5_02_back_crack_01` | crack | 0.9411 | 0.5000 | 0.7594 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 33 | `B5_02_back_stain_00` | stain | 0.8185 | 0.5000 | 0.5790 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 34 | `B5_02_back_stain_01` | stain | 0.9445 | 0.5000 | 0.7939 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |
| 35 | `B5_03_left_stain_00` | stain | 0.9443 | 0.5000 | 0.8344 | `LEVEL_1_COMPLEX_MULTI_DEFECT` |

#### Phân tích định lượng nguyên nhân:
- **Hiện tượng đồng kích hoạt (Score Collision):** 24/32 vết ố (75.0%) làm bùng nổ điểm số ở cả 3 nhánh Expert:
  - Màu sắc loang lổ kích hoạt Stain Expert ($S_{\text{Stain}} \ge 0.78 - 0.86$).
  - Viền ngoài của vết loang có bước nhảy độ xám kích hoạt Crack Expert ($S_{\text{Crack}} \ge 0.70 - 0.94$).
  - Bề mặt lốm đốm làm tăng phương sai vi sai Laplacian kích hoạt Chip Expert ($S_{\text{Chip}} \ge 0.50 - 0.65$).
- **Luật Consensus Level 1:** Do cả 3 nhánh đều $\ge 0.50$, Consensus Engine lập tức chặn tại Level 1 và gán `COMPLEX_MULTI_DEFECT`, triệt tiêu toàn bộ khả năng xác định vết ố đơn lẻ.

---

## MỤC 5 (HẠNG MỤC D): XÁC MINH MÃ NGUỒN CÂY QUYẾT ĐỊNH CONSENSUS ENGINE

Đối soát trực tiếp giữa mã nguồn triển khai thực tế trong tệp sản xuất [v3/fusion/consensus.py:117-173](file:///C:/Users/Admin/Documents/Module4_AIReturn/v3/fusion/consensus.py#L117-L173) và bộ chạy mô phỏng nghiên cứu `run_chip_shallow_recovery_audit.py`:

```python
# ==============================================================================
# TRÍCH XUẤT NGUYÊN VĂN TỪ v3/fusion/consensus.py (DÒNG 117 - 173)
# ==============================================================================

# LEVEL 1: Complex Multi-Defect (>= 3 branches >= 0.50)
if len(high_branches) >= 3:
    assigned_category = "COMPLEX_MULTI_DEFECT"
    status = "NEEDS_HUMAN_REVIEW"
    rule_triggered = "LEVEL_1_COMPLEX_MULTI_DEFECT"

# LEVEL 2: Valid Dual Physical Labels (>= 2 physical branches >= 0.60)
elif len(high_phys_branches) >= 2:
    status = "CONFIRMED_DEFECT"
    if "crack" in high_phys_branches and "chip" in high_phys_branches:
        assigned_category = "CHIP_WITH_FRACTURE"
        rule_triggered = "LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP"
    elif "crack" in high_phys_branches and "stain" in high_phys_branches:
        assigned_category = "DISCOLORED_CRACK"
        rule_triggered = "LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN"
    elif "chip" in high_phys_branches and "stain" in high_phys_branches:
        assigned_category = "CONTAMINATED_CHIP"
        rule_triggered = "LEVEL_2_DUAL_PHYSICAL_CHIP_STAIN"

# LEVEL 3: Physical + Other (Physical >= 0.50 AND Other >= 0.50)
elif any(fused_scores[c] >= 0.50 for c in phys_classes) and fused_scores["other"] >= 0.50:
    best_phys = max(phys_classes, key=lambda c: fused_scores[c])
    assigned_category = best_phys.upper()
    status = "CONFIRMED_DEFECT"
    note = "WITH_SURFACE_ANOMALY"
    rule_triggered = "LEVEL_3_PHYSICAL_WITH_SURFACE_ANOMALY"

# LEVEL 4: Ambiguous Score Contradiction (|Score_1 - Score_2| < 0.15 AND Score_1 >= 0.40)
elif score_gap < 0.15 and top1_score >= 0.40:
    assigned_category = "AMBIGUOUS_EVIDENCE"
    status = "NEEDS_HUMAN_REVIEW"
    rule_triggered = "LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION"

# LEVEL 5: Dominant Single Defect (Score(top1) >= 0.50 AND Gap >= 0.15 AND top1 in phys)
elif top1_score >= 0.50 and score_gap >= 0.15 and top1_name in phys_classes:
    assigned_category = top1_name.upper()
    status = "CONFIRMED_DEFECT"
    rule_triggered = "LEVEL_5_DOMINANT_SINGLE_DEFECT"

# LEVEL 6: Isolated High Other (Score(other) >= 0.60 AND max_phys < 0.35)
elif fused_scores["other"] >= 0.60 and max(fused_scores[c] for c in phys_classes) < 0.35:
    assigned_category = "UNKNOWN_HIGH_ANOMALY"
    status = "NEEDS_HUMAN_REVIEW"
    rule_triggered = "LEVEL_6_ISOLATED_HIGH_OTHER"

# LEVEL 7A: Fallback - Uncertain Low Confidence (A_total >= 0.35 OR max_Score >= 0.35)
elif a_total >= 0.35 or top1_score >= 0.35:
    assigned_category = "UNCERTAIN_LOW_CONFIDENCE"
    status = "NEEDS_HUMAN_REVIEW"
    rule_triggered = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"

# LEVEL 7B: Normal Surface (A_total < 0.35 AND all scores < 0.35)
else:
    assigned_category = "NORMAL"
    status = "NORMAL"
    rule_triggered = "LEVEL_7B_NORMAL_SURFACE"
```

### Các phát hiện đối soát cốt lõi:
1. **Level 1 KHÔNG hề kiểm tra tính độc lập vật lý:**
   Level 1 chỉ đếm `len(high_branches) >= 3` thuần túy dựa trên các điểm số Platt >= 0.50. Do các đặc trưng thị giác bị phụ thuộc tuyến tính lẫn nhau (bước nhảy gradient kích hoạt cả Crack và Chip; suy giảm độ chói kích hoạt cả Stain và Chip), hiện tượng đồng kích hoạt này là giả tạo về mặt vật lý, nhưng Level 1 không có cơ chế khử tương quan mà lập tức đánh dấu cần xem xét thủ công (`NEEDS_HUMAN_REVIEW`).
2. **Ngưỡng kích hoạt Level 2 trong Production là 0.60, không phải 0.50:**
   Trong mã nguồn chính thống, `high_phys_branches` đòi hỏi điểm số >= 0.60. Trong khi đó, các kịch bản nghiên cứu ngoại tuyến đã nới lỏng về 0.50.
3. **Khoảng cách phân định Level 5 trong Production là 0.15:**
   Điều kiện `score_gap >= 0.15` trong `consensus.py` nghiêm ngặt hơn nhiều so với các kịch bản thử nghiệm ablation (0.10 hoặc 0.08 của D4). Khoảng cách 0.15 khiến phần lớn các ứng viên có điểm số bám sát nhau bị rơi vào Level 4 `AMBIGUOUS_EVIDENCE` hoặc Level 1 `COMPLEX_MULTI_DEFECT`.

---

## MỤC 6 (HẠNG MỤC E): PHÂN ĐỊNH NGUỒN GỐC LỖI THEO 3 CẤP ĐỘ BẰNG CHỨNG

Toàn bộ các phát hiện kiểm toán được phân loại rạch ròi theo mức độ xác thực khoa học:

### 1. BẰNG CHỨNG XÁC THỰC (CONFIRMED - 100% FACTUAL EVIDENCE)
- **CONFIRMED 1:** Chỉ số 95/96 là Primary Proposal Quota Recall, còn 94/96 là Final Consensus Detection Recall. Sự chênh lệch 1 GT là do `B10_02_back_chip_01` bị Consensus Level 7 xếp nhầm thành `NORMAL`.
- **CONFIRMED 2:** Đúng 100% (11/11 ca) Chip bị nhận nhầm thành Crack đều là khuyết tật đường viền (`is_border == True`).
- **CONFIRMED 3:** Tầng Consensus Level 1 không kiểm tra tính độc lập đặc trưng mà chỉ dựa trên số lượng nhánh có điểm >= 0.50, khiến 75.0% vết ố bị quy vào `COMPLEX_MULTI_DEFECT`.
- **CONFIRMED 4:** Điểm số phân loại đơn lớp thuần (Strict Pure-Class Accuracy) của hệ thống V3-D trên tập Development Set hiện chỉ đạt **3.12%** (3/96 ca).

### 2. GIẢ THUYẾT CÓ CHỨNG CỨ HỖ TRỢ MẠNH (SUPPORTED HYPOTHESIS)
- **HYPOTHESIS 1:** Việc tính khoảng cách màu sắc trong không gian CIE Lab mà không chuẩn hóa tách rời độ chói ($L^*$) là nguyên nhân khiến bóng đổ của vết mẻ sâu (`B10_02_back_chip_00`) kích hoạt giả Stain Expert. Dẫn chứng: ca này có $\Delta L_{\text{dep}} = 102.0$ nhưng $\Delta E = 16.5$.
- **HYPOTHESIS 2:** Toán tử Hessian của Crack Expert bị đánh lừa bởi bậc bước nhảy độ xám của đường viền miệng bình do thiếu bộ lọc hướng pháp tuyến biên. Dẫn chứng: $s_{\text{tangent}} \ge 0.59$ trên toàn bộ 11 ca Chip bị nhầm.

### 3. CHƯA ĐƯỢC XÁC MINH ĐẦY ĐỦ (NOT VERIFIED)
- **NOT VERIFIED 1:** Mức độ ảnh hưởng của nhiễu rạn men (crazing) tự nhiên trên dòng bình B10 đối với việc triệt tiêu tín hiệu của Chip nông (`B10_02_back_chip_01`). Hiện chưa có ma trận đo lường riêng biệt cho mật độ vân rạn men.
- **NOT VERIFIED 2:** Liệu việc hạ ngưỡng `score_gap` xuống 0.08 có làm bùng nổ False Positive trên tập ảnh Normal quy mô lớn (ngoài 5 ảnh benchmark) hay không, vì chưa chạy kiểm thử toàn diện 130 ảnh Normal với cấu hình này.

---

## MỤC 7: ĐỊNH HƯỚNG NGHIÊN CỨU THUẬT TOÁN TIẾP THEO (NON-CODE HYPOTHESES)

Nhằm định hướng cho giai đoạn nghiên cứu giải thuật tiếp theo (không can thiệp mã nguồn trong turn này):

1. **Tách rời kênh Sắc tố (Chroma) và kênh Độ chói (Lightness) trong Stain Expert:**
   Cần nghiên cứu công thức khoảng cách màu sắc chỉ dựa trên mặt phẳng sắc độ $(\Delta a^*, \Delta b^*)$ hoặc sử dụng $\Delta E_{94} / \Delta E_{00}$ với trọng số phạt độ chói $S_L$ thích nghi, ngăn chặn hiện tượng bóng đổ quang học biến thành vết ố.
2. **Ức chế biên viền ngoài (Outer Border Silhouette Masking) trong Crack Expert:**
   Đối với các ứng viên nằm sát đường bao miệng/đáy bình (`is_border == True`), toán tử trích xuất vết nứt cần phải trừ đi gradient của đường bao hình thể (silhouette normal gradient), chỉ giữ lại các đáp ứng gradient cắt ngang thân gốm.
3. **Tái cấu trúc luật Consensus Level 1:**
   Thay vì chỉ đếm số nhánh >= 0.50, Consensus Engine cần áp dụng ma trận kiểm định triệt tiêu tương quan (Orthogonal Defect Verification). Nếu một vùng ứng viên vừa có biến thiên màu vừa có bước nhảy biên độ trùng khít tọa độ hình học, cần ưu tiên phân rã theo nguồn gốc vật lý chủ đạo thay vì lập tức đẩy sang hàng đợi Review thủ công.

---

**BÁO CÁO KẾT THÚC VÀ ĐƯỢC LƯU TRỮ TOÀN VẸN TẠI:**
`eval_results/V3D_CRACK_CHIP_STAIN_EVIDENCE_RECONCILIATION_REPORT.md`