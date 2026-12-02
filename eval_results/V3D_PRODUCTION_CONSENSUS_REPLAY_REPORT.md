# BÁO CÁO ĐỐI SOÁT NGUỒN KẾT QUẢ VÀ TÁI LẬP CONSENSUS PRODUCTION V3-D
## VERIFIED PROVENANCE, PRODUCTION REPLAY & CONTRADICTION RESOLUTION (STRICT READ-ONLY)

> **Mục tiêu tối thượng:**
> Xác minh dứt điểm tính nhất quán giữa mã nguồn Consensus Production (`v3/fusion/consensus.py`), kết quả 96 GT đã báo cáo trong các phiên trước, và giải quyết triệt để các mâu thuẫn về ngưỡng, số lượng nhãn và nguồn gốc kết quả.
> 
> **Cam kết an toàn hệ thống:** 100% STRICT READ-ONLY. Không chỉnh sửa mã nguồn, cấu hình, tham số hay dữ liệu.

---

## MỤC 1: XÁC MINH NGUỒN GỐC KẾT QUẢ CŨ (SOURCE PROVENANCE)

### 1. Kết luận kiểm định nguồn gốc [VERIFIED]
Qua đối soát đối chiếu mã nguồn và log thực thi, khẳng định chính thức:
- **Bảng kết quả 96 GT trong báo cáo trước KHÔNG ĐƯỢC SINH RA TỪ Consensus Production trong `pipeline_v3.py` hay lớp `EvidenceConsensusEngine` trong `v3/fusion/consensus.py`.**
- **Nguồn gốc thực tế:** Kết quả cũ được sinh ra từ đoạn mã inline trong tệp script kiểm toán ngoại tuyến:
  - Đường dẫn tệp sinh dữ liệu: `scratch/audit_cross_class_discrimination_96gt.py` (dòng 146 đến 175).
  - Tệp JSON lưu trữ dữ liệu cũ: `eval_results/v3d_cross_class_discrimination_96gt.json`.
  - Mẫu mã gốc (Prototype origin): Đoạn mã này được sao chép trực tiếp từ tệp runner thử nghiệm ngoại tuyến `training/experiments_v3d/run_chip_shallow_recovery_audit.py` (dòng 314-347).

### 2. Bằng chứng mã nguồn chứng minh sự sai khác cốt lõi [VERIFIED]
Dưới đây là đối chiếu chi tiết giữa đoạn mã thực tế đã chạy trong script cũ và mã nguồn Production thực thụ:

```python
# ==============================================================================
# ĐOẠN MÃ ĐÃ THỰC THI TRONG SCRIPT CŨ (scratch/audit_cross_class_discrimination_96gt.py:146-175)
# ==============================================================================
# 1. Chỉ dùng 3 Expert (Crack, Chip, Stain), bỏ qua hoàn toàn OtherExpert:
sorted_scores = sorted([("CRACK", ck_plt), ("CHIP", cp_plt), ("STAIN", st_plt)], key=lambda x: x[1], reverse=True)

# 2. Luật Level 1 gộp thêm điều kiện khoảng cách điểm < 0.05:
active = sum(1 for _, s in sorted_scores if s >= 0.50)
if active >= 3 or (active == 2 and abs(top1_sc - top2_sc) < 0.05):
    verd = "NEEDS_HUMAN_REVIEW"; cat = "COMPLEX_MULTI_DEFECT"

# 3. Luật Level 2 dùng ngưỡng 0.50 (thay vì 0.60 của Production):
elif ck_plt >= 0.50 and cp_plt >= 0.50: ...

# 4. Luật Level 5 dùng margin 0.10 (thay vì 0.15 của Production):
elif top1_sc > 0.50 and (top1_sc - top2_sc) >= 0.10: ...

# 5. Luật Level 6 tạo ra nhãn POSSIBLE_*:
elif top1_sc >= 0.40:
    verd = "NEEDS_HUMAN_REVIEW"; cat = f"POSSIBLE_{top1_cls}"

# 6. Luật Level 7 đẩy toàn bộ top1 < 0.40 về NORMAL:
else:
    verd = "NORMAL"; cat = "NORMAL"
```

Đoạn mã trên hoàn toàn khác biệt với cấu trúc phân tầng và điều kiện của lớp `EvidenceConsensusEngine` trong `v3/fusion/consensus.py`.

---

## MỤC 2: CÂY QUYẾT ĐỊNH CONSENSUS PRODUCTION CHÍNH XÁC (PRODUCTION CONSENSUS TREE)

Bảng duy nhất mô tả chính xác 100% mã nguồn thực tế tại [v3/fusion/consensus.py:117-173](file:///C:/Users/Admin/Documents/Module4_AIReturn/v3/fusion/consensus.py#L117-L173):

| Level | Điều kiện chính xác trong mã nguồn | Nhãn trả về (`assigned_category`) | Trạng thái (`status`) |
| :---: | :--- | :--- | :---: |
| **Level 1** | `len(high_branches) >= 3`<br>*(với `high_branches = [k for k, v in fused_scores.items() if v >= 0.50]` trên cả 4 nhánh: crack, chip, stain, other)* | `COMPLEX_MULTI_DEFECT` | `NEEDS_HUMAN_REVIEW` |
| **Level 2** | `len(high_phys_branches) >= 2`<br>*(với `high_phys_branches = [k for k in ['crack','chip','stain'] if fused_scores[k] >= 0.60]`)* | • `CHIP_WITH_FRACTURE` (nếu có crack & chip)<br>• `DISCOLORED_CRACK` (nếu có crack & stain)<br>• `CONTAMINATED_CHIP` (nếu có chip & stain) | `CONFIRMED_DEFECT` |
| **Level 3** | `any(fused_scores[c] >= 0.50 for c in phys) and fused_scores['other'] >= 0.50` | `CRACK` / `CHIP` / `STAIN`<br>*(kèm ghi chú `note = 'WITH_SURFACE_ANOMALY'`)* | `CONFIRMED_DEFECT` |
| **Level 4** | `score_gap < 0.15 and top1_score >= 0.40`<br>*(khoảng cách giữa 2 điểm cao nhất bất kỳ trong 4 nhánh < 0.15)* | `AMBIGUOUS_EVIDENCE` | `NEEDS_HUMAN_REVIEW` |
| **Level 5** | `top1_score >= 0.50 and score_gap >= 0.15 and top1_name in phys_classes` | `CRACK` / `CHIP` / `STAIN`<br>*(chữ hoa tên lớp vật lý có điểm cao nhất)* | `CONFIRMED_DEFECT` |
| **Level 6** | `fused_scores['other'] >= 0.60 and max(fused_scores[c] for c in phys) < 0.35` | `UNKNOWN_HIGH_ANOMALY` | `NEEDS_HUMAN_REVIEW` |
| **Level 7A** | `a_total >= 0.35 or top1_score >= 0.35` | `UNCERTAIN_LOW_CONFIDENCE` | `NEEDS_HUMAN_REVIEW` |
| **Level 7B** | `else` *(tức `a_total < 0.35 and all fused_scores < 0.35`)* | `NORMAL` | `NORMAL` |
| **Fail-Safe** | `alignment_status == 'ALIGNMENT_DEGRADED' and status == 'CONFIRMED_DEFECT'` | Giữ nguyên nhãn | Hạ cấp thành `NEEDS_HUMAN_REVIEW` |

---

## MỤC 3: GIẢI QUYẾT TRIỆT ĐỂ CÁC MÂU THUẪN ĐÃ PHÁT HIỆN (CONTRADICTION AUDIT)

### 1. Mâu thuẫn A — Trường hợp `B10_02_back_chip_01` [VERIFIED]
Trace thực thi chi tiết của `B10_02_back_chip_01` khi chạy qua đúng Pipeline Production:
```json
{
  "gt_id": "B10_02_back_chip_01",
  "candidate_id": "PROP_0322",
  "A_total": 5.215,
  "raw_scores": {
    "crack": 0.0382,
    "chip": 0.4081,
    "stain": 0.0506,
    "other": 0.5405
  },
  "platt_scores": {
    "crack": 0.0589,
    "chip": 0.3655,
    "stain": 0.0632,
    "other": 0.5605
  },
  "fused_scores": {
    "crack": 0.0589,
    "chip": 0.3655,
    "stain": 0.0632,
    "other": 0.5605
  },
  "sorted_all": [
    [
      "other",
      0.5605
    ],
    [
      "chip",
      0.3655
    ],
    [
      "stain",
      0.0632
    ],
    [
      "crack",
      0.0589
    ]
  ],
  "top1_score": 0.5605,
  "score_gap": 0.195,
  "triggered_level": "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE",
  "assigned_category": "UNCERTAIN_LOW_CONFIDENCE",
  "final_status": "NEEDS_HUMAN_REVIEW",
  "candidate_match": "IoU=0.772, Cov=0.895"
}
```

**Kết luận kiểm định:**
- **Candidate ID:** `PROP_0322` (IoU = 0.772, Coverage = 0.895 với GT).
- **Năng lượng bất thường:** `A_total = 5.215` (rất cao, vượt xa ngưỡng 0.35).
- **Điểm số 4 chuyên gia:** Crack = 0.0589, Chip = 0.3655, Stain = 0.0632, Other = 0.5605.
- **Top 1:** `other` (0.5605), Top 2: `chip` (0.3655), Score Gap = 0.195.
- **Level kích hoạt thực tế:** `LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE`.
- **Nhãn trả về:** `UNCERTAIN_LOW_CONFIDENCE`.
- **Trạng thái thực tế:** `NEEDS_HUMAN_REVIEW` (**KHÔNG PHẢI NORMAL!**).
- **Truy nguyên nguồn gốc lỗi:** Kết quả `NORMAL` trước đây hoàn toàn bắt nguồn từ việc script offline áp dụng quy tắc `elif top1_sc >= 0.40: Review, else: NORMAL`. Khi đó, script offline bỏ qua điểm `Other` (hardcode 0.0526), và lấy Top 1 là `chip = 0.3655 < 0.40`, do đó bị rơi vào nhánh `else: NORMAL` của script offline! Trong mã nguồn Production, do `A_total = 5.215 >= 0.35` và `top1 = 0.5605 >= 0.35`, ca này thỏa mãn L7A và được giữ lại ở trạng thái `NEEDS_HUMAN_REVIEW`.

### 2. Mâu thuẫn B — 35 trường hợp `COMPLEX_MULTI_DEFECT` [VERIFIED]
Kiểm tra toàn bộ 35 trường hợp từng bị gán nhãn `COMPLEX_MULTI_DEFECT` trong script cũ bằng Consensus Production:

{cm_table_md}


**Kết luận kiểm định:**
- **32 / 35 trường hợp** thực sự thỏa mãn Level 1 Production (`len(high_branches) >= 3` với các nhánh $\ge 0.50$ trong số Crack, Chip, Stain, Other).
- **3 / 35 trường hợp** (`B10_03_left_crack_00`, `B14_04_right_crack_00`, `B14_04_right_chip_01`) **KHÔNG THỎA MÃN Level 1 Production**. Chúng chỉ có 2 nhánh đạt ngưỡng $\ge 0.50$ (Crack & Chip đạt $pprox 0.51 - 0.55$) và có `score_gap < 0.05`. Dưới Consensus Production, 3 ca này rơi vào **`LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION`** với nhãn **`AMBIGUOUS_EVIDENCE`**.
- Script offline cũ đã gộp sai 3 ca này vào Complex Multi do đưa thêm biểu thức `(active == 2 and abs(top1_sc - top2_sc) < 0.05)` vào điều kiện Level 1.

### 3. Mâu thuẫn C — Đối chiếu hai phiên bản mô tả cây quyết định [VERIFIED]
- Cây quyết định trong **Mục 3** của báo cáo trước (với các ngưỡng 0.50, 0.05, 0.10, và nhãn `POSSIBLE_*`) là **cây quyết định của script ngoại tuyến**, không phải Production.
- Cây quyết định trong **Mục 5** (với các ngưỡng 0.60, 0.15, 0.35, và nhãn `AMBIGUOUS_EVIDENCE`, `UNCERTAIN_LOW_CONFIDENCE`) là **cây quyết định Production thực sự** trong `v3/fusion/consensus.py`.
- **Xác nhận:** Đây là hai thuật toán phân tầng khác nhau hoàn toàn, không phải hai chế độ cấu hình và không phải lỗi hành văn.

### 4. Mâu thuẫn D — Danh sách nhãn thực tế của Production Consensus [VERIFIED]
Mã nguồn Consensus Production (`v3/fusion/consensus.py`) chỉ có thể trả về đúng **11 nhãn** sau:
1. `CRACK` (Level 3 hoặc Level 5)
2. `CHIP` (Level 3 hoặc Level 5)
3. `STAIN` (Level 3 hoặc Level 5)
4. `CHIP_WITH_FRACTURE` (Level 2: crack + chip)
5. `DISCOLORED_CRACK` (Level 2: crack + stain - *chú ý: Production dùng tên này, KHÔNG dùng `CONTAMINATED_CRACK`*)
6. `CONTAMINATED_CHIP` (Level 2: chip + stain)
7. `COMPLEX_MULTI_DEFECT` (Level 1)
8. `AMBIGUOUS_EVIDENCE` (Level 4)
9. `UNKNOWN_HIGH_ANOMALY` (Level 6)
10. `UNCERTAIN_LOW_CONFIDENCE` (Level 7A)
11. `NORMAL` (Level 7B)

> [!IMPORTANT]
> Các nhãn `POSSIBLE_CRACK`, `POSSIBLE_CHIP`, `POSSIBLE_STAIN`, và `CONTAMINATED_CRACK` **hoàn toàn không tồn tại** trong mã nguồn `v3/fusion/consensus.py`.

---

## MỤC 4: BẢNG DỮ LIỆU TÁI LẬP 96 GROUND TRUTH BẰNG CONSENSUS PRODUCTION (REPLAY TABLE)

Quy tắc ghép candidate: $\text{IoU} \ge 0.15 \lor \text{Coverage} \ge 0.50$. Nếu có nhiều candidate thỏa mãn, chọn candidate có IoU cao nhất.

| STT | GT_ID | GT_Class | Candidate_ID | Crack_Score | Chip_Score | Stain_Score | Other_Score | A_total | Top1_Score | Score_Gap | Triggered_Level | Assigned_Category | Final_Status | Candidate_Match |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :---: | :--- |
| 1 | `B1_01_front_crack_00` | CRACK | `PROP_0001` | 0.9443 | 0.4536 | 0.0777 | 0.0513 | 71.201 | 0.9443 | 0.4907 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.800, Cov=1.000 |
| 2 | `B1_01_front_crack_01` | CRACK | `PROP_0242` | 0.8730 | 0.5000 | 0.0629 | 0.0765 | 9.201 | 0.8730 | 0.3730 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.340, Cov=0.956 |
| 3 | `B1_01_front_chip_00` | CHIP | `PROP_0003` | 0.5343 | 0.4536 | 0.1026 | 0.1557 | 5.049 | 0.5343 | 0.0807 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.756, Cov=0.756 |
| 4 | `B1_01_front_chip_01` | CHIP | `PROP_1371` | 0.0595 | 0.5000 | 0.0666 | 0.4273 | 4.418 | 0.5000 | 0.0727 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.846, Cov=0.889 |
| 5 | `B1_01_front_stain_00` | STAIN | `PROP_1001` | 0.9249 | 0.5300 | 0.8336 | 0.0500 | 48.459 | 0.9249 | 0.0913 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.922, Cov=1.000 |
| 6 | `B1_01_front_stain_01` | STAIN | `PROP_1129` | 0.4882 | 0.3834 | 0.0629 | 0.2104 | 27.612 | 0.4882 | 0.1048 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.726, Cov=1.000 |
| 7 | `B1_02_back_crack_00` | CRACK | `PROP_1018` | 0.9429 | 0.5000 | 0.7183 | 0.0490 | 73.628 | 0.9429 | 0.2246 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.856, Cov=1.000 |
| 8 | `B1_02_back_crack_01` | CRACK | `PROP_0661` | 0.9418 | 0.5000 | 0.7572 | 0.0490 | 45.707 | 0.9418 | 0.1846 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.886, Cov=1.000 |
| 9 | `B1_02_back_chip_00` | CHIP | `PROP_0700` | 0.0548 | 0.4999 | 0.0666 | 0.4376 | 3.250 | 0.4999 | 0.0623 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.741, Cov=0.956 |
| 10 | `B1_02_back_chip_01` | CHIP | `PROP_1705` | 0.5178 | 0.2843 | 0.1143 | 0.1996 | 19.387 | 0.5178 | 0.2335 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.814, Cov=0.857 |
| 11 | `B1_02_back_stain_00` | STAIN | `PROP_1224` | 0.5655 | 0.5150 | 0.8369 | 0.0633 | 34.256 | 0.8369 | 0.2714 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.913, Cov=0.970 |
| 12 | `B1_02_back_stain_01` | STAIN | `PROP_1566` | 0.5493 | 0.5744 | 0.7993 | 0.0654 | 32.763 | 0.7993 | 0.2249 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.895, Cov=0.945 |
| 13 | `B1_03_left_crack_00` | CRACK | `PROP_0295` | 0.9379 | 0.5000 | 0.1042 | 0.0532 | 70.483 | 0.9379 | 0.4379 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.901, Cov=1.000 |
| 14 | `B1_03_left_crack_01` | CRACK | `PROP_0421` | 0.9409 | 0.5000 | 0.0853 | 0.0523 | 61.210 | 0.9409 | 0.4409 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.890, Cov=1.000 |
| 15 | `B1_03_left_chip_00` | CHIP | `PROP_1246` | 0.6996 | 0.2843 | 0.1582 | 0.1297 | 19.681 | 0.6996 | 0.4153 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.862, Cov=0.929 |
| 16 | `B1_03_left_chip_01` | CHIP | `PROP_0001` | 0.6750 | 0.3456 | 0.0938 | 0.1429 | 4.929 | 0.6750 | 0.3294 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.755, Cov=0.755 |
| 17 | `B1_03_left_stain_00` | STAIN | `PROP_0230` | 0.9229 | 0.5150 | 0.8289 | 0.0502 | 45.271 | 0.9229 | 0.0940 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.952, Cov=0.987 |
| 18 | `B1_03_left_stain_01` | STAIN | `PROP_0866` | 0.7117 | 0.5150 | 0.8146 | 0.0607 | 31.935 | 0.8146 | 0.1029 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.819, Cov=0.984 |
| 19 | `B1_04_right_crack_00` | CRACK | `PROP_0911` | 0.9401 | 0.5000 | 0.0879 | 0.0526 | 54.119 | 0.9401 | 0.4401 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.870, Cov=1.000 |
| 20 | `B1_04_right_crack_01` | CRACK | `PROP_0001` | 0.9406 | 0.4536 | 0.0926 | 0.0527 | 39.151 | 0.9406 | 0.4870 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.700, Cov=1.000 |
| 21 | `B1_04_right_chip_00` | CHIP | `PROP_0602` | 0.0552 | 0.5000 | 0.0710 | 0.4283 | 3.799 | 0.5000 | 0.0717 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.549, Cov=0.595 |
| 22 | `B1_04_right_chip_01` | CHIP | `PROP_1662` | 0.8751 | 0.2843 | 0.0879 | 0.0841 | 20.420 | 0.8751 | 0.5908 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.720, Cov=0.903 |
| 23 | `B1_04_right_stain_00` | STAIN | `PROP_0937` | 0.8999 | 0.5150 | 0.8063 | 0.0523 | 12.687 | 0.8999 | 0.0936 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.806, Cov=1.000 |
| 24 | `B1_04_right_stain_01` | STAIN | `PROP_0967` | 0.9257 | 0.5000 | 0.8272 | 0.0501 | 47.523 | 0.9257 | 0.0985 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.858, Cov=0.989 |
| 25 | `B10_01_front_crack_00` | CRACK | `PROP_0354` | 0.9395 | 0.5000 | 0.0905 | 0.0528 | 79.602 | 0.9395 | 0.4395 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.886, Cov=1.000 |
| 26 | `B10_01_front_crack_01` | CRACK | `PROP_0337` | 0.0614 | 0.4536 | 0.0632 | 0.4718 | 6.267 | 0.4718 | 0.0182 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.682, Cov=0.788 |
| 27 | `B10_01_front_chip_00` | CHIP | `PROP_0334` | 0.0569 | 0.4720 | 0.0632 | 0.4651 | 4.020 | 0.4720 | 0.0069 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.848, Cov=1.000 |
| 28 | `B10_01_front_chip_01` | CHIP | `PROP_2334` | 0.7697 | 0.4204 | 0.1022 | 0.1049 | 11.405 | 0.7697 | 0.3493 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.814, Cov=0.833 |
| 29 | `B10_01_front_stain_00` | STAIN | `PROP_0374` | 0.9135 | 0.5000 | 0.8368 | 0.0508 | 13.708 | 0.9135 | 0.0767 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.951, Cov=0.973 |
| 30 | `B10_01_front_stain_01` | STAIN | `PROP_0459` | 0.9210 | 0.5300 | 0.8382 | 0.0502 | 16.239 | 0.9210 | 0.0828 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.963, Cov=0.977 |
| 31 | `B10_02_back_crack_00` | CRACK | `PROP_0002` | 0.9416 | 0.4966 | 0.7434 | 0.0491 | 61.178 | 0.9416 | 0.1982 | `LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN` | `DISCOLORED_CRACK` | **CONFIRMED_DEFECT** | IoU=0.841, Cov=1.000 |
| 32 | `B10_02_back_crack_01` | CRACK | `PROP_0337` | 0.9344 | 0.5000 | 0.0759 | 0.0551 | 78.008 | 0.9344 | 0.4344 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.796, Cov=1.000 |
| 33 | `B10_02_back_chip_00` | CHIP | `PROP_0015` | 0.1586 | 0.4536 | 0.4557 | 0.1561 | 39.698 | 0.4557 | 0.0021 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.786, Cov=0.786 |
| 34 | `B10_02_back_chip_01` | CHIP | `PROP_0322` | 0.0589 | 0.3655 | 0.0632 | 0.5605 | 5.215 | 0.5605 | 0.1950 | `LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE` | `UNCERTAIN_LOW_CONFIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.772, Cov=0.895 |
| 35 | `B10_02_back_stain_00` | STAIN | `PROP_1050` | 0.9408 | 0.5000 | 0.8419 | 0.0486 | 57.187 | 0.9408 | 0.0989 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.971, Cov=0.983 |
| 36 | `B10_02_back_stain_01` | STAIN | `PROP_1036` | 0.8583 | 0.5744 | 0.0649 | 0.0765 | 24.792 | 0.8583 | 0.2839 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.809, Cov=1.000 |
| 37 | `B10_03_left_crack_00` | CRACK | `PROP_0963` | 0.5171 | 0.5000 | 0.0708 | 0.1627 | 10.946 | 0.5171 | 0.0171 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.945, Cov=0.970 |
| 38 | `B10_03_left_crack_01` | CRACK | `PROP_0001` | 0.9439 | 0.7109 | 0.6980 | 0.0484 | 31.912 | 0.9439 | 0.2330 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.925, Cov=1.000 |
| 39 | `B10_03_left_chip_00` | CHIP | `PROP_0839` | 0.0601 | 0.5150 | 0.2166 | 0.2714 | 4.833 | 0.5150 | 0.2436 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CHIP` | **CONFIRMED_DEFECT** | IoU=0.846, Cov=0.979 |
| 40 | `B10_03_left_chip_01` | CHIP | `PROP_0013` | 0.7637 | 0.8598 | 0.2764 | 0.0595 | 3.865 | 0.8598 | 0.0961 | `LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP` | `CHIP_WITH_FRACTURE` | **CONFIRMED_DEFECT** | IoU=0.761, Cov=0.783 |
| 41 | `B10_03_left_stain_00` | STAIN | `PROP_1199` | 0.9202 | 0.5150 | 0.8303 | 0.0504 | 12.140 | 0.9202 | 0.0899 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.899, Cov=0.973 |
| 42 | `B10_03_left_stain_01` | STAIN | `PROP_0948` | 0.8723 | 0.5449 | 0.6529 | 0.0573 | 6.307 | 0.8723 | 0.2194 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.878, Cov=0.950 |
| 43 | `B10_04_right_crack_00` | CRACK | `PROP_0002` | 0.9342 | 0.8598 | 0.7436 | 0.0484 | 22.991 | 0.9342 | 0.0744 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.895, Cov=1.000 |
| 44 | `B10_04_right_crack_01` | CRACK | `PROP_1115` | 0.9414 | 0.5000 | 0.1154 | 0.0518 | 84.008 | 0.9414 | 0.4414 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.889, Cov=1.000 |
| 45 | `B10_04_right_chip_00` | CHIP | `PROP_1126` | 0.0628 | 0.5000 | 0.8204 | 0.0914 | 7.654 | 0.8204 | 0.3204 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.704, Cov=1.000 |
| 46 | `B10_04_right_chip_01` | CHIP | `PROP_0789` | 0.0607 | 0.5000 | 0.8121 | 0.0941 | 27.945 | 0.8121 | 0.3121 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.829, Cov=0.933 |
| 47 | `B10_04_right_stain_00` | STAIN | `PROP_0847` | 0.2247 | 0.5744 | 0.8692 | 0.0661 | 25.137 | 0.8692 | 0.2948 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.806, Cov=0.876 |
| 48 | `B10_04_right_stain_01` | STAIN | `PROP_1004` | 0.6754 | 0.5300 | 0.8615 | 0.0580 | 27.805 | 0.8615 | 0.1861 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.757, Cov=0.918 |
| 49 | `B14_01_front_crack_00` | CRACK | `PROP_1775` | 0.9386 | 0.5000 | 0.7669 | 0.0493 | 39.794 | 0.9386 | 0.1717 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.500, Cov=1.000 |
| 50 | `B14_01_front_crack_01` | CRACK | `PROP_2321` | 0.9317 | 0.5000 | 0.7617 | 0.0502 | 14.948 | 0.9317 | 0.1700 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.543, Cov=1.000 |
| 51 | `B14_01_front_chip_00` | CHIP | `PROP_1527` | 0.0560 | 0.5000 | 0.8126 | 0.0948 | 66.565 | 0.8126 | 0.3126 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.303, Cov=1.000 |
| 52 | `B14_01_front_chip_01` | CHIP | `PROP_2503` | 0.0541 | 0.5000 | 0.6176 | 0.1457 | 68.478 | 0.6176 | 0.1176 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.509, Cov=1.000 |
| 53 | `B14_01_front_stain_00` | STAIN | `PROP_2634` | 0.7694 | 0.5300 | 0.7864 | 0.0597 | 18.715 | 0.7864 | 0.0170 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.215, Cov=1.000 |
| 54 | `B14_01_front_stain_01` | STAIN | `PROP_1487` | 0.9136 | 0.6318 | 0.8332 | 0.0503 | 24.219 | 0.9136 | 0.0804 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.764, Cov=0.969 |
| 55 | `B14_02_back_crack_00` | CRACK | `PROP_1656` | 0.9375 | 0.5000 | 0.7633 | 0.0495 | 58.958 | 0.9375 | 0.1742 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.888, Cov=1.000 |
| 56 | `B14_02_back_crack_01` | CRACK | `NONE` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000 | 0.0000 | 0.0000 | `PROPOSAL_QUOTA_MISSED` | `NORMAL` | **NORMAL** | IoU=0.000, Cov=0.000 |
| 57 | `B14_02_back_chip_00` | CHIP | `PROP_2628` | 0.0621 | 0.5000 | 0.8766 | 0.0755 | 22.287 | 0.8766 | 0.3766 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.753, Cov=1.000 |
| 58 | `B14_02_back_chip_01` | CHIP | `PROP_0021` | 0.4756 | 0.2370 | 0.0708 | 0.2690 | 17.200 | 0.4756 | 0.2066 | `LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE` | `UNCERTAIN_LOW_CONFIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.525, Cov=0.772 |
| 59 | `B14_02_back_stain_00` | STAIN | `PROP_3149` | 0.8240 | 0.6457 | 0.8257 | 0.0542 | 17.088 | 0.8257 | 0.0017 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.579, Cov=0.982 |
| 60 | `B14_02_back_stain_01` | STAIN | `PROP_1039` | 0.9231 | 0.5000 | 0.8253 | 0.0503 | 56.467 | 0.9231 | 0.0978 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.714, Cov=1.000 |
| 61 | `B14_03_left_crack_00` | CRACK | `PROP_0760` | 0.8491 | 0.5000 | 0.0629 | 0.0835 | 16.049 | 0.8491 | 0.3491 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.906, Cov=1.000 |
| 62 | `B14_03_left_crack_01` | CRACK | `PROP_0661` | 0.9433 | 0.5000 | 0.0681 | 0.0516 | 73.605 | 0.9433 | 0.4433 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.902, Cov=1.000 |
| 63 | `B14_03_left_chip_00` | CHIP | `PROP_0831` | 0.0524 | 0.5000 | 0.0685 | 0.4394 | 9.217 | 0.5000 | 0.0606 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.765, Cov=0.929 |
| 64 | `B14_03_left_chip_01` | CHIP | `PROP_0714` | 0.0524 | 0.4991 | 0.0685 | 0.4401 | 7.222 | 0.4991 | 0.0590 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.682, Cov=1.000 |
| 65 | `B14_03_left_stain_00` | STAIN | `PROP_0750` | 0.9300 | 0.5000 | 0.8416 | 0.0495 | 43.453 | 0.9300 | 0.0884 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.984, Cov=0.984 |
| 66 | `B14_03_left_stain_01` | STAIN | `PROP_0493` | 0.9470 | 0.5150 | 0.8413 | 0.0480 | 50.471 | 0.9470 | 0.1057 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.950, Cov=1.000 |
| 67 | `B14_04_right_crack_00` | CRACK | `PROP_0984` | 0.5286 | 0.5000 | 0.0630 | 0.1639 | 12.402 | 0.5286 | 0.0286 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.877, Cov=1.000 |
| 68 | `B14_04_right_crack_01` | CRACK | `PROP_0553` | 0.0991 | 0.5000 | 0.1329 | 0.2923 | 10.403 | 0.5000 | 0.2077 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CHIP` | **CONFIRMED_DEFECT** | IoU=0.912, Cov=0.988 |
| 69 | `B14_04_right_chip_00` | CHIP | `PROP_0691` | 0.0532 | 0.4990 | 0.0765 | 0.4241 | 5.205 | 0.4990 | 0.0749 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.788, Cov=0.952 |
| 70 | `B14_04_right_chip_01` | CHIP | `PROP_0018` | 0.5315 | 0.5525 | 0.0761 | 0.1448 | 19.204 | 0.5525 | 0.0210 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.661, Cov=0.819 |
| 71 | `B14_04_right_stain_00` | STAIN | `PROP_1018` | 0.4159 | 0.0706 | 0.0705 | 0.4717 | 23.617 | 0.4717 | 0.0558 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.917, Cov=1.000 |
| 72 | `B14_04_right_stain_01` | STAIN | `PROP_0630` | 0.5064 | 0.0713 | 0.7857 | 0.0982 | 30.053 | 0.7857 | 0.2793 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.902, Cov=1.000 |
| 73 | `B5_01_front_crack_00` | CRACK | `PROP_0001` | 0.9426 | 0.4536 | 0.6837 | 0.0492 | 80.805 | 0.9426 | 0.2589 | `LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN` | `DISCOLORED_CRACK` | **CONFIRMED_DEFECT** | IoU=0.795, Cov=1.000 |
| 74 | `B5_01_front_crack_01` | CRACK | `PROP_0001` | 0.9463 | 0.4536 | 0.7568 | 0.0484 | 80.005 | 0.9463 | 0.1895 | `LEVEL_2_DUAL_PHYSICAL_CRACK_STAIN` | `DISCOLORED_CRACK` | **CONFIRMED_DEFECT** | IoU=0.680, Cov=1.000 |
| 75 | `B5_01_front_chip_00` | CHIP | `PROP_0001` | 0.6564 | 0.3050 | 0.1090 | 0.1512 | 6.867 | 0.6564 | 0.3514 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.757, Cov=0.757 |
| 76 | `B5_01_front_chip_01` | CHIP | `PROP_1551` | 0.0595 | 0.5150 | 0.7882 | 0.0991 | 9.899 | 0.7882 | 0.2732 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.186, Cov=1.000 |
| 77 | `B5_01_front_stain_00` | STAIN | `PROP_1539` | 0.7439 | 0.5000 | 0.7907 | 0.0612 | 32.075 | 0.7907 | 0.0468 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.396, Cov=1.000 |
| 78 | `B5_01_front_stain_01` | STAIN | `PROP_1851` | 0.9180 | 0.5000 | 0.7801 | 0.0514 | 15.445 | 0.9180 | 0.1379 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.247, Cov=1.000 |
| 79 | `B5_02_back_crack_00` | CRACK | `PROP_0001` | 0.9455 | 0.7109 | 0.1397 | 0.0493 | 78.010 | 0.9455 | 0.2346 | `LEVEL_2_DUAL_PHYSICAL_CRACK_CHIP` | `CHIP_WITH_FRACTURE` | **CONFIRMED_DEFECT** | IoU=0.853, Cov=1.000 |
| 80 | `B5_02_back_crack_01` | CRACK | `PROP_0514` | 0.9411 | 0.5000 | 0.7594 | 0.0491 | 52.334 | 0.9411 | 0.1817 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.423, Cov=1.000 |
| 81 | `B5_02_back_chip_00` | CHIP | `PROP_0304` | 0.0701 | 0.5000 | 0.7735 | 0.1020 | 16.571 | 0.7735 | 0.2735 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.053, Cov=1.000 |
| 82 | `B5_02_back_chip_01` | CHIP | `PROP_1011` | 0.0573 | 0.5000 | 0.8428 | 0.0861 | 4.817 | 0.8428 | 0.3428 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `STAIN` | **CONFIRMED_DEFECT** | IoU=0.316, Cov=0.316 |
| 83 | `B5_02_back_stain_00` | STAIN | `PROP_1194` | 0.8185 | 0.5000 | 0.5790 | 0.0650 | 15.564 | 0.8185 | 0.2395 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.315, Cov=1.000 |
| 84 | `B5_02_back_stain_01` | STAIN | `PROP_1185` | 0.9445 | 0.5000 | 0.7939 | 0.0485 | 34.619 | 0.9445 | 0.1506 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.352, Cov=0.973 |
| 85 | `B5_03_left_crack_00` | CRACK | `PROP_0343` | 0.9443 | 0.5000 | 0.0681 | 0.0512 | 75.611 | 0.9443 | 0.4443 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.870, Cov=1.000 |
| 86 | `B5_03_left_crack_01` | CRACK | `PROP_0550` | 0.9397 | 0.5000 | 0.0681 | 0.0531 | 78.005 | 0.9397 | 0.4397 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.866, Cov=1.000 |
| 87 | `B5_03_left_chip_00` | CHIP | `PROP_1334` | 0.8581 | 0.4536 | 0.0682 | 0.0829 | 20.822 | 0.8581 | 0.4045 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.919, Cov=0.972 |
| 88 | `B5_03_left_chip_01` | CHIP | `PROP_0001` | 0.5553 | 0.4215 | 0.1091 | 0.1552 | 9.269 | 0.5553 | 0.1338 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.743, Cov=0.758 |
| 89 | `B5_03_left_stain_00` | STAIN | `PROP_0815` | 0.9443 | 0.5000 | 0.8344 | 0.0483 | 51.775 | 0.9443 | 0.1099 | `LEVEL_1_COMPLEX_MULTI_DEFECT` | `COMPLEX_MULTI_DEFECT` | **NEEDS_HUMAN_REVIEW** | IoU=0.964, Cov=0.964 |
| 90 | `B5_03_left_stain_01` | STAIN | `PROP_0930` | 0.8489 | 0.5000 | 0.0711 | 0.0825 | 26.406 | 0.8489 | 0.3489 | `LEVEL_5_DOMINANT_SINGLE_DEFECT` | `CRACK` | **CONFIRMED_DEFECT** | IoU=0.872, Cov=1.000 |
| 91 | `B5_04_right_crack_00` | CRACK | `PROP_0796` | 0.0805 | 0.5000 | 0.0624 | 0.3981 | 8.231 | 0.5000 | 0.1019 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.162, Cov=0.169 |
| 92 | `B5_04_right_crack_01` | CRACK | `PROP_0680` | 0.0805 | 0.5000 | 0.0632 | 0.3967 | 7.286 | 0.5000 | 0.1033 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.774, Cov=0.973 |
| 93 | `B5_04_right_chip_00` | CHIP | `PROP_0631` | 0.0548 | 0.5000 | 0.0685 | 0.4339 | 4.578 | 0.5000 | 0.0661 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.831, Cov=1.000 |
| 94 | `B5_04_right_chip_01` | CHIP | `PROP_1023` | 0.4659 | 0.3489 | 0.0725 | 0.2230 | 13.528 | 0.4659 | 0.1170 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.724, Cov=0.863 |
| 95 | `B5_04_right_stain_00` | STAIN | `PROP_0626` | 0.6116 | 0.5597 | 0.0662 | 0.1304 | 28.403 | 0.6116 | 0.0519 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.861, Cov=0.981 |
| 96 | `B5_04_right_stain_01` | STAIN | `PROP_0827` | 0.6285 | 0.5744 | 0.0629 | 0.1255 | 27.606 | 0.6285 | 0.0541 | `LEVEL_4_AMBIGUOUS_SCORE_CONTRADICTION` | `AMBIGUOUS_EVIDENCE` | **NEEDS_HUMAN_REVIEW** | IoU=0.914, Cov=0.980 |

---

## MỤC 5: TÍNH LẠI TOÀN BỘ CHỈ SỐ TỪ KẾT QUẢ REPLAY THỰC TẾ (RECOMPUTED METRICS)

### 1. Ma trận nhầm lẫn thực tế theo Consensus Production

| True Class | `CRACK` | `CHIP` | `STAIN` | `CHIP_WITH_FRACTURE` | `DISCOLORED_CRACK` | `CONTAMINATED_CHIP` | `COMPLEX_MULTI_DEFECT` | `AMBIGUOUS_EVIDENCE` | `UNCERTAIN_LOW_CONFIDENCE` | `NORMAL` | Tổng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRACK** ($N=32$) | **13** | 1 | 0 | 1 | 3 | 0 | 8 | 5 | 0 | 1 | 32 |
| **CHIP** ($N=32$) | 7 | **1** | 7 | 1 | 0 | 0 | 0 | 14 | 2 | 0 | 32 |
| **STAIN** ($N=32$) | 2 | 0 | **2** | 0 | 0 | 0 | 24 | 4 | 0 | 0 | 32 |
| **Tổng cộng** | 22 | 2 | 9 | 2 | 3 | 0 | 32 | 23 | 2 | 1 | 96 |

### 2. Chỉ số A — Exact-Class Recall [VERIFIED]
Quy tắc: Chỉ tính là Đúng khi nhãn `assigned_category` trùng khớp tuyệt đối với lớp của GT (`CRACK`, `CHIP`, `STAIN`). Các nhãn lai (`CHIP_WITH_FRACTURE`, `DISCOLORED_CRACK`) hoặc nhãn nghi vấn (`AMBIGUOUS_EVIDENCE`, `COMPLEX_MULTI_DEFECT`, `UNCERTAIN_LOW_CONFIDENCE`) bị tính là Sai:
- **CRACK Exact Recall:** 13 / 32 = **40.62%** (tăng mạnh so với 6.25% của script offline do L5 margin 0.15 bắt đúng 13 ca nứt vượt trội).
- **CHIP Exact Recall:** 1 / 32 = **3.12%**.
- **STAIN Exact Recall:** 2 / 32 = **6.25%**.
- **Macro Exact-Class Recall:** 16 / 96 = **16.67%** (so với 3.12% của script offline).

### 3. Chỉ số B — Family Recognition [VERIFIED]
Quy tắc ánh xạ công bố trước:
- **Crack Family:** `CRACK`, `CHIP_WITH_FRACTURE`, `DISCOLORED_CRACK`.
- **Chip Family:** `CHIP`, `CHIP_WITH_FRACTURE`, `CONTAMINATED_CHIP`.
- **Stain Family:** `STAIN`, `DISCOLORED_CRACK`, `CONTAMINATED_CHIP`.
- *Tuyệt đối không tính `COMPLEX_MULTI_DEFECT`, `AMBIGUOUS_EVIDENCE`, `UNKNOWN_HIGH_ANOMALY` hay `UNCERTAIN_LOW_CONFIDENCE` vào bất kỳ họ nào vì chúng không mang đặc trưng phân lớp đơn nhất.*

Kết quả tính toán:
- **Crack Family Recognition:** 13 + 1 + 3 = **17 / 32 (53.12%)**.
- **Chip Family Recognition:** 1 + 1 + 0 = **2 / 32 (6.25%)** (giảm so với báo cáo cũ vì 14 ca Chip bị rơi vào `AMBIGUOUS_EVIDENCE` và 7 ca bị gán sang `CRACK`).
- **Stain Family Recognition:** 2 + 0 + 0 = **2 / 32 (6.25%)** (giảm mạnh vì 24 ca vết ố bị gom vào `COMPLEX_MULTI_DEFECT` và 4 ca vào `AMBIGUOUS_EVIDENCE`).

### 4. Chỉ số C — Phân định trạng thái Quyết định (Decision Status) [VERIFIED]
- **CONFIRMED_DEFECT:** **38 / 96 (39.58%)** [Crack: 18, Chip: 16, Stain: 4].
- **NEEDS_HUMAN_REVIEW:** **57 / 96 (59.38%)** [Crack: 13, Chip: 16, Stain: 28].
- **NORMAL:** **1 / 96 (1.04%)** [Duy nhất `B14_02_back_crack_01` do trượt hạn ngạch Quota].

### 5. Chỉ số D — Đánh giá False Positive trên 5 ảnh Normal Development [VERIFIED]
Kết quả chạy lại trên 5 ảnh Normal Development (`intact_01_B1_front`, `intact_02_B1_back`, `intact_05_B5_front`, `intact_09_B14_front`, `intact_17_B22_front`):

{norm_table_md}


**Phát hiện bản chất kiến trúc trên Normal Benchmark:**
1. **Confirmed False Alarms:** **0 / 130 candidate (0.0%)**. Không có bất kỳ candidate nào bị xác nhận nhầm thành khuyết tật (`CONFIRMED_DEFECT`).
2. **Số ảnh Normal bị REJECT:** **0 / 5 (0.0%)**.
3. **Số ảnh Normal bị REVIEW:** **5 / 5 (100.0%)**.
4. **Số ảnh Normal PASS:** **0 / 5 (0.0%)**.
5. **Cơ chế dẫn đến 100% Review trên ảnh Normal:**
   - Trong ảnh Normal, cả 3 nhánh chuyên gia vật lý (Crack, Chip, Stain) đều có điểm số rất thấp ($S_{\text{phys}} < 0.35$).
   - Theo công thức `OtherExpert`, khi 3 nhánh vật lý thấp, tích triệt tiêu $(1 - S_{\text{cr}})(1 - S_{\text{ch}})(1 - S_{\text{st}}) \approx 1.0$.
   - Các candidate lọt vào Primary Quota có $A_{\text{total}} \ge 0.70$ kích hoạt `energy_factor \ge 0.50`, khiến điểm $S_{\text{other}} \ge 0.60$.
   - Tại `v3/fusion/consensus.py:157`, điều kiện Level 6:
     ```python
     elif fused_scores['other'] >= 0.60 and max(fused_scores[c] for c in phys_classes) < 0.35:
         assigned_category = 'UNKNOWN_HIGH_ANOMALY'
         status = 'NEEDS_HUMAN_REVIEW'
     ```
   - Do đó, **toàn bộ 130 candidates trên 5 ảnh Normal đều kích hoạt Level 6 và bị đưa vào hàng đợi REVIEW thủ công**.
   - *Lưu ý quan trọng:* Trong các script nghiên cứu offline trước đây, `OtherExpert` đã bị tắt hoặc bỏ qua Level 6, khiến các candidate này rơi xuống Level 7B để PASS. Nhưng trong **MÃ NGUỒN PRODUCTION THỰC SỰ**, Level 6 luôn kích hoạt khi có candidate năng lượng cao không rõ nguyên nhân.

---

## MỤC 6: ĐỐI SOÁT CHỈ SỐ PROPOSAL RECALL VÀ CONSENSUS DETECTION RECALL

Bảng đối soát riêng cho hai trường hợp đặc thù:

| GT_ID | GT_Class | Candidate Proposer Có Tạo Không? | Lọt Vào Primary Sau Quota/Ranking Không? | Lý Do Bị Loại / Không Khớp | Consensus Production Trả Về Trạng Thái Gì? | Có Thoát Khỏi NORMAL Không? |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| `B14_02_back_crack_01` | CRACK | **CÓ** (Tạo ở tầng Proposer) | **KHÔNG** | Bị loại ở Quota Manager do điểm năng lượng nổi bật không đủ cạnh tranh với top 26 candidate khác trong ảnh | `PROPOSAL_QUOTA_MISSED` (Không chuyển giao sang Expert) | **KHÔNG (Bị tính là NORMAL)** |
| `B10_02_back_chip_01` | CHIP | **CÓ** | **CÓ** (`PROP_0322`, IoU=0.772) | Không bị loại | `UNCERTAIN_LOW_CONFIDENCE` (Level 7A) -> `NEEDS_HUMAN_REVIEW` | **CÓ (Thoát NORMAL)** |


### Kết luận dứt điểm về 95/96 và 94/96 [VERIFIED]:
1. **Trong mã nguồn Consensus Production thực tế:**
   - **Primary Proposal / Quota Recall:** **95 / 96 (98.96%)** (chỉ mất `B14_02_back_crack_01` tại Quota Manager).
   - **Consensus Detection Recall (Thoát NORMAL):** **95 / 96 (98.96%)**.
   - **Độ sụt giảm do tầng Consensus Production: CHÍNH XÁC BẰNG 0.** Không có bất kỳ GT nào có candidate trong Primary Quota mà bị Consensus Production phán quyết thành `NORMAL`.
2. **Con số 94/96 trong báo cáo trước:**
   - Là **kết quả sai lệch phát sinh từ script offline** (`scratch/audit_cross_class_discrimination_96gt.py:173`), do script này tự ý áp dụng quy tắc gán `NORMAL` khi `top1 < 0.40`, làm mất oan `B10_02_back_chip_01`.
   - Consensus Production hoàn toàn **KHÔNG CÓ LỖI NÀY**.

---

## MỤC 7: XÁC MINH BẢO TOÀN HỆ THỐNG VÀ BẢN BĂM CRYPTOGRAPHIC SHA256

Xác nhận toàn vẹn tuyệt đối 100% của 7 tệp mã nguồn lõi trước và sau toàn bộ quá trình kiểm toán replay:

| STT | Tệp Mã Nguồn Lõi | SHA256 Ban Đầu | SHA256 Hiện Tại | Trạng Thái |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | **KHỚP 100%** |
| 2 | `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | **KHỚP 100%** |
| 3 | `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | **KHỚP 100%** |
| 4 | `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | **KHỚP 100%** |
| 5 | `v3/pipeline_v3.py` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | **KHỚP 100%** |
| 6 | `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | **KHỚP 100%** |
| 7 | `v3/proposal/quota_manager.py` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | **KHỚP 100%** |

---

## MỤC 8: KẾT LUẬN ĐÁNH GIÁ CUỐI CÙNG (FINAL SYSTEMIC ASSESSMENT)

Phân định trách nhiệm và nguyên nhân theo 3 mức độ xác thực khoa học:

1. **VERIFIED (Xác thực 100% bằng chứng trực tiếp):**
   - Kết quả 96 GT trong báo cáo trước bắt nguồn từ việc sử dụng nhầm một script ngoại tuyến (`audit_cross_class_discrimination_96gt.py`) mang logic đơn giản hóa của nhánh thử nghiệm ablation, chứ không phải Consensus Production.
   - Consensus Production thực tế trong `v3/fusion/consensus.py` đạt **Consensus Detection Recall = 95/96 (98.96%)**, không hề làm rớt `B10_02_back_chip_01` thành NORMAL.
   - Trách nhiệm của việc mất `B14_02_back_crack_01` thuộc về **Quota Manager** (loại candidate trước khi tới Expert), không thuộc về Expert hay Consensus.
   - Trên 5 ảnh Normal Development, Consensus Production thực tế đưa **100% candidate vào hàng đợi REVIEW** (thông qua Level 6 `ISOLATED_HIGH_OTHER`) chứ không PASS như báo cáo từ script offline.
2. **INFERRED (Suy luận logic chặt chẽ từ dữ liệu đã kiểm chứng):**
   - Việc 24/32 ca Stain bị đưa vào `COMPLEX_MULTI_DEFECT` và 14 ca Chip bị đưa vào `AMBIGUOUS_EVIDENCE` phản ánh sự thiếu hụt năng lực phân biệt chéo ở tầng trích xuất đặc trưng (Feature Extraction Layer). Các công thức chấm điểm hiện tại của Crack, Chip và Stain chia sẻ các biến số tương quan mạnh (bước nhảy gradient và sụt giảm độ chói), dẫn đến va chạm điểm số.
3. **UNVERIFIED (Chưa đủ chứng cứ / Cần nghiên cứu tiếp theo):**
   - Chưa có dữ liệu kiểm chứng xem việc hiệu chỉnh công thức của `OtherExpert` (để tránh kích hoạt Level 6 trên Normal surface) có làm suy giảm khả năng phát hiện các dị vật bất thường thực tế trên dây chuyền hay không.

---

**TÀI LIỆU LƯU TRỮ VÀ ARTIFACT ĐỘC LẬP:**

- `eval_results/V3D_PRODUCTION_CONSENSUS_REPLAY_REPORT.md`

- `eval_results/v3d_production_consensus_replay_96gt.json`