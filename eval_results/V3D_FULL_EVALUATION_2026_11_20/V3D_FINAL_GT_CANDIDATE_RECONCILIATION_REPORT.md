# V3-D FINAL GT–CANDIDATE ATTRIBUTION & FALSE POSITIVE RECONCILIATION REPORT

**Document ID:** `V3D-FINAL-GT-CANDIDATE-RECON-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY — EXISTING OUTPUTS ONLY  
**Baseline:** Frozen V3-D Research Baseline  
**Production Integrity:** PROHIBITED (Zero Source / Weights / Threshold Edits)  
**Evaluation Scope:** Complete 129 Evaluated Images (D1..D5, INTACT_30, LATEST_SESSIONS)  
**Data Universe:** 6,524 Primary Candidates | 63 Ground Truth Defect Annotations  

---

## I. TỔNG QUAN VÀ BẢNG SỐ LIỆU ĐỐI SOÁT CUỐI CÙNG

Báo cáo này giải quyết triệt để 6 vấn đề tồn đọng về đối soát Candidate-level, GT-level và Image-level từ báo cáo `V3D-FULL-EVALUATION-FINAL-RECONCILIATION-2026-11-20`.

### Tóm tắt các kết luận khoa học cốt lõi:

1. **Giải mã SKU B10 (Task A):**
   - B10 có đúng **53 Ground Truth** (5 ở D1, 12 ở D2, 12 ở D3, 12 ở D4, 12 ở D5).
   - Có **52 GT được phát hiện** độc lập bởi ít nhất 1 candidate ($IoU \ge 0.15 \lor Coverage \ge 0.50$).
   - Có đúng **5 GT có 2 candidate proposals cùng thỏa mãn điều kiện khớp** (dual-candidate overlap), tạo ra đúng $52 + 5 = \mathbf{57}$ candidate matches.
   - Do đó, số lượng True False Positive trên B10 là $3.239 - 57 = \mathbf{3.182}$ candidates.
   - Báo cáo trước ghi "4 GT" là do đếm sót trường hợp D4 GT 26 (`PROP_0164` và `PROP_0452`).
2. **Giải mã candidate B14 và GT 125 (Task B):**
   - Candidate `PROP_2685` trên ảnh `B14_01_front_stain_00` khớp với GT 125 ($IoU = 0.2298, Coverage = 0.9750$).
   - Candidate này **KHÔNG phải là False Positive** (`is_candidate_fp = False`).
   - Bảng sơ bộ ghi "0 detected, 1 missed" là do nhầm lẫn giữa `CONFIRMED_DEFECT` (0) với `PROPOSAL_DETECTION` (1). Số liệu thực tế: GT phát hiện thành công nhưng nhận Level 6 (`NEEDS_HUMAN_REVIEW`).
3. **Phân rã 6.457 FP candidates thành 4 nhóm độc lập (Task C):**
   - Trong tổng số 6.524 primary candidates:
     - `MATCHED_TO_GT`: **62 candidates** (phát hiện chính 62 GT).
     - `SECONDARY_OR_DUPLICATE_GT_OVERLAP`: **5 candidates** (candidate trùng khớp cùng GT).
     - `UNMATCHED_ON_EXHAUSTIVELY_ANNOTATED_IMAGE`: **5.231 candidates** (gồm 1.534 verified FP trên 30 ảnh Certified Normal và 3.697 unmatched noise trên ảnh defect).
     - `UNLABELLED_SESSION_CANDIDATE`: **1.226 candidates** (trên 36 ảnh session sản xuất chưa có nhãn).
   - Con số 6.457 FP trước đây là phép tính gộp cơ học: $6.524 - 67 = 6.457$, đã đánh đồng cả 1.226 proposal chưa có nhãn thành False Positive.
4. **Giải mã 7 ảnh FAIL trên D1 (Task D):**
   - **0/7 ảnh** là FAIL do chỉ phát hiện duy nhất GT defect thật.
   - **4/7 ảnh** là `MIXED`: GT thật được xác nhận nhưng bị bao phủ bởi 13 đến 34 false confirmations khác trên cùng ảnh.
   - **3/7 ảnh** là `FAIL_CAUSED_ONLY_BY_UNMATCHED_FALSE_CONFIRMATIONS`: GT thật nhận verdict Level 6 Human Review, nhưng ảnh vẫn bị FAIL do 26 đến 33 proposals rác bị gán nhầm Level 5/Level 2!
5. **Chuẩn hóa Cohort Ảnh (Task E):**
   - Loại bỏ hoàn toàn trường `Normal Images` mơ hồ. Thay thế bằng:
     - `CERTIFIED_NORMAL_IMAGES`: **30 ảnh** (INTACT_30 chuẩn zero-defect).
     - `DEFECT_GT_IMAGES`: **63 ảnh** (D1..D5 có nhãn defect chi tiết).
     - `UNLABELLED_SESSION_IMAGES`: **36 ảnh** (session upload chưa có nhãn).
6. **Giới hạn Tổng quát hóa (Task F):**
   - 63 defect GT chỉ phân bố trên **4 SKU**: B10 (84.13%), B1 (11.11%), B5 (3.17%), B14 (1.59%).
   - 11/15 SKU còn lại có 0 defect GT. Không tồn tại bằng chứng thực nghiệm để khẳng định V3-D tổng quát hóa nhận diện defect trên 19 SKU.

---

## II. TASK A — B10 DUPLICATE MATCH RECONCILIATION & 57 OVERLAPPING CANDIDATES

### 1. Phân bố 53 GT trên SKU B10
SKU B10 được đánh giá trên 5 tập dữ liệu D1–D5:
- **D1 (Core Benchmark):** 5 ảnh defect $\to$ 5 GT (GT 25, 26, 27, 28, 29).
- **D2 (Defect Scale / Lighting Scenario):** 12 ảnh defect $\to$ 12 GT (GT 25..36).
- **D3 (Defect Scale / Lighting Scenario):** 12 ảnh defect $\to$ 12 GT (GT 25..36).
- **D4 (Defect Scale / Lighting Scenario):** 12 ảnh defect $\to$ 12 GT (GT 25..36).
- **D5 (Defect Scale / Lighting Scenario):** 12 ảnh defect $\to$ 12 GT (GT 25..36).  
**Tổng số GT trên B10:** $5 + 12 + 12 + 12 + 12 = \mathbf{53\text{ GT}}$.

### 2. Danh mục 5 GT có Dual-Candidate Overlap
Tiêu chí khớp GT quy định:
$$\text{IoU} \ge 0.15 \quad \lor \quad \text{Coverage (IoG)} \ge 0.50$$

Quá trình quét toàn bộ 3.239 candidate trên B10 xác định chính xác **5 GT** có 2 candidate proposals cùng thỏa mãn điều kiện:

| STT | Cohort | Image ID | GT ID | Expected Type | Candidate 1 (Primary) | Candidate 2 (Secondary Overlap) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **D2** | `B10_02_back_stain_01` | **36** | STAIN | `PROP_1354` (IoU: 0.6320, Cov: 0.7016) | `PROP_1353` (IoU: 0.4974, Cov: 0.4974) |
| 2 | **D3** | `B10_02_back_chip_01` | **34** | CHIP | `PROP_0271` (IoU: 0.0125, Cov: 1.0000) | `PROP_0071` (IoU: 0.0106, Cov: 1.0000) |
| 3 | **D3** | `B10_02_back_stain_01` | **36** | STAIN | `PROP_0524` (IoU: 0.4868, Cov: 0.4868) | `PROP_0158` (IoU: 0.0167, Cov: 0.7429) |
| 4 | **D4** | `B10_01_front_crack_01` | **26** | CRACK | `PROP_0452` (IoU: 0.3773, Cov: 0.8857) | `PROP_0164` (IoU: 0.0219, Cov: 1.0000) |
| 5 | **D4** | `B10_02_back_stain_00` | **35** | STAIN | `PROP_0911` (IoU: 0.9017, Cov: 0.9017) | `PROP_0279` (IoU: 0.0258, Cov: 0.7273) |

> [!NOTE]
> Báo cáo trước nêu "có 4 GT" là do tác giả kiểm tra thủ công và bỏ sót trường hợp số 4: GT 26 trên D4 `B10_01_front_crack_01` có 2 candidates là `PROP_0164` (Coverage = 1.0) và `PROP_0452` (IoU = 0.3773, Coverage = 0.8857).

### 3. Giải thích hiện tượng GT 28 trên D4 và Greedy IoU Usurpation
Trong file `ALL_GT_OUTCOMES.csv`, GT 28 trên D4 `B10_01_front_chip_01` được ghi là `detected_in_proposal = False` với `best_iou = 0.0465, best_iog = 0.1258`.  
Tuy nhiên, trong `ALL_PRIMARY_CANDIDATES.csv`, candidate `PROP_3070` lại được ghi nhận `matched_gt_id = 28` với `coverage_with_gt = 0.7674 >= 0.50`.

**Nguyên nhân kỹ thuật:**
Vòng lặp khớp GT trong `run_evaluation_suite.py` (dòng 384) tìm candidate tốt nhất theo cấu trúc:
```python
if iou > m_iou or (iou == m_iou and iog > m_iog):
    m_iou = iou
    m_iog = iog
    m_cand = cand
```
Khi quét qua `PROP_3070` ($IoU = 0.0244, Cov = 0.7674$), nó thỏa mãn điều kiện khớp. Nhưng khi quét tiếp đến `PROP_3069` ($IoU = 0.0465, Cov = 0.1258$), do $0.0465 > 0.0244$, thuật toán tham lam đã ghi đè `m_cand = PROP_3069`. Kết quả kiểm tra cuối cùng $IoU = 0.0465 < 0.15$ và $Cov = 0.1258 < 0.50$ khiến GT 28 bị đánh dấu là False Negative!  
Nếu xét theo đúng không gian candidate, `PROP_3070` đã bao phủ 76.74% diện tích GT 28, nên GT 28 thực tế **đã được phát hiện**.

### 4. Bảng cân đối toán học B10
- Tổng số GT: **53**
- GT bị miss hoàn toàn: **1** (GT 33 trên D3 `B10_02_back_chip_00`, không có candidate nào chạm tới).
- Unique GT được phát hiện: $53 - 1 = \mathbf{52}$.
- Proposals trùng khớp phụ (Secondary Duplicate Matches): **5**.
- Tổng số candidates gắn với GT: $52 + 5 = \mathbf{57}$.
- Tổng số primary candidates trên B10: **3.239**.
- **Số lượng False Positive candidates thực sự trên B10:**
  $$3.239 - 57 = \mathbf{3.182\text{ candidates}}.$$

Dữ liệu chi tiết từng candidate được lưu trữ tại [B10_GT_CANDIDATE_OVERLAP.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/B10_GT_CANDIDATE_OVERLAP.csv).

---

## III. TASK B — B14 MISSED GT RECONCILIATION & CANDIDATE PROP_2685 TRACE

### 1. Truy nguyên Candidate PROP_2685
Trên SKU B14, chỉ có duy nhất 1 ảnh defect là `B14_01_front_stain_00` chứa GT 125 (loại `STAIN`, bounding box `[367, 342, 40, 39]`).

Thông số chi tiết của candidate `PROP_2685`:
- **Candidate ID:** `PROP_2685`
- **Bounding Box:** `[348, 323, 87, 80]`
- **IoU với GT 125:** `0.2298` (thỏa mãn $\ge 0.15$)
- **Coverage với GT 125:** `0.9750` (thỏa mãn $\ge 0.50$, bao phủ 97.5% diện tích vết bẩn)
- **Runtime Status:** `NEEDS_HUMAN_REVIEW` (Level 6)
- **Assigned Category:** `STAIN`
- **is_candidate_fp (trong runtime):** `False`

### 2. Nguyên nhân mâu thuẫn số liệu
Trong bảng tóm tắt sơ bộ trước đây:
- B14 ghi: 288 candidates, 1 GT, 0 detected, 1 missed, 287 FP.
- $288 - 287 = 1$ candidate không biết nằm ở đâu.

**Bản chất sự việc:**
- Tác giả bảng sơ bộ đã nhìn vào cột `CONFIRMED_DEFECT` (bằng 0) và ghi nhầm sang cột `gt_detected_proposals = 0` và `gt_missed = 1`.
- Tuy nhiên, trong runtime `ALL_PRIMARY_CANDIDATES.csv`, candidate `PROP_2685` có `is_candidate_fp = False`. Do đó, 287 candidates còn lại là FP, và đúng 1 candidate (`PROP_2685`) là candidate phát hiện GT!
- GT 125 thực tế **ĐÃ ĐƯỢC PHÁT HIỆN** (Detection Recall = 100%), nhưng **KHÔNG ĐƯỢC TỰ ĐỘNG THÔNG QUA HOẶC TỰ ĐỘNG BÁO LỖI** vì Consensus gán Level 6 Human Review.

Dữ liệu truy nguyên được lưu trữ tại [B14_MISSED_GT_CANDIDATE_TRACE.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/B14_MISSED_GT_CANDIDATE_TRACE.csv).

---

## IV. TASK C — RECONCILE THE 6,457 FP CANDIDATES

### 1. Phân loại 4 nhóm đối soát loại trừ lẫn nhau (Mutually Exclusive)
Toàn bộ **6.524** primary candidates được phân loại chính xác vào 4 nhóm:

```mermaid
flowchart TD
    Total["Tổng số Primary Candidates: 6,524"]
    Total --> Matched["1. MATCHED_TO_GT: 62"]
    Total --> Dups["2. SECONDARY_OR_DUPLICATE_GT_OVERLAP: 5"]
    Total --> Unmatched["3. UNMATCHED_ON_ANNOTATED_IMAGES: 5,231"]
    Total --> Sessions["4. UNLABELLED_SESSION_CANDIDATE: 1,226"]
    
    Unmatched --> NormalFP["3A. Verified FP trên Certified Normal: 1,534"]
    Unmatched --> DefectNoise["3B. Unmatched Noise trên Defect Images: 3,697"]
```

| STT | Phân nhóm Candidate | Số lượng | Tỷ lệ (%) | Định nghĩa và Bản chất Khoa học |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `MATCHED_TO_GT` | **62** | 0.95% | Candidate khớp hình học tốt nhất với 62 GT defect thật. |
| **2** | `SECONDARY_OR_DUPLICATE_GT_OVERLAP` | **5** | 0.08% | Candidate thứ 2 cùng bao phủ GT defect thật (5 GT trên B10). |
| **3** | `UNMATCHED_ON_EXHAUSTIVELY_ANNOTATED_IMAGE` | **5.231** | 80.18% | Candidates trên các ảnh đã gán nhãn đầy đủ nhưng không chạm vào GT: |
| | — *3A. Verified FP trên Certified Normal (`INTACT_30`)* | *1.534* | *23.51%* | **False Positives thực sự:** Sinh ra trên 30 ảnh bình thường chuẩn zero-defect. |
| | — *3B. Unmatched Noise trên Defect Images (`D1..D5`)* | *3.697* | *56.67%* | **Nhiễu nền:** Sinh ra trên 63 ảnh có khuyết tật nhưng nằm ngoài vùng GT. |
| **4** | `UNLABELLED_SESSION_CANDIDATE` | **1.226** | 18.79% | Candidates trên 36 ảnh session sản xuất (`uploads/`) **chưa có nhãn Ground Truth**. |
| **TỔNG** | **TOÀN BỘ CANDIDATES** | **6.524** | **100.0%** | Khớp chính xác tuyệt đối từng đơn vị candidate. |

### 2. Giải mã con số 6.457 FP cũ
Con số 6.457 được tính cơ học bằng:
$$\text{FP}_{\text{cũ}} = 6.524 - (62 + 5) = \mathbf{6.457}$$

Sai sót nghiêm trọng của báo cáo trước:
1. Đánh đồng **1.226 candidates chưa có nhãn** trên các session sản xuất thành "False Positive".
2. Trên SKU B6 (448 candidates) và B22 (935 candidates), việc tuyên bố 100% candidate là FP là hoàn toàn vô căn cứ khoa học, bởi vì 8/9 ảnh B6 và 28/32 ảnh B22 là các session kiểm tra thực tế chưa được chuyên gia dán nhãn xác nhận là Normal hay Defect!
3. **Số lượng False Positive thực sự được kiểm chứng khoa học chỉ là 1.534 candidates trên 30 ảnh Certified Normal.**

Danh mục phân loại chi tiết từng candidate có tại [ALL_6524_CANDIDATE_LABEL_STATUS.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/ALL_6524_CANDIDATE_LABEL_STATUS.csv).

---

## V. TASK D — RECONCILE THE SEVEN D1 FAIL IMAGES

Báo cáo sơ bộ tuyên bố "7 ảnh D1 FAIL là True Defect Detections". Đây là một ngụy biện logic (Fallacy of Division): cho rằng một bức ảnh chứa defect bị FAIL thì thuật toán đã phát hiện đúng defect đó.

### Bảng đối soát chi tiết 7 ảnh FAIL trên D1:

| Image ID | SKU | GT ID | Expected Class | Matched GT Candidate | GT Status | Confirmed Candidates | Unmatched False Conf. | Phân loại Thực tế |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B1_01_front_chip_00` | B1 | 3 | CHIP | `PROP_0019` | CONFIRMED (`CHIP_WITH_FRACTURE`) | 27 | 26 | **MIXED** |
| `B1_01_front_chip_01` | B1 | 4 | CHIP | `PROP_2531` | **NEEDS_HUMAN_REVIEW** | 26 | **26** | **FAIL_ONLY_BY_FALSE_CONF** |
| `B1_01_front_crack_00` | B1 | 1 | CRACK | `PROP_0004` | CONFIRMED (`CHIP_WITH_FRACTURE`) | 29 | 28 | **MIXED** |
| `B1_01_front_stain_00` | B1 | 5 | STAIN | `PROP_1936` | **NEEDS_HUMAN_REVIEW** | 26 | **26** | **FAIL_ONLY_BY_FALSE_CONF** |
| `B1_02_back_chip_01` | B1 | 10 | CHIP | `PROP_3376` | CONFIRMED (`CHIP`) | 35 | 34 | **MIXED** (Correct Class) |
| `B1_02_back_crack_00` | B1 | 7 | CRACK | `PROP_1979` | **NEEDS_HUMAN_REVIEW** | 33 | **33** | **FAIL_ONLY_BY_FALSE_CONF** |
| `B1_03_left_chip_01` | B1 | 16 | CHIP | `PROP_0019` | CONFIRMED (`CHIP`) | 14 | 13 | **MIXED** (Correct Class) |

### Kết luận phân loại:
1. **FAIL caused ONLY by unmatched/false confirmations: 3/7 ảnh (42.86%)**
   - Trên các ảnh `B1_01_front_chip_01`, `B1_01_front_stain_00`, `B1_02_back_crack_00`: GT khuyết tật thật **không hề được xác nhận** (bị Consensus đẩy về Level 6 Human Review).
   - Ảnh bị nhận verdict FAIL hoàn toàn là do **26 đến 33 proposals rác** ở các vùng bình thường bị kích hoạt nhầm Level 5 (`DOMINANT_SINGLE_DEFECT`)!
2. **MIXED (GT confirmed + False Confirmations): 4/7 ảnh (57.14%)**
   - Mặc dù GT thật được xác nhận, nhưng trên mỗi bức ảnh này có từ **13 đến 34 proposals rác khác cũng bị xác nhận nhầm thành defect**.
   - Chỉ có đúng 2 ảnh (`B1_02_back_chip_01` và `B1_03_left_chip_01`) là GT được xác nhận đúng chủng loại (`CHIP`). Hai ảnh còn lại bị nhận diện sai loại thành `CHIP_WITH_FRACTURE`.
3. **FAIL caused ONLY by matched confirmed GT: 0/7 ảnh (0.0%)**
   - Không có bất kỳ bức ảnh nào được gắn nhãn FAIL một cách "sạch sẽ" chỉ nhờ khuyết tật thật. Mọi quyết định FAIL trên D1 đều bị tràn ngập bởi hàng chục false positive confirmations.

Dữ liệu chi tiết từng ảnh và candidate có tại [D1_SEVEN_FAIL_IMAGE_GT_ATTRIBUTION.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/D1_SEVEN_FAIL_IMAGE_GT_ATTRIBUTION.csv).

---

## VI. TASK E — CLARIFY NORMAL VS UNLABELLED IMAGE COUNTS

### Bảng phân định 3 nhóm Cohort chuẩn xác theo từng SKU:

| SKU | Tổng số Ảnh | Certified Normal Images | Defect GT Images | Unlabelled Session Images | Normal Pass | Normal Fail | Normal Review | Defect Pass | Defect Fail | Defect Review | Session Pass | Session Fail | Session Review |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** | 11 | 4 | 7 | 0 | 0 | 4 | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| **B2** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B3** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B4** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B5** | 6 | 4 | 2 | 0 | 0 | 0 | 4 | 0 | 0 | 2 | 0 | 0 | 0 |
| **B6** | 9 | 1 | 0 | 8 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 8 |
| **B7** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B8** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B9** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B10** | 54 | 1 | 53 | 0 | 0 | 0 | 1 | 0 | 0 | 53 | 0 | 0 | 0 |
| **B11** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B12** | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B14** | 5 | 4 | 1 | 0 | 0 | 0 | 4 | 0 | 0 | 1 | 0 | 0 | 0 |
| **B21** | 4 | 4 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| **B22** | 32 | 4 | 0 | 28 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 28 |
| **TỔNG** | **129** | **30** | **63** | **36** | **0** | **5** | **25** | **0** | **7** | **56** | **0** | **0** | **36** |

### Kết luận Image-level Metrics:
1. **Trên 30 ảnh Certified Normal (`INTACT_30`):**
   - Autonomous Pass Rate: **0.0% (0/30)**.
   - False Rejection Rate: **16.67% (5/30 FAIL)** — 4 ảnh B1 và 1 ảnh B22.
   - Human Review Burden: **83.33% (25/30 REVIEW)**.
   - Non-pass Rate: **100.0% (30/30)**.
2. **Trên 63 ảnh Defect GT (`D1..D5`):**
   - Defect Detection Recall (Proposal Level): **98.41% (62/63 GT)**.
   - Autonomous Confirmed Defect Recall: **6.35% (4/63 GT)** — duy nhất trên SKU B1.
   - Correct-Class Defect Recall: **3.17% (2/63 GT)** — duy nhất 2 ảnh chip trên B1.
   - Human Review Rate: **88.89% (56/63 ảnh)**.
3. **Trên 36 ảnh Unlabelled Sessions (`uploads/`):**
   - 100% (36/36) rơi vào verdict `NEEDS_HUMAN_REVIEW`.

Dữ liệu phân loại được lưu tại [NORMAL_DEFECT_UNLABELLED_IMAGE_COUNTS.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/NORMAL_DEFECT_UNLABELLED_IMAGE_COUNTS.csv) và [CORRECTED_SKU_AND_COHORT_METRICS.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/CORRECTED_SKU_AND_COHORT_METRICS.csv).

---

## VII. TASK F — CORRECT GENERALIZATION CLAIMS

### 1. Phân bố khuyết tật cực đoan (SKU Imbalance)
Trong 63 quan sát Defect GT đã đánh giá:
- **SKU B10:** 53 GT (**84.13%**)
- **SKU B1:** 7 GT (**11.11%**)
- **SKU B5:** 2 GT (**3.17%**)
- **SKU B14:** 1 GT (**1.59%**)
- **11 SKU còn lại:** 0 GT (**0.0%**)

> [!WARNING]
> Toàn bộ kết quả phát hiện khuyết tật chỉ đại diện cho 4 mã sản phẩm. Trong đó, riêng SKU B10 chiếm tới hơn 84% mẫu số. Do đó, **tuyệt đối không được tuyên bố V3-D đã chứng minh khả năng tổng quát hóa phân loại lỗi trên 19 SKU của hệ thống**.

### 2. Phân định 14 Core Cases và 49 Fresh Scenario Samples
- **14 Core Cases:** Là 14 ảnh khuyết tật gốc trong D1 đã được kiểm toán sâu từ các giai đoạn trước (gồm 7 ảnh B1, 4 ảnh B10, 2 ảnh B5, 1 ảnh B14).
- **49 Fresh Scenario Samples:** Là các ảnh kịch bản mới được đưa vào thử nghiệm:
  - 1 ảnh mới trong D1 (`B10_01_front_crack_01`).
  - 48 ảnh trong D2, D3, D4, D5 (12 ảnh $\times$ 4 kịch bản scale và ánh sáng, toàn bộ trên SKU B10).
- Kết quả trên 49 mẫu mới cho thấy:
  - Consensus tiếp tục **tê liệt ở Level 6** đối với 100% các kịch bản ánh sáng và tỷ lệ scale mới.
  - Tỷ lệ Confirmed Defect trên 49 mẫu mới đạt **0.0% (0/48 GT trên D2..D5)**.
  - Tỷ lệ suy giảm căn chỉnh (Alignment Degraded) duy trì ở mức **88.37%**.

---

## VIII. BẢNG MÃ HASH SHA-256 CÁC TỆP DỮ LIỆU ĐỐI SOÁT

Các tệp CSV tạo mới được bảo toàn tính toàn vẹn với mã băm SHA-256 sau:

| Tên tệp | SHA-256 Checksum |
| :--- | :--- |
| `B10_GT_CANDIDATE_OVERLAP.csv` | `841d7ef8e6a9b634ed936e71c0699c4171ebef7c1fc48edd90d96b80c41e915b` |
| `B14_MISSED_GT_CANDIDATE_TRACE.csv` | `be90c443e155067cea660c62a757ab9dbdc6d6ed4c01b696b204cc405ffc2ec7` |
| `ALL_6524_CANDIDATE_LABEL_STATUS.csv` | `1b84c1de5ea2d629dec06ce0bd941c9e2d8bba9979cc5aaacc784c086c999ff2` |
| `D1_SEVEN_FAIL_IMAGE_GT_ATTRIBUTION.csv` | `9d0374fc08dca2aad10846aec74170a4ab3d8bd7133cd47443b699d8f4f8a644` |
| `NORMAL_DEFECT_UNLABELLED_IMAGE_COUNTS.csv` | `401f1f15a7bcc63f439d192f5eea9cb872708dad9e8a6ff0a658ffea4f2ed8da` |
| `CORRECTED_SKU_AND_COHORT_METRICS.csv` | `96e25c88dbdf34b5a5ef44da393ef399bb0609f4988cc96a5992959228cdd3fb` |

---
**Xác nhận tuân thủ:** Chế độ `STRICT READ-ONLY` được thực thi tuyệt đối. Không có bất kỳ file cấu hình, mã nguồn hay trọng số mô hình production nào bị sửa đổi.
