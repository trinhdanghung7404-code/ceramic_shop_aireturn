# V3-D INDEPENDENT FULL GT–CANDIDATE MATCHING GRAPH AUDIT REPORT

**Document ID:** `V3D-INDEPENDENT-GT-CANDIDATE-GRAPH-AUDIT-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY — INDEPENDENT RECOMPUTATION  
**Baseline:** Frozen V3-D Research Baseline  
**Data Scope:** 6,524 Primary Candidates | 63 Ground Truth Annotations | 129 Evaluated Images  
**Production Integrity:** ABSOLUTELY NO SOURCE / WEIGHTS / CONFIGURATION / THRESHOLD EDITS  
**Final Audit Verdict:** **`VERIFIED`** (Toàn bộ các tổng số và kết luận cốt lõi được tái lập độc lập từ tọa độ bounding box gốc)

---

## I. TỔNG QUAN KIỂM TOÁN VÀ KẾT LUẬN CUỐI CÙNG (FINAL VERDICT)

Báo cáo này thực hiện kiểm toán độc lập toàn diện quan hệ hình học giữa **6.524 primary candidates** và **63 Ground Truth (GT) annotations** trên **129 ảnh** thử nghiệm.

Phép kiểm toán được thực hiện theo nguyên tắc **Zero-Trust**:
- Không sử dụng `matched_gt_id`, `is_candidate_fp` hay `ALL_GT_OUTCOMES.csv` làm chân lý.
- Tự tính toán lại toàn bộ diện tích giao cắt (Intersection Area), diện tích hợp (Union Area), $IoU$ và $Coverage$ ($IoG$) trực tiếp từ mảng tọa độ thô $bbox\_raw = [bx, by, bw, bh]$ của candidate và $bbox\_xywh$ của GT từ các file gốc `ground_truth_D[1-5].json`.
- Quét toàn bộ $3.764$ cặp candidate–GT trên 63 ảnh defect có nhãn để dựng lại đồ thị quan hệ hình học nhị phân (Bipartite Relationship Graph).

### Bảng đối chiếu kết luận kiểm toán (Audit Verification Table):

| Mục kiểm toán | Kết luận báo cáo trước | Kết quả kiểm toán độc lập (Recomputation) | Trạng thái xác minh | Phân loại |
| :--- | :--- | :--- | :---: | :---: |
| **1. Số lượng GT được phát hiện** | 62 / 63 GT | **Đúng 62 / 63 GT** có ít nhất 1 edge đạt chuẩn ($IoU \ge 0.15 \lor Cov \ge 0.50$) | **VERIFIED** | FACT |
| **2. Số lượng GT bị Miss hoàn toàn** | 1 GT (D3 GT 33) | **Đúng 1 GT** (D3 `B10_02_back_chip_00` GT 33 có 0 candidate chạm tới) | **VERIFIED** | FACT |
| **3. Số lượng GT có 2 candidates overlap** | 5 GT trên B10 | **Đúng 5 GT** có bậc $deg = 2$ (D2 GT 36, D3 GT 34, D3 GT 36, D4 GT 26, D4 GT 35) | **VERIFIED** | FACT |
| **4. Số lượng candidate liên quan tới GT** | 67 candidates | **Đúng 67 candidates** (62 primary + 5 secondary duplicate overlap) | **VERIFIED** | FACT |
| **5. Candidate khớp nhiều GT** | 0 candidate | **Đúng 0 candidate** ($deg \le 1$ trên toàn bộ 6.524 candidates) | **VERIFIED** | FACT |
| **6. Phân loại 4 nhóm 6.524 candidates** | 62 / 5 / 5.231 / 1.226 | **62 / 5 / 5.231 / 1.226** (Khớp 100% từng đơn vị candidate) | **VERIFIED** | FACT |
| **7. Lỗi Greedy IoU tại B10 D4 GT 28** | Phát hiện bởi Coverage | **Xác nhận 100%:** `PROP_3070` có $Cov = 0.7674 \ge 0.50$; bị ghi đè bởi `PROP_3069` | **VERIFIED** | FACT |
| **8. Candidate B14 GT 125 (`PROP_2685`)** | Đã phát hiện ($IoU = 0.2298$) | **Xác nhận 100%:** $IoU = 0.2298, Cov = 0.9750$; `is_candidate_fp = False` | **VERIFIED** | FACT |
| **9. Phân định mẫu ảnh (Denominators)** | 30 Normal, 63 Defect, 36 Session | **30 Certified Normal / 63 Defect GT / 36 Unlabelled Sessions = 129** | **VERIFIED** | FACT |

**KẾT LUẬN CHUNG:** **`VERIFIED`**. Toàn bộ cấu trúc số liệu, phân loại 4 nhóm và các trường hợp dị biệt trọng yếu đã được tái lập toán học độc lập tuyệt đối.

---

## II. TASK A — TÁI THIẾT ĐỒ THỊ QUAN HỆ HÌNH HỌC (COMPLETE GT–CANDIDATE GRAPH)

### 1. Định nghĩa chuẩn toán học trong kiểm toán độc lập
Với cặp bounding box $B_{\text{GT}} = [x_1, y_1, w_1, h_1]$ và $B_{\text{cand}} = [x_2, y_2, w_2, h_2]$:
- Diện tích giao cắt (Intersection Area):
  $$\text{inter} = \max(0, \min(x_1+w_1, x_2+w_2) - \max(x_1, x_2)) \times \max(0, \min(y_1+h_1, y_2+h_2) - \max(y_1, y_2))$$
- Diện tích GT: $\text{Area}_{\text{GT}} = w_1 \times h_1$
- Diện tích Candidate: $\text{Area}_{\text{cand}} = w_2 \times h_2$
- Diện tích hợp (Union Area): $\text{union} = \text{Area}_{\text{GT}} + \text{Area}_{\text{cand}} - \text{inter}$
- Intersection over Union: $\text{IoU} = \frac{\text{inter}}{\text{union}}$
- Coverage / Intersection over Ground-Truth: $\text{Coverage} = \frac{\text{inter}}{\text{Area}_{\text{GT}}}$

Một cạnh hợp lệ (Qualified Edge) được tạo khi và chỉ khi:
$$\text{IoU} \ge 0.15 \quad \lor \quad \text{Coverage} \ge 0.50$$

### 2. Kết quả quét toàn bộ đồ thị
- Tổng số ảnh có nhãn Defect: **63 ảnh**.
- Tổng số GT annotations: **63 GT**.
- Tổng số primary candidates trên 63 ảnh defect: **3.764 candidates**.
- Tổng số cặp candidate–GT được tính toán hình học: **3.764 cặp**.
- **Tổng số cạnh đạt tiêu chuẩn (Qualified Edges):** đúng **67 cạnh**.

Toàn bộ 67 cạnh với tọa độ, diện tích giao cắt, IoU, Coverage và trạng thái qualify được lưu tại [INDEPENDENT_ALL_GT_CANDIDATE_EDGES.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/INDEPENDENT_ALL_GT_CANDIDATE_EDGES.csv).

---

## III. TASK B — KIỂM TOÁN TÍNH ĐA TRỊ (MANY-TO-MANY AMBIGUITY & BIPARTITE MATCHING)

### 1. Thống kê bậc GT (GT Degree Distribution)
Đo lường số lượng candidate proposals đạt chuẩn hình học cho mỗi GT:

| GT Degree ($deg_{\text{GT}}$) | Số lượng GT | Tỷ lệ (%) | Danh sách GT và Ghi chú |
| :---: | :---: | :---: | :--- |
| **Degree 0 (Missed)** | **1** | 1.59% | **D3 `B10_02_back_chip_00` GT 33**: Hoàn toàn không có candidate nào chạm tới (0 overlap). |
| **Degree 1 (Single Match)** | **57** | 90.48% | Mỗi GT có đúng 1 candidate proposal duy nhất đạt chuẩn. |
| **Degree 2 (Dual Overlap)** | **5** | 7.94% | Đúng 5 GT trên B10 có 2 candidate proposals cùng đạt chuẩn (chi tiết tại Mục VI). |
| **Degree $\ge 3$** | **0** | 0.00% | Không có GT nào có từ 3 candidates trở lên cùng đạt chuẩn. |
| **TỔNG** | **63** | **100.0%** | **Any-Edge Proposal Recall:** $62 / 63 = \mathbf{98.41\%}$. |

Chi tiết bậc của từng GT được lưu tại [INDEPENDENT_GT_DEGREE_SUMMARY.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/INDEPENDENT_GT_DEGREE_SUMMARY.csv).

### 2. Thống kê bậc Candidate (Candidate Degree Distribution)
Đo lường số lượng GT mà mỗi candidate trong toàn bộ 6.524 candidates bao phủ:

| Candidate Degree ($deg_{\text{cand}}$) | Số lượng Candidates | Tỷ lệ (%) | Ý nghĩa Kỹ thuật |
| :---: | :---: | :---: | :--- |
| **Degree 0 (No GT Match)** | **6.457** | 98.97% | Candidate không chạm vào bất kỳ GT nào (hoặc nằm trên ảnh normal/session). |
| **Degree 1 (Single GT Match)** | **67** | 1.03% | Candidate khớp đúng 1 GT duy nhất. |
| **Degree $\ge 2$ (Multi-GT Match)** | **0** | **0.00%** | **Không tồn tại candidate nào bao phủ từ 2 GT trở lên.** |
| **TỔNG** | **6.524** | **100.0%** | Khẳng định tính phân rã độc lập của các thành phần liên thông trong đồ thị. |

Chi tiết bậc của toàn bộ 6.524 candidates được lưu tại [INDEPENDENT_CANDIDATE_DEGREE_SUMMARY.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/INDEPENDENT_CANDIDATE_DEGREE_SUMMARY.csv).

### 3. Ghép cặp Một-Một cực đại (Maximum-Cardinality Bipartite Matching)
Do mỗi candidate chỉ khớp tối đa 1 GT ($deg_{\text{cand}} \le 1$), đồ thị nhị phân tự động phân rã thành 63 thành phần liên thông độc lập cho từng GT.

**Thuật toán ghép cặp một-một (One-to-One Assignment Algorithm):**
1. Với mỗi GT, tập hợp danh sách các candidate có cạnh nối đạt chuẩn.
2. Nếu tập rỗng: Gán nhãn `MISSED`.
3. Nếu tập có $\ge 1$ candidate: Chọn candidate duy nhất tối ưu hóa quy tắc Tie-break:
   $$\text{Ưu tiên } \max(\text{IoU}), \quad \text{nếu hòa ưu tiên } \max(\text{Coverage}).$$
4. Candidate được chọn trở thành **Primary Match** của GT đó. Các candidate còn lại trong tập được đưa vào danh sách **Secondary/Duplicate Overlap**.

**Kết quả đối soát:**
- Số lượng GT được gán một-một thành công: **62 GT**.
- Số lượng Primary Matching Candidates: đúng **62 candidates**.
- Số lượng Secondary Overlapping Candidates: đúng **5 candidates**.
- Không có bất kỳ xung đột tài nguyên candidate nào giữa các GT khác nhau.

Toàn bộ bảng ghép cặp một-một được lưu tại [INDEPENDENT_ONE_TO_ONE_MATCHING.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/INDEPENDENT_ONE_TO_ONE_MATCHING.csv).

---

## IV. TASK C — KIỂM ĐỊNH CHẤT LƯỢNG ĐỊNH VỊ (LOCALIZATION QUALITY AUDIT)

Quy tắc `IoU >= 0.15 OR Coverage >= 0.50` cho phép các proposal có kích thước rất lớn (ôm trọn khuyết tật nhỏ) được công nhận là phát hiện GT. Kiểm toán chất lượng định vị giúp phản ánh trung thực độ chính xác của vùng bounding box.

### 1. Phân phối các chỉ số định vị trên 67 cạnh hợp lệ

| Metric | Tập mẫu | Min | Median | Mean | P75 | P90 | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **IoU** | All 67 Edges | 0.0036 | 0.3773 | 0.4537 | 0.8115 | 0.8973 | 0.9631 |
| **Coverage (IoG)** | All 67 Edges | 0.1814 | 1.0000 | 0.9091 | 1.0000 | 1.0000 | 1.0000 |
| **Area Ratio (Cand/GT)** | All 67 Edges | 0.1814 | 1.5620 | 18.8699 | 7.7470 | 50.1063 | **277.8278** |
| **IoU** | 62 Primary Matches | 0.0036 | 0.4871 | 0.4811 | 0.8324 | 0.8981 | 0.9631 |
| **Coverage** | 62 Primary Matches | 0.1814 | 1.0000 | 0.9184 | 1.0000 | 1.0000 | 1.0000 |
| **Area Ratio (Cand/GT)** | 62 Primary Matches | 0.1814 | 1.2740 | 16.9558 | 7.0385 | 36.0747 | **277.8278** |

### 2. Phân nhóm theo ngưỡng định vị chặt chẽ (Threshold Breakdown)

```mermaid
pie title Phân loại 67 Cạnh Đạt Chuẩn
    "Cả 2 tiêu chí (IoU>=0.15 & Cov>=0.50)" : 43
    "Coverage-Only (Cov>=0.50, IoU<0.15)" : 20
    "IoU-Only (IoU>=0.15, Cov<0.50)" : 4
```

- **$\text{IoU} \ge 0.50$ (Định vị chuẩn chặt chẽ PASCAL VOC):** **30 cạnh** (44.78%).
- **$\text{IoU} \ge 0.30$:** **35 cạnh** (52.24%).
- **$\text{IoU} \ge 0.15$:** **47 cạnh** (70.15%).
- **$\text{Coverage} \ge 0.50$:** **63 cạnh** (94.03%).
- **$\text{Coverage} \ge 0.50$ nhưng $\text{IoU} < 0.15$ (Vùng bao quá rộng):** **20 cạnh** (29.85%).
  - Gần 30% candidate phát hiện GT thực chất là các bounding box rất lớn (tỷ lệ diện tích Candidate/GT trung bình lên tới 50–277 lần) bao phủ khuyết tật nhỏ nhưng IoU rất thấp.
- **$\text{IoU} \ge 0.15$ nhưng $\text{Coverage} < 0.50$ (Cắt ngang ranh giới):** **4 cạnh** (5.97%).
- **Đồng thời đạt cả 2 tiêu chí ($\text{IoU} \ge 0.15 \land \text{Coverage} \ge 0.50$):** **43 cạnh** (64.18%).

> [!WARNING]
> Mặc dù Any-Edge Proposal Recall đạt tới 98.41%, chất lượng định vị thực sự chỉ đạt mức tốt ở ~45–64% các trường hợp. Gần 30% số phát hiện dựa vào việc proposal "bao trùm lỏng lẻo" một diện tích lớn.

Chi tiết bảng chất lượng định vị lưu tại [INDEPENDENT_LOCALIZATION_QUALITY.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/INDEPENDENT_LOCALIZATION_QUALITY.csv).

---

## V. TASK D — KIỂM TRA ĐỘC LẬP TỪNG TRƯỜNG HỢP DỊ BIỆT (CRITICAL CASES AUDIT)

Kiểm toán độc lập trực tiếp từ tọa độ hình học xác nhận tuyệt đối 8 trường hợp trọng yếu:

| Trường hợp | Tọa độ GT Box | Candidates liên quan | $IoU$ | $Cov$ | Đạt chuẩn | Kết luận One-to-One | Đánh giá sai lệch với ALL_GT_OUTCOMES |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **1. B10 D4 GT 28** | `[429, 796, 43, 44]` | **`PROP_3070`**<br>`PROP_3069`<br>`PROP_2814` | 0.0244<br>0.0465<br>0.0008 | **0.7674**<br>0.1258<br>0.0227 | **ĐẠT (Cov)**<br>Không<br>Không | **MATCHED (`PROP_3070`)** | **Phát hiện Bug:** Thuật toán greedy chọn `PROP_3069` vì IoU cao hơn (0.0465 > 0.0244) nhưng trượt cả 2 tiêu chí, khiến GT bị ghi sai thành Missed. Thực tế GT **ĐÃ ĐƯỢC PHÁT HIỆN**. |
| **2. B14 D1 GT 125** | `[333, 533, 80, 67]` | **`PROP_2685`** | **0.2298** | **0.9750** | **ĐẠT (Cả 2)** | **MATCHED (`PROP_2685`)** | **Không sai lệch hình học:** `ALL_GT_OUTCOMES` ghi nhận đúng; văn bản sơ bộ nhầm lẫn giữa Confirmed Defect và Detection. |
| **3. B10 D2 GT 36** | `[327, 523, 70, 54]` | **`PROP_1354`**<br>`PROP_1353` | **0.6320**<br>0.4974 | **0.7016**<br>0.4974 | **ĐẠT (Cả 2)**<br>**ĐẠT (IoU)** | **MATCHED (`PROP_1354`)**<br>Secondary: `PROP_1353` | Khớp tuyệt đối: 2 candidate cùng đạt chuẩn. |
| **4. B10 D3 GT 34** | `[272, 354, 37, 37]` | **`PROP_0271`**<br>`PROP_0071` | 0.0125<br>0.0106 | **1.0000**<br>**1.0000** | **ĐẠT (Cov)**<br>**ĐẠT (Cov)** | **MATCHED (`PROP_0271`)**<br>Secondary: `PROP_0071` | Khớp tuyệt đối: 2 candidate cùng bao trọn 100% diện tích GT. |
| **5. B10 D3 GT 36** | `[327, 523, 70, 54]` | **`PROP_0524`**<br>`PROP_0158` | **0.4868**<br>0.0167 | 0.4868<br>**0.7429** | **ĐẠT (IoU)**<br>**ĐẠT (Cov)** | **MATCHED (`PROP_0524`)**<br>Secondary: `PROP_0158` | Khớp tuyệt đối: 1 candidate đạt IoU, 1 candidate đạt Coverage. |
| **6. B10 D4 GT 26** | `[533, 374, 30, 35]` | **`PROP_0452`**<br>`PROP_0164` | **0.3773**<br>0.0219 | **0.8857**<br>**1.0000** | **ĐẠT (Cả 2)**<br>**ĐẠT (Cov)** | **MATCHED (`PROP_0452`)**<br>Secondary: `PROP_0164` | Khớp tuyệt đối: 2 candidate cùng đạt chuẩn (trường hợp bị sót ở báo cáo cũ). |
| **7. B10 D4 GT 35** | `[215, 520, 82, 66]` | **`PROP_0911`**<br>`PROP_0279` | **0.9017**<br>0.0258 | **0.9017**<br>**0.7273** | **ĐẠT (Cả 2)**<br>**ĐẠT (Cov)** | **MATCHED (`PROP_0911`)**<br>Secondary: `PROP_0279` | Khớp tuyệt đối: 2 candidate cùng đạt chuẩn. |
| **8. B10 D3 GT 33** | `[335, 6, 43, 30]` | Không có candidate nào chạm tới | 0.0000 | 0.0000 | **TRƯỢT** | **MISSED (0 edges)** | Khớp tuyệt đối: Đúng 1 GT duy nhất bị miss hoàn toàn. |

Dữ liệu truy nguyên chi tiết từng trường hợp được lưu tại [INDEPENDENT_CRITICAL_CASES_TRACE.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/INDEPENDENT_CRITICAL_CASES_TRACE.csv).

---

## VI. TASK E — TÁI ĐỐI SOÁT TOÀN BỘ 6.524 CANDIDATES

Bảng phân loại candidate độc lập loại trừ lẫn nhau (Mutually Exclusive Partition) được kiểm chứng chính xác tuyệt đối:

```
TỔNG SỐ PRIMARY CANDIDATES: 6,524 (100.0%)
├── 1. MATCHED_TO_GT (Primary Match): 62 candidates (0.95%)
├── 2. SECONDARY_OR_DUPLICATE_GT_OVERLAP: 5 candidates (0.08%)
├── 3. UNMATCHED_ON_EXHAUSTIVELY_ANNOTATED_IMAGE: 5,231 candidates (80.18%)
│   ├── 3A. Verified False Positives trên 30 Certified Normal images: 1,534 candidates (23.51%)
│   └── 3B. Unmatched Noise trên 63 Defect GT images: 3,697 candidates (56.67%)
└── 4. UNLABELLED_SESSION_CANDIDATE: 1,226 candidates (18.79%)
```

### Đối chiếu kiểm tra tính toàn vẹn (Integrity Check):
- Tổng số dòng: đúng **6.524 candidates**.
- Mỗi candidate xuất hiện đúng một lần trong một phân nhóm duy nhất.
- $62 + 5 + 5.231 + 1.226 = \mathbf{6.524}$.
- $1.534 + 3.697 = \mathbf{5.231}$.
- Không có bất kỳ ứng viên nào bị đếm trùng hoặc bỏ sót.

Bảng phân loại chi tiết từng candidate có tại [INDEPENDENT_6524_CANDIDATE_RECONCILIATION.csv](file:///C:/Users/Admin/Documents/Module4_AIReturn/eval_results/V3D_FULL_EVALUATION_2026_11_20/INDEPENDENT_6524_CANDIDATE_RECONCILIATION.csv).

---

## VII. TASK F — XÁC MINH CÁC MẪU SỐ VÀ PHÂN ĐỊNH MẪU ẢNH (DENOMINATORS AUDIT)

Kiểm toán độc lập tái xác nhận các mẫu số cơ sở:
1. **Tổng số ảnh đánh giá:** **129 ảnh**.
   - `CERTIFIED_NORMAL_IMAGES`: **30 ảnh** (`INTACT_30` có chứng chỉ zero-defect).
   - `DEFECT_GT_IMAGES`: **63 ảnh** (thuộc D1..D5 có nhãn defect chi tiết).
   - `UNLABELLED_SESSION_IMAGES`: **36 ảnh** (session `uploads/` chưa có nhãn).
2. **Phân định 14 Core Cases và 49 Fresh Scenario Samples:**
   - **14 Core Cases:** Là 14 ảnh defect thuộc D1 được kế thừa từ benchmark ban đầu (gồm 7 ảnh B1, 4 ảnh B10, 2 ảnh B5, 1 ảnh B14).
   - **49 Fresh Scenario Samples:** Gồm đúng **1 ảnh mới trong D1** (`B10_01_front_crack_01`, GT 26, phát hiện bởi `PROP_0606`) và **48 ảnh kịch bản trong D2–D5** (12 ảnh $\times$ 4 scenarios).
   - Tổng cộng: $14 + (1 + 48) = \mathbf{63\text{ ảnh defect}}$.
   - Khẳng định: 48 GT thuộc D2–D5 và 1 GT mới ở D1 đều không được gộp lẫn lộn; kết quả phát hiện của ảnh mới ở D1 đạt $IoU = 0.7275, Cov = 0.8182$.

---

## VIII. BẢNG MÃ HASH SHA-256 CÁC TỆP DỮ LIỆU KIỂM TOÁN ĐỘC LẬP

Toàn bộ 7 tệp dữ liệu CSV mới được lưu trữ và bảo vệ tính toàn vẹn với mã SHA-256:

| Tên tệp artifact kiểm toán mới | SHA-256 Checksum |
| :--- | :--- |
| `INDEPENDENT_ALL_GT_CANDIDATE_EDGES.csv` | `e21560bdd39c65e1f06f2650ee5b4c7b253f25dc0d2da87849733fd363ecd758` |
| `INDEPENDENT_GT_DEGREE_SUMMARY.csv` | `1eaa6f60b8979f72732b559c3846d5aabc97315cb9179c5c02362a8a68182931` |
| `INDEPENDENT_CANDIDATE_DEGREE_SUMMARY.csv` | `f6b5e9db944abf7597de449b6b864dc58536c308f5ebd5da3df3b748ecf39390` |
| `INDEPENDENT_ONE_TO_ONE_MATCHING.csv` | `b62068400c1e62afa2343a86ec52291e0b7df195e8595c1d4bd4a507974f5266` |
| `INDEPENDENT_LOCALIZATION_QUALITY.csv` | `646381826f406ef15b031a2919d5a0372af252545c7d5b372323930987c45de2` |
| `INDEPENDENT_6524_CANDIDATE_RECONCILIATION.csv` | `0c088c3d1d6f7455482444f3f833790a62314fe85e232d665e51aca4d5f52f11` |
| `INDEPENDENT_CRITICAL_CASES_TRACE.csv` | `8872ed3a7dce675518b40302ea043fe709e61d8988e36ea8b72df777e4c48592` |

---
**Xác nhận tuân thủ:** Chế độ `STRICT READ-ONLY` được thực thi tuyệt đối. Tính toán được thực hiện độc lập từ bounding box gốc, không can thiệp mã nguồn hay trọng số mô hình.
