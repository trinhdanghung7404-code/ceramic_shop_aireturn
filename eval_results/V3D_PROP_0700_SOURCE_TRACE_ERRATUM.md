# V3-D PROP_0700 FINAL SOURCE-LEVEL NUMERICAL TRACE ERRATUM
**Document ID:** V3D-PROP0700-SOURCE-TRACE-ERRATUM-2026-11-20  
**Execution Mode:** STRICT READ-ONLY PRODUCTION — EXISTING SOURCE & DATASET RECONCILIATION  
**Target Candidate:** `B1_02_back_chip_00::PROP_0700`  
**Status:** FULLY RECONCILED & SOURCE-VERIFIED TECHNICAL ADDENDUM  

---

## I. MÂU THUẪN VÀ NGUYÊN NHÂN GỐC (ROOT CAUSE RESOLUTION)

### 1. Phân tích mâu thuẫn số học đã chỉ ra
Trong tài liệu `V3D_FINAL_NUMERICAL_PROVENANCE_MICRO_ERRATUM.md`, văn bản đã ghi nhận:
- $S_{\text{crack}} = 0.016624$
- $S_{\text{chip}} = 0.500000$
- $S_{\text{stain}} = 0.068832$
- $P = 0.4582006218$

Phép tính kiểm tra trực tiếp:
$$(1 - 0.016624) \times (1 - 0.500000) \times (1 - 0.068832) = 0.983376 \times 0.500000 \times 0.931168 = \mathbf{0.457844131584} \neq 0.4582006218$$

### 2. Phân định bốn khả năng (Cases A, B, C, D)
Đối soát trực tiếp mã nguồn và tệp dữ liệu gốc `v3d_all_extracted_features_for_root_cause.json` cho thấy:

- **TRƯỜNG HỢP A (XÁC NHẬN CHÍNH XÁC): Cả ba điểm số Expert đã bị chép sai trong văn bản Micro Erratum.**
  - Trong quá trình soạn thảo tài liệu trước, người viết đã vô tình chép các biến nháp từ đầu tệp script kiểm tra (các giá trị nháp gán tĩnh tạm thời trước khi tải JSON, trong đó giá trị $0.016624$ vốn thuộc về candidate `PROP_0493`).
  - Trong script thực nghiệm `verify_micro_erratum.py`, các biến nháp này ngay sau đó đã bị ghi đè (overwritten) bởi dữ liệu thật từ JSON:
    $$s_{\text{crack}} = 0.0253, \quad s_{\text{chip}} = 0.4999, \quad s_{\text{stain}} = 0.06$$
  - Khi script tính tích ức chế từ dữ liệu thật:
    $$P = (1.0 - 0.0253) \times (1.0 - 0.4999) \times (1.0 - 0.06) = 0.9747 \times 0.5001 \times 0.94 = \mathbf{0.4582006218000000}$$
    Script xuất ra đúng $0.4582006218$, nhưng văn bản Markdown lại sao chép nhầm dòng text nháp chưa ghi đè.
- **TRƯỜNG HỢP B (BÁC BỎ):** Giá trị $P = 0.4582006218$ hoàn toàn chính xác theo đúng đầu vào thực tế của pipeline.
- **TRƯỜNG HỢP C (BÁC BỎ):** Candidate ID `PROP_0700` (`B1_02_back_chip_00`) và toàn bộ feature vector được trích xuất hoàn toàn khớp với GT `B1_02_back_chip_00` (IoU = 0.7406, Coverage = 0.9556).
- **TRƯỜNG HỢP D (BÁC BỎ):** Công thức trong production code `v3/experts/other.py:49` hoàn toàn là công thức chuẩn $P = (1 - s_{\text{crack}})(1 - s_{\text{chip}})(1 - s_{\text{stain}})$, không có sự sai lệch công thức.

---

## II. ĐỐI SOÁT NGUỒN ĐỘC LẬP TẠI ĐÚNG CANDIDATE PROP_0700 (10 CHỈ SỐ)

Dữ liệu trích xuất trực tiếp từ bản ghi gốc của candidate `B1_02_back_chip_00::PROP_0700` trong `v3d_all_extracted_features_for_root_cause.json`:

```json
{
  "sample_id": "B1_02_back_chip_00",
  "cand_id": "PROP_0700",
  "gt_class": "CHIP",
  "iou": 0.7405812701829925,
  "cov": 0.9555555555555556,
  "A_total": 3.25,
  "crack_raw": 0.0253,
  "chip_raw": 0.4999,
  "stain_raw": 0.06,
  "other_raw": 0.4582,
  "other_energy_factor": 1.0,
  "other_suppression": 0.4582
}
```

### 10 Chỉ số chi tiết đầy đủ độ chính xác (Full-Precision Trace):

1. **Crack Expert Output:**
   - Trong `v3/experts/crack.py:108`: Hàm `evaluate()` trả về `round(final_score, 4)`.
   - Với $max\_dL\_dep = 9.0$: $\phi = \frac{1}{1 + e^{2.55}} \approx 0.07242649$.
   - Điểm thô chưa làm tròn: $raw\_crack = 0.35 \times \phi = 0.02534927$.
   - Điểm đầu ra của Crack Expert: **`0.0253`**.

2. **Chip Expert Output:**
   - Trong `v3/experts/chip.py:175`: Trả về `round(final_score, 4)`.
   - Candidate thuộc dạng `SURFACE_BODY_CHIP`, $s_{\text{rough}} = 0.9998$, $s_{\text{specular}} = 0.0$.
   - Điểm thô chưa làm tròn: $raw\_chip = 0.5 \times 0.9998 = 0.49990000$.
   - Điểm đầu ra của Chip Expert: **`0.4999`**.

3. **Stain Expert Output:**
   - Trong `v3/experts/stain.py:148`: Trả về `round(final_score, 4)`.
   - Với $max\_dE\_chroma = 3.16$: $s_{\text{chroma}} = \frac{1}{1 + e^{2.368}} \approx 0.08564563$, $s_{\text{flat}} = 1.0$, $s_{\text{fill}} = 0.0$.
   - Điểm thô chưa làm tròn: $raw\_stain = 0.70 \times s_{\text{chroma}} = 0.05995194$.
   - Điểm đầu ra của Stain Expert: **`0.06`** (hoặc `0.0600`).

4. **Suppression Product ($P$):**
   - Trong kiến trúc production `v3/pipeline_v3.py:162-167`:
     ```python
     other_eval = self.other_expert.evaluate(
         candidate=cand,
         score_crack=crack_eval["score"],  # 0.0253
         score_chip=chip_eval["score"],    # 0.4999
         score_stain=stain_eval["score"]   # 0.06
     )
     ```
   - Trong `v3/experts/other.py:49`:
     $$P = (1.0 - 0.0253) \times (1.0 - 0.4999) \times (1.0 - 0.06) = 0.9747 \times 0.5001 \times 0.94 = \mathbf{0.4582006218000000}$$
   - *(Ghi chú so sánh: Nếu tính bằng điểm sub-evidence hoàn toàn chưa làm tròn: $P_{\text{unrounded}} = (1 - 0.02534927)(1 - 0.4999)(1 - 0.05995194) = 0.458200885172$. Độ lệch giữa 2 cách chỉ là $2.63 \times 10^{-7}$, đều làm tròn ra $0.4582$).*

5. **OtherExpert Energy Factor ($E$):**
   - Với $A_{\text{total}} = 3.25$:
     $$z = 4.0 \times (3.25 - 0.70) = 10.20 \in [-15.0, 15.0]$$
   - Giá trị bằng chứng dị thường:
     $$E = \sigma(10.20) = \frac{1}{1 + e^{-10.20}} = \mathbf{0.9999628310628971}$$

6. **Baseline A0 Raw Score ($R_{A0}$):**
   - Tính trực tiếp trong runtime:
     $$R_{A0} = E \times P = 0.9999628310628971 \times 0.4582006218000000 = \mathbf{0.4581835909699078}$$

7. **Counterfactual A3 Raw Score ($R_{A3}$):**
   - Giả định phản thực tế $E \equiv 1.0$:
     $$R_{A3} = 1.0 \times P = \mathbf{0.4582006218000000}$$

8. **True Full-Precision Score Delta ($\Delta R_{\text{true}}$):**
   - Độ lệch thực sự giữa A3 và A0:
     $$\Delta R_{\text{true}} = R_{A3} - R_{A0} = P(1 - E) = \mathbf{1.703083009219 \times 10^{-5}}$$

9. **JSON Serialized A0 Raw Score:**
   - Trong `v3/experts/other.py:57`: `round(final_score, 4)`
     $$\operatorname{round}(R_{A0}, 4) = \mathbf{0.4582}$$
     Khớp chính xác với trường `"other_raw": 0.4582` trong tệp `v3d_all_extracted_features_for_root_cause.json`.

10. **Serialization Error và Truncation Artifacts:**
    - Sai số làm tròn khi serialize ra JSON:
      $$\text{Err}_{\text{serial}} = R_{A0} - 0.4582 = 0.4581835909699078 - 0.4582 = \mathbf{-1.640903009220 \times 10^{-5}}$$
    - Độ lệch giả phát sinh khi lấy giá trị JSON 4 chữ số thập phân trừ trực tiếp $P$:
      $$\Delta R_{\text{pseudo}} = P - 0.4582 = 0.4582006218 - 0.4582000000 = \mathbf{6.217999999891 \times 10^{-7}}$$
    - Quan hệ nhất quán hoàn hảo:
      $$\Delta R_{\text{true}} - \Delta R_{\text{pseudo}} = -\text{Err}_{\text{serial}} = +1.640903009220 \times 10^{-5}$$

---

## III. BẢNG TỔNG HỢP CANDIDATE-LEVEL NUMERICAL TRACE

| Thuộc tính / Chỉ số | Giá trị trong Micro Erratum (Cũ) | Giá trị Source-Level Xác minh (Mới) | Đánh giá sai lệch |
| :--- | :---: | :---: | :--- |
| **Candidate ID** | `PROP_0700` | `PROP_0700` | Trùng khớp tuyệt đối |
| **Image / GT ID** | `B1_02_back_chip_00` | `B1_02_back_chip_00` | Trùng khớp tuyệt đối |
| **$A_{\text{total}}$** | `3.25` | `3.2500000000` | Trùng khớp tuyệt đối |
| **$S_{\text{crack}}$ Input** | `0.016624` *(Ghi nhầm)* | **`0.0253000000`** | Đính chính giá trị nguồn JSON |
| **$S_{\text{chip}}$ Input** | `0.500000` *(Ghi nhầm)* | **`0.4999000000`** | Đính chính giá trị nguồn JSON |
| **$S_{\text{stain}}$ Input** | `0.068832` *(Ghi nhầm)* | **`0.0600000000`** | Đính chính giá trị nguồn JSON |
| **Suppression Product $P$** | `0.4582006218` | **`0.4582006218000000`** | Khớp chính xác $100\%$ với $(1-0.0253)(1-0.4999)(1-0.06)$ |
| **Energy Factor $E$** | `0.9999628310628971` | **`0.9999628310628971`** | Khớp chính xác $100\%$ với $\sigma(10.20)$ |
| **Baseline Raw $R_{A0}$** | `0.4581835909699078` | **`0.4581835909699078`** | Khớp chính xác $100\%$ với $E \times P$ |
| **Counterfactual Raw $R_{A3}$**| `0.4582006218` | **`0.4582006218000000`** | Khớp chính xác $100\%$ với $1.0 \times P$ |
| **True Delta $\Delta R_{\text{true}}$**| `1.703083009e-05` | **`1.703083009219e-05`** | Khớp chính xác $100\%$ |
| **Serialized JSON Raw** | `0.4582` | **`0.4582`** | Khớp trường `"other_raw"` trong JSON |
| **JSON Pseudo-Delta** | `6.218e-07` | **`6.217999999891e-07`** | Xuất phát từ $P - 0.4582$ |
| **Serialization Error** | `-1.6409e-05` | **`-1.640903009220e-05`** | Độ lệch truncation 4 số lẻ |

---

## IV. BẢO TỒN NGUYÊN VẸN ARTIFACT VÀ XÁC THỰC SHA256 (STRICT READ-ONLY)

Tất cả các tài liệu lịch sử được bảo tồn nguyên vẹn. Tệp phụ lục này bổ sung và đính chính độc lập cho sai sót sao chép văn bản trong `V3D_FINAL_NUMERICAL_PROVENANCE_MICRO_ERRATUM.md`.

### 1. Bảng hàm băm SHA256 Production Source Code
Tất cả 8 tệp mã nguồn lõi của hệ thống V3 được kiểm tra và xác nhận không có bất kỳ thay đổi nào:

| Tệp mã nguồn | Đường dẫn tương đối | Hàm băm SHA256 | Trạng thái |
| :--- | :--- | :--- | :---: |
| `crack.py` | `v3/experts/crack.py` | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` | BẢO TOÀN |
| `chip.py` | `v3/experts/chip.py` | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` | BẢO TOÀN |
| `stain.py` | `v3/experts/stain.py` | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` | BẢO TOÀN |
| `other.py` | `v3/experts/other.py` | `9034235a8095fde2f04717ff8007cde38c5f5be6e2d8c0926ca5f4eada1c9864` | BẢO TOÀN |
| `consensus.py` | `v3/fusion/consensus.py` | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` | BẢO TOÀN |
| `pipeline_v3.py` | `v3/pipeline_v3.py` | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` | BẢO TOÀN |
| `proposer.py` | `v3/proposal/proposer.py` | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` | BẢO TOÀN |
| `quota_manager.py` | `v3/proposal/quota_manager.py` | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` | BẢO TOÀN |

### 2. Tệp Erratum mới phát hành
- Đường dẫn hệ thống: `eval_results/V3D_PROP_0700_SOURCE_TRACE_ERRATUM.md`
- Đường dẫn Artifact: `C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32/V3D_PROP_0700_SOURCE_TRACE_ERRATUM.md`

### 3. Kết luận chứng thực
Vết số học tại candidate `B1_02_back_chip_00::PROP_0700` giữa:
1. Ba đầu ra Expert ($0.0253$, $0.4999$, $0.0600$),
2. Tích ức chế $P = 0.4582006218000000$,
3. Bằng chứng dị thường $E = 0.9999628310628971$,
4. Điểm thô $R_{A0} = 0.4581835909699078$,
5. Điểm tuần tự hóa trong JSON `other_raw` ($0.4582$),

đã được kiểm chứng toán học khớp nối hoàn toàn $100\%$.  
Dấu chứng nhận trạng thái: **PROP_0700 NUMERICAL TRACE: VERIFIED**.
