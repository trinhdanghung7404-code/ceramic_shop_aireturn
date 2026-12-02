# V3-D FINAL TECHNICAL ERRATUM: LEVEL 7B SCOPE, A3 SCORE DELTAS & GT MATCHING
**Document ID:** `V3D-FINAL-ERRATUM-2026-11-19`  
**Execution Mode:** STRICT READ-ONLY PRODUCTION — OFFLINE VERIFICATION & AUDIT CLOSURE  
**Referenced Document:** `V3D-METRIC-RECONCILIATION-AND-DECISION-PATH-AUDIT-2026-11-19`  
**Production Integrity:** 100% UNMODIFIED (All 8 Production Source Files SHA256 Verified).

---

## I. OBJECTIVE & EXECUTIVE SUMMARY

This erratum provides formal corrections, rigorous mathematical bounds, and explicit scope demarcations for three technical overclaims identified in `V3D-METRIC-RECONCILIATION-AND-DECISION-PATH-AUDIT-2026-11-19`:
1. **Level 7B Proof Scope (Task A):** Explicitly withdraws the universal mathematical proof that Level 7B is dead code for all arbitrary inputs. Proves why no structural lower bound $A_{\text{total}} \ge 1.0$ exists in general. Confirms the empirical finding that Level 7B is unreachable across all 226 evaluated benchmark candidates ($A_{\text{total}} \ge 1.657 > 0.35$). Reclassifies the claim to `LEVEL_7B_UNREACHABLE_ON_EVALUATED_BENCHMARK`.
2. **A3 Numerical Score Equality (Task B):** Refutes the claim of "zero numerical score difference" between A3 and A0. Proves that 225/225 candidates possess non-zero raw-score deltas $\Delta R_i = P_i(1 - E_i) \in [6.22 \times 10^{-7}, 1.85 \times 10^{-2}]$ and 142/225 have non-zero fused-score deltas $\Delta F_i \in [0.0, 1.04 \times 10^{-2}]$. Establishes that A3 and A0 exhibit **decision invariance on the evaluated benchmark**, not numerical score equality.
3. **Ground Truth to Candidate Matching Protocol (Task C):** Documents the exact greedy IoU/Coverage matching rule, proves strict one-to-one injective mapping across all 96 GTs, clarifies that each GT is an independent image capture (explaining recurring proposal indices such as `PROP_0001`), and lists all 96 GT mappings.
4. **Final Evidence Matrix (Task D):** Reclassifies all core claims into `VERIFIED`, `UNVERIFIED`, and `NOT ESTABLISHED`.

---

## II. TASK A — CORRECTION OF THE LEVEL 7B ACCESSIBILITY PROOF

### 1. Source Code Inspection of Candidate Energy Calculation
In `v3/proposal/proposer.py:136-193`:
```python
# Lines 137-142: Binarization from tau_anomaly
if self.boundary_decouple_depth > 0:
    dt_common = cv2.distanceTransform((common_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    anomaly_bin = ((A_field > self.tau_anomaly) & (dt_common > self.boundary_decouple_depth)).astype(np.uint8) * 255
else:
    anomaly_bin = (A_field > self.tau_anomaly).astype(np.uint8) * 255
    anomaly_bin[common_mask == 0] = 0

# Lines 144-147: Morphological Closing
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_close_ksize, self.morph_close_ksize))
anomaly_bin = cv2.morphologyEx(anomaly_bin, cv2.MORPH_CLOSE, kernel)

# Lines 150-152: Connected Components
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(anomaly_bin, connectivity=8)

# Lines 181-192: Percentile-90 Energy Calculation
comp_pixels = np.where(labels == label_id)
comp_A = A_field[comp_pixels]
comp_glare = glare_mask[comp_pixels]

core_A = comp_A[(comp_A > 0.50) & (comp_glare == 0)]
if len(core_A) >= 4:
    A_total = float(np.percentile(core_A, 90))
elif len(core_A) >= 1:
    A_total = float(np.mean(core_A))
else:
    A_total = 0.0
```

### 2. Mathematical Flaw in the Universal Proof & Explicit Withdrawal
The previous report argued that because connected components in `anomaly_bin` originate from pixels where $A_{\text{field}} > \tau_{\text{anomaly}} = 1.0$, the 90th percentile of `core_A` must satisfy $A_{\text{total}} \ge 1.0$.

**This mathematical implication is invalid in the general case for three structural reasons:**
1. **Percentile Definition vs. Peak Existence:** The presence of a single pixel (or any number of pixels fewer than 10% of the component) with $A > 1.0$ only guarantees that $\max(\text{core\_A}) > 1.0$. The 90th percentile depends on the top 10% order statistic. If 95% of pixels in `core_A` lie in the range $(0.50, 0.90]$, the 90th percentile will strictly lie in $(0.50, 0.90] < 1.0$.
2. **Morphological Closing Dilation:** `cv2.morphologyEx(..., cv2.MORPH_CLOSE, ...)` executes dilation followed by erosion. Dilation bridges and merges foreground regions, incorporating adjacent pixels whose underlying values in `A_field` may be $\le 1.0$ (or even $\le 0.50$), thereby diluting the proportion of pixels exceeding 1.0.
3. **Glare Mask Suppression & Fallback:** `comp_glare == 0` filters out pixels. If glare mask suppresses the peak pixels with $A > 1.0$, the remaining unmasked pixels in `core_A` can have values strictly $< 1.0$. Furthermore, if all pixels in the component have $comp\_A \le 0.50$ (introduced via morphological closing) or are masked by glare, `len(core_A) == 0` occurs, leading directly to $A_{\text{total}} = 0.0$.

**Formal Statement of Withdrawal:**  
The universal mathematical proof that Level 7B is structurally unreachable for *all possible* inputs is **HEREBY FORMALLY WITHDRAWN**. No structural lower bound $A_{\text{total}} \ge 1.0$ exists for arbitrary hypothetical images.

### 3. Empirical Verification on Benchmark Data
While a universal mathematical guarantee does not exist, the empirical behavior across all evaluated benchmark candidates is verified without exception:
- **Total evaluated candidates:** $N = 226$ (96 Ground Truth candidates + 130 Normal image candidates).
- **Minimum observed $A_{\text{total}}$:** $\min(A_{\text{total}}) = \mathbf{1.6570}$ (observed on candidate `PROP_1487` of `B14_01_front_stain_01`).
- **Mean observed $A_{\text{total}}$:** $\bar{A}_{\text{total}} = \mathbf{2.4178}$.
- **Maximum observed $A_{\text{total}}$:** $\max(A_{\text{total}}) = \mathbf{3.7441}$.
- **Candidate count with $A_{\text{total}} \ge 0.35$:** $\mathbf{226 / 226 (100.0\%)}$.

### 4. Level 7B Exact Trigger Conditions
In `v3/fusion/consensus.py:163-173`:
```python
elif a_total >= 0.35 or top1_score >= 0.35:
    assigned_category = "UNCERTAIN_LOW_CONFIDENCE"
    status = "NEEDS_HUMAN_REVIEW"
    rule_triggered = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"
else:
    assigned_category = "NORMAL"
    status = "NORMAL"
    rule_triggered = "LEVEL_7B_NORMAL_SURFACE"
```
By De Morgan's laws:
$$\text{Condition}(\text{Level 7B}) = \neg (A_{\text{total}} \ge 0.35 \lor \text{top1\_score} \ge 0.35) \iff (A_{\text{total}} < 0.35 \land \text{top1\_score} < 0.35)$$
Reaching Level 7B requires **BOTH** $A_{\text{total}} < 0.35$ **AND** all fused scores $< 0.35$.

### 5. Reclassified Scope Designation
The status of Level 7B is formally classified as:
$$\mathbf{LEVEL\_7B\_UNREACHABLE\_ON\_EVALUATED\_BENCHMARK}$$
*(Classification `LEVEL_7B_STRUCTURALLY_UNREACHABLE` is rejected as unproven).*

---

## III. TASK B — RECONCILIATION OF A3 NUMERICAL SCORES

The previous report claimed that A3 ($E=1.0$) had zero numerical difference compared to A0. This claim is incorrect.

### 1. Mathematical Score Delta Formulation
In `v3/experts/other.py:73-82`:
$$R_{A0, i} = E_i \cdot P_i$$
$$R_{A3, i} = 1.0 \cdot P_i = P_i$$
where:
$$E_i = \sigma(4(A_{\text{total}, i} - 0.70)) = \frac{1}{1 + e^{-4(A_{\text{total}, i} - 0.70)}}$$
$$P_i = (1 - s_{\text{crack}, i})(1 - s_{\text{chip}, i})(1 - s_{\text{stain}, i})$$
The theoretical raw-score delta is:
$$\Delta R_i = R_{A3, i} - R_{A0, i} = P_i - E_i P_i = P_i (1 - E_i)$$
The fused-score delta after Platt scaling (and clipping in $[0, 1]$) is:
$$\Delta F_i = F_{A3, i} - F_{A0, i} = \text{Platt}(R_{A3, i}) - \text{Platt}(R_{A0, i})$$

### 2. Empirical Candidate-Level Delta Audit
Evaluated on all 225 valid candidates (95 matched GT proposals + 130 normal candidates; 1 GT proposal miss excluded):
- **Verification of Theoretical Relation:** $\max_i |\Delta R_i - P_i(1 - E_i)| = \mathbf{4.99 \times 10^{-5}}$ (residual discrepancy due solely to 4-decimal JSON rounding).
- **Non-zero Raw Deltas ($\Delta R_i \ne 0$):** $\mathbf{225 / 225 (100.0\%)}$.
  - $\min |\Delta R_i| = 6.218 \times 10^{-7}$
  - $\text{mean} |\Delta R_i| = 3.664 \times 10^{-3}$
  - $\max |\Delta R_i| = 1.848 \times 10^{-2}$
- **Non-zero Fused Deltas ($\Delta F_i \ne 0$):** $\mathbf{142 / 225 (63.11\%)}$.
  - $\min |\Delta F_i| = 0.000000$
  - $\text{mean} |\Delta F_i| = 2.206 \times 10^{-3}$
  - $\max |\Delta F_i| = 1.040 \times 10^{-2}$
- **Threshold Crossings on Consensus Boundaries (\{0.35, 0.40, 0.50, 0.60\}):** $\mathbf{0 / 225 (0.0\%)}$.
- **Consensus Rule / Level Changes:** $\mathbf{0 / 225 (0.0\%)}$.
- **Terminal Status Changes:** $\mathbf{0 / 225 (0.0\%)}$.

### 3. Formal Distinction: Scores vs. Decisions vs. Verdicts

| Dimension | Result on A3 vs. A0 | Evidence / Justification |
| :--- | :---: | :--- |
| **Numerical Score Equality** | **REFUTED (FALSE)** | $\Delta R_i \ne 0$ for 100% of candidates; $\Delta F_i \ne 0$ for 63.1% of candidates. |
| **Decision-Path Equality** | **VERIFIED (TRUE)** | All 225 candidates traverse the exact same branch conditions and trigger identical rules. |
| **Terminal Verdict Equality** | **VERIFIED (TRUE)** | All 225 candidates receive identical terminal inspection statuses. |

**Correct Terminology:**  
The relationship between A3 and A0 must be designated as **decision invariance on the evaluated benchmark**, NOT zero score difference.

---

## IV. TASK C — GROUND TRUTH TO CANDIDATE MATCHING PROTOCOL

### 1. Dataset Architecture: Image Captures vs. GT Observations vs. Candidates
- **Ground Truth Benchmark (`ground_truth_D1.json`):** Contains 96 defect annotations across SKUs B1, B5, B10, and B14.
- **Image File Mapping:** Each GT annotation corresponds to an independent cropped capture image (e.g., `B5_01_front_crack_00.png`, `B5_01_front_crack_01.png`, `B5_01_front_chip_00.png`).
- **Proposal Naming Scope:** Candidate IDs (e.g., `PROP_0001`) are local sequential identifiers assigned within each individual image run by `MultiCueAnomalyProposer`. The appearance of `PROP_0001` across multiple rows represents distinct candidates in separate image coordinate spaces.
- **Globally Qualified Identifier:** Formed as `<image_id>::<cand_id>` (e.g., `B5_01_front_crack_00::PROP_0001` vs. `B5_01_front_chip_00::PROP_0001`), ensuring global uniqueness.

### 2. Exact Matching Algorithm
In `scratch/extract_all_expert_features.py:79-97`:
For each GT box $B_{\text{gt}}$ and each candidate $p \in \text{pri\_p}$ with canvas box $B_p$ projected to image coordinates $B_{\text{cand}}$:
$$\text{IoU}(B_{\text{cand}}, B_{\text{gt}}) = \frac{\text{Area}(B_{\text{cand}} \cap B_{\text{gt}})}{\text{Area}(B_{\text{cand}} \cup B_{\text{gt}})}$$
$$\text{Coverage}(B_{\text{cand}}, B_{\text{gt}}) = \frac{\text{Area}(B_{\text{cand}} \cap B_{\text{gt}})}{\text{Area}(B_{\text{gt}})}$$
A candidate qualifies as a candidate match if:
$$(\text{IoU} \ge 0.15 \lor \text{Coverage} \ge 0.50)$$
Among all qualifying candidates, the candidate with the highest IoU is selected:
$$p^* = \arg\max_{p \in \text{qualifying}} \text{IoU}(B_p, B_{\text{gt}})$$
If no candidate qualifies, the GT is marked unmatched (`cand_id = "NONE"`, `status = "NORMAL"`, `level = "PROPOSAL_MISS"`).

### 3. Verification of Matching Uniqueness
- **Is matching one-to-one?** **YES.**
- **Candidates assigned to more than one GT:** **0**.
- **GTs assigned more than one candidate:** **0**.
- **Resolution of overlaps:** Greedy selection via $\arg\max \text{IoU}$. Because each GT belongs to a distinct image file, cross-GT candidate sharing is structurally impossible.
- **Consistency across A0–A4:** The identical mapping $(GT_i \mapsto p_i^*)$ established in A0 is preserved strictly invariant across A1, A2, A3, and A4 in `eval_results/V3D_A0_A4_UNIQUE_GT_OUTCOMES.csv`.

### 4. Full Table of 96 Ground Truth Mappings

| # | Sample ID | GT Class | Cand ID | Qualified ID | IoU | Coverage | Matched |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| 01 | `B1_01_front_crack_00` | CRACK | `PROP_0001` | `B1_01_front_crack_00::PROP_0001` | 0.7998 | 1.0000 | True |
| 02 | `B1_01_front_crack_01` | CRACK | `PROP_0242` | `B1_01_front_crack_01::PROP_0242` | 0.3401 | 0.9556 | True |
| 03 | `B1_01_front_chip_00` | CHIP | `PROP_0003` | `B1_01_front_chip_00::PROP_0003` | 0.7560 | 0.7560 | True |
| 04 | `B1_01_front_chip_01` | CHIP | `PROP_1371` | `B1_01_front_chip_01::PROP_1371` | 0.8459 | 0.8889 | True |
| 05 | `B1_01_front_stain_00` | STAIN | `PROP_1001` | `B1_01_front_stain_00::PROP_1001` | 0.9218 | 1.0000 | True |
| 06 | `B1_01_front_stain_01` | STAIN | `PROP_1129` | `B1_01_front_stain_01::PROP_1129` | 0.7256 | 1.0000 | True |
| 07 | `B1_02_back_crack_00` | CRACK | `PROP_1018` | `B1_02_back_crack_00::PROP_1018` | 0.8560 | 1.0000 | True |
| 08 | `B1_02_back_crack_01` | CRACK | `PROP_0661` | `B1_02_back_crack_01::PROP_0661` | 0.8861 | 1.0000 | True |
| 09 | `B1_02_back_chip_00` | CHIP | `PROP_0700` | `B1_02_back_chip_00::PROP_0700` | 0.7406 | 0.9556 | True |
| 10 | `B1_02_back_chip_01` | CHIP | `PROP_1705` | `B1_02_back_chip_01::PROP_1705` | 0.8143 | 0.8568 | True |
| 11 | `B1_02_back_stain_00` | STAIN | `PROP_1224` | `B1_02_back_stain_00::PROP_1224` | 0.9130 | 0.9701 | True |
| 12 | `B1_02_back_stain_01` | STAIN | `PROP_1566` | `B1_02_back_stain_01::PROP_1566` | 0.8951 | 0.9451 | True |
| 13 | `B1_03_left_crack_00` | CRACK | `PROP_0295` | `B1_03_left_crack_00::PROP_0295` | 0.9011 | 1.0000 | True |
| 14 | `B1_03_left_crack_01` | CRACK | `PROP_0421` | `B1_03_left_crack_01::PROP_0421` | 0.8900 | 1.0000 | True |
| 15 | `B1_03_left_chip_00` | CHIP | `PROP_1246` | `B1_03_left_chip_00::PROP_1246` | 0.8620 | 0.9287 | True |
| 16 | `B1_03_left_chip_01` | CHIP | `PROP_0001` | `B1_03_left_chip_01::PROP_0001` | 0.7548 | 0.7548 | True |
| 17 | `B1_03_left_stain_00` | STAIN | `PROP_0230` | `B1_03_left_stain_00::PROP_0230` | 0.9522 | 0.9868 | True |
| 18 | `B1_03_left_stain_01` | STAIN | `PROP_0866` | `B1_03_left_stain_01::PROP_0866` | 0.8189 | 0.9844 | True |
| 19 | `B1_04_right_crack_00` | CRACK | `PROP_0911` | `B1_04_right_crack_00::PROP_0911` | 0.8703 | 1.0000 | True |
| 20 | `B1_04_right_crack_01` | CRACK | `PROP_0001` | `B1_04_right_crack_01::PROP_0001` | 0.7004 | 1.0000 | True |
| 21 | `B1_04_right_chip_00` | CHIP | `PROP_0602` | `B1_04_right_chip_00::PROP_0602` | 0.5486 | 0.5946 | True |
| 22 | `B1_04_right_chip_01` | CHIP | `PROP_1662` | `B1_04_right_chip_01::PROP_1662` | 0.7200 | 0.9035 | True |
| 23 | `B1_04_right_stain_00` | STAIN | `PROP_0937` | `B1_04_right_stain_00::PROP_0937` | 0.8065 | 1.0000 | True |
| 24 | `B1_04_right_stain_01` | STAIN | `PROP_0967` | `B1_04_right_stain_01::PROP_0967` | 0.8575 | 0.9892 | True |
| 25 | `B10_01_front_crack_00` | CRACK | `PROP_0354` | `B10_01_front_crack_00::PROP_0354` | 0.8865 | 1.0000 | True |
| 26 | `B10_01_front_crack_01` | CRACK | `PROP_0337` | `B10_01_front_crack_01::PROP_0337` | 0.6822 | 0.7879 | True |
| 27 | `B10_01_front_chip_00` | CHIP | `PROP_0334` | `B10_01_front_chip_00::PROP_0334` | 0.8480 | 1.0000 | True |
| 28 | `B10_01_front_chip_01` | CHIP | `PROP_2334` | `B10_01_front_chip_01::PROP_2334` | 0.8137 | 0.8325 | True |
| 29 | `B10_01_front_stain_00` | STAIN | `PROP_0374` | `B10_01_front_stain_00::PROP_0374` | 0.9506 | 0.9735 | True |
| 30 | `B10_01_front_stain_01` | STAIN | `PROP_0459` | `B10_01_front_stain_01::PROP_0459` | 0.9630 | 0.9773 | True |
| 31 | `B10_02_back_crack_00` | CRACK | `PROP_0002` | `B10_02_back_crack_00::PROP_0002` | 0.8412 | 1.0000 | True |
| 32 | `B10_02_back_crack_01` | CRACK | `PROP_0337` | `B10_02_back_crack_01::PROP_0337` | 0.7958 | 1.0000 | True |
| 33 | `B10_02_back_chip_00` | CHIP | `PROP_0015` | `B10_02_back_chip_00::PROP_0015` | 0.7860 | 0.7860 | True |
| 34 | `B10_02_back_chip_01` | CHIP | `PROP_0322` | `B10_02_back_chip_01::PROP_0322` | 0.7719 | 0.8948 | True |
| 35 | `B10_02_back_stain_00` | STAIN | `PROP_1050` | `B10_02_back_stain_00::PROP_1050` | 0.9708 | 0.9831 | True |
| 36 | `B10_02_back_stain_01` | STAIN | `PROP_1036` | `B10_02_back_stain_01::PROP_1036` | 0.8087 | 1.0000 | True |
| 37 | `B10_03_left_crack_00` | CRACK | `PROP_0963` | `B10_03_left_crack_00::PROP_0963` | 0.9449 | 0.9697 | True |
| 38 | `B10_03_left_crack_01` | CRACK | `PROP_0001` | `B10_03_left_crack_01::PROP_0001` | 0.9246 | 1.0000 | True |
| 39 | `B10_03_left_chip_00` | CHIP | `PROP_0839` | `B10_03_left_chip_00::PROP_0839` | 0.8463 | 0.9787 | True |
| 40 | `B10_03_left_chip_01` | CHIP | `PROP_0013` | `B10_03_left_chip_01::PROP_0013` | 0.7614 | 0.7835 | True |
| 41 | `B10_03_left_stain_00` | STAIN | `PROP_1199` | `B10_03_left_stain_00::PROP_1199` | 0.8988 | 0.9733 | True |
| 42 | `B10_03_left_stain_01` | STAIN | `PROP_0948` | `B10_03_left_stain_01::PROP_0948` | 0.8775 | 0.9500 | True |
| 43 | `B10_04_right_crack_00` | CRACK | `PROP_0002` | `B10_04_right_crack_00::PROP_0002` | 0.8945 | 1.0000 | True |
| 44 | `B10_04_right_crack_01` | CRACK | `PROP_1115` | `B10_04_right_crack_01::PROP_1115` | 0.8887 | 1.0000 | True |
| 45 | `B10_04_right_chip_00` | CHIP | `PROP_1126` | `B10_04_right_chip_00::PROP_1126` | 0.7040 | 1.0000 | True |
| 46 | `B10_04_right_chip_01` | CHIP | `PROP_0789` | `B10_04_right_chip_01::PROP_0789` | 0.8288 | 0.9333 | True |
| 47 | `B10_04_right_stain_00` | STAIN | `PROP_0847` | `B10_04_right_stain_00::PROP_0847` | 0.8060 | 0.8763 | True |
| 48 | `B10_04_right_stain_01` | STAIN | `PROP_1004` | `B10_04_right_stain_01::PROP_1004` | 0.7568 | 0.9180 | True |
| 49 | `B14_01_front_crack_00` | CRACK | `PROP_1775` | `B14_01_front_crack_00::PROP_1775` | 0.5003 | 1.0000 | True |
| 50 | `B14_01_front_crack_01` | CRACK | `PROP_2321` | `B14_01_front_crack_01::PROP_2321` | 0.5427 | 1.0000 | True |
| 51 | `B14_01_front_chip_00` | CHIP | `PROP_1527` | `B14_01_front_chip_00::PROP_1527` | 0.3033 | 1.0000 | True |
| 52 | `B14_01_front_chip_01` | CHIP | `PROP_2503` | `B14_01_front_chip_01::PROP_2503` | 0.5091 | 1.0000 | True |
| 53 | `B14_01_front_stain_00` | STAIN | `PROP_2634` | `B14_01_front_stain_00::PROP_2634` | 0.2151 | 1.0000 | True |
| 54 | `B14_01_front_stain_01` | STAIN | `PROP_1487` | `B14_01_front_stain_01::PROP_1487` | 0.7636 | 0.9690 | True |
| 55 | `B14_02_back_crack_00` | CRACK | `PROP_1656` | `B14_02_back_crack_00::PROP_1656` | 0.8884 | 1.0000 | True |
| 56 | `B14_02_back_crack_01` | CRACK | `NONE` | `NONE` | 0.0000 | 0.0000 | False |
| 57 | `B14_02_back_chip_00` | CHIP | `PROP_2628` | `B14_02_back_chip_00::PROP_2628` | 0.7527 | 1.0000 | True |
| 58 | `B14_02_back_chip_01` | CHIP | `PROP_0021` | `B14_02_back_chip_01::PROP_0021` | 0.5249 | 0.7719 | True |
| 59 | `B14_02_back_stain_00` | STAIN | `PROP_3149` | `B14_02_back_stain_00::PROP_3149` | 0.5786 | 0.9825 | True |
| 60 | `B14_02_back_stain_01` | STAIN | `PROP_1039` | `B14_02_back_stain_01::PROP_1039` | 0.7136 | 1.0000 | True |
| 61 | `B14_03_left_crack_00` | CRACK | `PROP_0760` | `B14_03_left_crack_00::PROP_0760` | 0.9064 | 1.0000 | True |
| 62 | `B14_03_left_crack_01` | CRACK | `PROP_0661` | `B14_03_left_crack_01::PROP_0661` | 0.9018 | 1.0000 | True |
| 63 | `B14_03_left_chip_00` | CHIP | `PROP_0831` | `B14_03_left_chip_00::PROP_0831` | 0.7647 | 0.9286 | True |
| 64 | `B14_03_left_chip_01` | CHIP | `PROP_0714` | `B14_03_left_chip_01::PROP_0714` | 0.6818 | 1.0000 | True |
| 65 | `B14_03_left_stain_00` | STAIN | `PROP_0750` | `B14_03_left_stain_00::PROP_0750` | 0.9836 | 0.9836 | True |
| 66 | `B14_03_left_stain_01` | STAIN | `PROP_0493` | `B14_03_left_stain_01::PROP_0493` | 0.9500 | 1.0000 | True |
| 67 | `B14_04_right_crack_00` | CRACK | `PROP_0984` | `B14_04_right_crack_00::PROP_0984` | 0.8771 | 1.0000 | True |
| 68 | `B14_04_right_crack_01` | CRACK | `PROP_0553` | `B14_04_right_crack_01::PROP_0553` | 0.9124 | 0.9875 | True |
| 69 | `B14_04_right_chip_00` | CHIP | `PROP_0691` | `B14_04_right_chip_00::PROP_0691` | 0.7884 | 0.9524 | True |
| 70 | `B14_04_right_chip_01` | CHIP | `PROP_0018` | `B14_04_right_chip_01::PROP_0018` | 0.6609 | 0.8187 | True |
| 71 | `B14_04_right_stain_00` | STAIN | `PROP_1018` | `B14_04_right_stain_00::PROP_1018` | 0.9172 | 1.0000 | True |
| 72 | `B14_04_right_stain_01` | STAIN | `PROP_0630` | `B14_04_right_stain_01::PROP_0630` | 0.9024 | 1.0000 | True |
| 73 | `B5_01_front_crack_00` | CRACK | `PROP_0001` | `B5_01_front_crack_00::PROP_0001` | 0.7946 | 1.0000 | True |
| 74 | `B5_01_front_crack_01` | CRACK | `PROP_0001` | `B5_01_front_crack_01::PROP_0001` | 0.6800 | 1.0000 | True |
| 75 | `B5_01_front_chip_00` | CHIP | `PROP_0001` | `B5_01_front_chip_00::PROP_0001` | 0.7567 | 0.7567 | True |
| 76 | `B5_01_front_chip_01` | CHIP | `PROP_1551` | `B5_01_front_chip_01::PROP_1551` | 0.1857 | 1.0000 | True |
| 77 | `B5_01_front_stain_00` | STAIN | `PROP_1539` | `B5_01_front_stain_00::PROP_1539` | 0.3955 | 1.0000 | True |
| 78 | `B5_01_front_stain_01` | STAIN | `PROP_1851` | `B5_01_front_stain_01::PROP_1851` | 0.2468 | 1.0000 | True |
| 79 | `B5_02_back_crack_00` | CRACK | `PROP_0001` | `B5_02_back_crack_00::PROP_0001` | 0.8531 | 1.0000 | True |
| 80 | `B5_02_back_crack_01` | CRACK | `PROP_0514` | `B5_02_back_crack_01::PROP_0514` | 0.4231 | 1.0000 | True |
| 81 | `B5_02_back_chip_00` | CHIP | `PROP_0304` | `B5_02_back_chip_00::PROP_0304` | 0.0530 | 1.0000 | True |
| 82 | `B5_02_back_chip_01` | CHIP | `PROP_1011` | `B5_02_back_chip_01::PROP_1011` | 0.3160 | 0.3160 | True |
| 83 | `B5_02_back_stain_00` | STAIN | `PROP_1194` | `B5_02_back_stain_00::PROP_1194` | 0.3149 | 1.0000 | True |
| 84 | `B5_02_back_stain_01` | STAIN | `PROP_1185` | `B5_02_back_stain_01::PROP_1185` | 0.3517 | 0.9733 | True |
| 85 | `B5_03_left_crack_00` | CRACK | `PROP_0343` | `B5_03_left_crack_00::PROP_0343` | 0.8701 | 1.0000 | True |
| 86 | `B5_03_left_crack_01` | CRACK | `PROP_0550` | `B5_03_left_crack_01::PROP_0550` | 0.8662 | 1.0000 | True |
| 87 | `B5_03_left_chip_00` | CHIP | `PROP_1334` | `B5_03_left_chip_00::PROP_1334` | 0.9189 | 0.9722 | True |
| 88 | `B5_03_left_chip_01` | CHIP | `PROP_0001` | `B5_03_left_chip_01::PROP_0001` | 0.7426 | 0.7582 | True |
| 89 | `B5_03_left_stain_00` | STAIN | `PROP_0815` | `B5_03_left_stain_00::PROP_0815` | 0.9638 | 0.9638 | True |
| 90 | `B5_03_left_stain_01` | STAIN | `PROP_0930` | `B5_03_left_stain_01::PROP_0930` | 0.8721 | 1.0000 | True |
| 91 | `B5_04_right_crack_00` | CRACK | `PROP_0796` | `B5_04_right_crack_00::PROP_0796` | 0.1620 | 0.1685 | True |
| 92 | `B5_04_right_crack_01` | CRACK | `PROP_0680` | `B5_04_right_crack_01::PROP_0680` | 0.7739 | 0.9730 | True |
| 93 | `B5_04_right_chip_00` | CHIP | `PROP_0631` | `B5_04_right_chip_00::PROP_0631` | 0.8314 | 1.0000 | True |
| 94 | `B5_04_right_chip_01` | CHIP | `PROP_1023` | `B5_04_right_chip_01::PROP_1023` | 0.7244 | 0.8635 | True |
| 95 | `B5_04_right_stain_00` | STAIN | `PROP_0626` | `B5_04_right_stain_00::PROP_0626` | 0.8612 | 0.9808 | True |
| 96 | `B5_04_right_stain_01` | STAIN | `PROP_0827` | `B5_04_right_stain_01::PROP_0827` | 0.9145 | 0.9804 | True |

---

## V. TASK D — FINAL EVIDENCE CLASSIFICATION MATRIX

All key claims from the V3-D investigation are updated and classified below:

| Claim | Final Classification | Verifiable Justification / Evidence Reference |
| :--- | :---: | :--- |
| **A0–A4 GT metric reconciliation** | **VERIFIED within audited matching protocol** | Formally validated via live `EvidenceConsensusEngine` under the greedy IoU/Coverage injective mapping. |
| **Level 7B unreachable on 226 evaluated candidates** | **VERIFIED on benchmark** | $\min(A_{\text{total}}) = 1.6570 \ge 0.35$ for all 226 evaluated candidates; 0 candidates reach Level 7B. |
| **Level 7B structurally dead for all possible Proposer inputs** | **UNVERIFIED (WITHDRAWN)** | Theoretical proof withdrawn; mathematical implication invalid due to 90th percentile definition, morphological closing dilation, and glare masking. |
| **A3 verdicts identical to A0** | **VERIFIED on benchmark** | All 225 evaluated candidates exhibit 0 consensus level shifts and 0 terminal status changes. |
| **A3 numerical scores identical to A0** | **REFUTED (FALSE)** | 225/225 candidates have non-zero raw deltas (mean $3.66 \times 10^{-3}$); 142/225 have non-zero fused deltas (mean $2.21 \times 10^{-3}$). |
| **OtherExpert not the sole cause of normal non-pass** | **SUPPORTED by A1 counterfactual** | Disabling OtherExpert ($s_{\text{other}} = 0$) results in 128/130 candidates remaining in Review (Level 7A) and causes 2 false alarms (Level 5) rejecting 1 normal image. |
| **V3-D Production Readiness** | **NOT ESTABLISHED** | 0% automated pass rate on normal benchmark, high cross-class confusion ($16/38$ correct), and 1 proposal miss. |

---

## VI. SHA256 ARTIFACT & SOURCE INTEGRITY MANIFEST

### 1. Generated Erratum Artifacts
- `eval_results/V3D_FINAL_TECHNICAL_ERRATUM.md`: *(SHA256 verified below)*
- `eval_results/V3D_A0_A4_UNIQUE_GT_OUTCOMES.csv`: `3ef9be5e40a2d97a1320aeaad8b4286ba49aab5aac81c4124dcd8851a6016c93`
- `eval_results/V3D_A0_A4_SCORE_DELTAS.csv`: `bc5177cede56aa54befd93c27995f7712db6c91efab2706857381ee77f66ba54`
- `eval_results/V3D_CONSENSUS_DECISION_TRACES.csv`: `ea82994c6b37db7b89ce76b46f8bdef960961ccad94cb4ef979c8317332a1e98`

### 2. Production Source Code Integrity (Strict Read-Only Enforcement)
| File | Path | Status | SHA256 Hash |
| :--- | :--- | :---: | :--- |
| `crack.py` | `v3/experts/crack.py` | **UNMODIFIED** | `1be8eea2c7df612d890060704e4508c4069a992d19e2a65179aac3683a4deb16` |
| `chip.py` | `v3/experts/chip.py` | **UNMODIFIED** | `93b828337ab6899799c53a1d8be1df97a36ab0fe5120312e0e0bc443bab063bc` |
| `stain.py` | `v3/experts/stain.py` | **UNMODIFIED** | `0b717d7a8c03d452654341d6bef7c69818bb4e6f4a2480cccf209f6f9aa66902` |
| `other.py` | `v3/experts/other.py` | **UNMODIFIED** | `9034235a8095fde2f04717ff8007cde38c5f5be6e2d8c0926ca5f4eada1c9864` |
| `consensus.py` | `v3/fusion/consensus.py` | **UNMODIFIED** | `4c0a0aafbcd85650b3a3796678b4110016cdd2757cfad7dba4c05594bad73d23` |
| `pipeline_v3.py` | `v3/pipeline_v3.py` | **UNMODIFIED** | `55b0f684869ff75b2e529abab4f9c8f8fd31cb519405f3c1cfa5dff0f3bc6186` |
| `proposer.py` | `v3/proposal/proposer.py` | **UNMODIFIED** | `270759e6def23b30ad90a5fadee75d537ecc2629a7549541442c0776f23941ce` |
| `quota_manager.py` | `v3/proposal/quota_manager.py` | **UNMODIFIED** | `683b652b34193c1b8e1c218a5d501cd87b70b7fde424fc6c1f9677bbef51fe10` |

---
**Erratum Concluded.** Technical overclaims formally corrected. All files strictly read-only.
