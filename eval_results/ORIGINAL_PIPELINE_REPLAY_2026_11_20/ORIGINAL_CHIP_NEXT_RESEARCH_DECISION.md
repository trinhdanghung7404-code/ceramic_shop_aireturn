# SCIENTIFIC SYNTHESIS & NEXT RESEARCH DECISION: RECONCILED CHIP RECOVERY

**Document ID:** `ORIGINAL-CHIP-NEXT-RESEARCH-DECISION-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY DECISION SYNTHESIS — NO PRODUCTION MODIFICATION  
**Baseline Evaluated:** Original Dual-Stream Architecture (`core/pipeline.py @ Module4_AIReturn`)  
**Scope:** Reconciled Row-Level Evidence across 93 Benchmark Images  
**Status:** FINAL STRATEGIC RESEARCH DIRECTIVE

---

## I. SUMMARY OF RECONCILED VERIFIED FINDINGS

The bounded row-level reconciliation of the Original Pipeline's execution artifacts on the frozen 93-image benchmark has resolved all numerical and spatial ambiguities:

### 1. Chip Defect Universe (N = 22 GTs)
- **Exactly 20 Chip GTs were Truly Eliminated (Missed):**
  - **10 GTs (50.0% of missed):** Eliminated at **Stage 2 (Silhouette Mask Erosion & Base Exclusion)** because physical rim and pedestal boundaries were eroded away by the $15 \times 15$ elliptical kernel, zeroing differential energy.
  - **7 GTs (35.0% of missed):** Eliminated at **Stage 4 (Local Search K=7 Low-Contrast Dissipation)** because shallow chips on white porcelain glaze produced $\text{min\_dE} < 28.75$ and were zeroed out before contour extraction.
  - **2 GTs (10.0% of missed):** Eliminated at **Stage 6A (Monochrome Glaze Gate)** because they had low chroma ($< 8.0$) and lacked a Sobel crack gradient $\ge 450.0$.
  - **1 GT (5.0% of missed):** Eliminated at **Stage 5 (Morphological Closing Area Starvation)** because active pixels failed to reach the 35px area threshold.
- **Exactly 2 Chip GTs were Geometrically Detected (9.09%):**
  - `D5 B10_01_front_chip_00` (GT 27) and `D5 B10_01_front_chip_01` (GT 28) survived Stages 1–9 and were detected with $IoU \ge 0.17$, but were **misclassified as `STAIN`** due to surrounding artwork pigments.
- **Exactly 0 Chip GTs were Correct-Class Confirmed (0.0%).**

### 2. Geometrically Detected Defect Universe (N = 32 GTs)
- **23 GTs (71.88% of detected):** **Correct-Class Confirmed** (10 Cracks, 13 Stains).
- **9 GTs (28.12% of detected):** Detected as confirmed defects, but failed exact class identity matching:
  - **5 GTs (3 Cracks, 2 Chips in D5):** Misclassified as `STAIN` due to background artwork chroma contamination ($\ge 10.0$).
  - **4 GTs (1 Stain in D2, 3 Stains in D5):** Classified as `RIBBON` due to Stream 1 slender thread aspect-ratio priority ($L/W \ge 2.5$).
  - **0 GTs** were vetoed or held in human review.

### 3. False Positive Universe (N = 56 Classifications)
- **0 False Positives on Certified Normal Images (INTACT_30):** 100% normal specificity preserved.
- **5 Wrong-Class GT Detections:** The 5 D5 GTs classified as `STAIN`.
- **1 Duplicate Fragment:** A secondary crack contour on B10 GT 25.
- **50 Unmatched Surplus Detections on Defect Images:**
  - **17 Body Flank (34.0%):** Glaze illumination disparity and micro-contrast clusters.
  - **17 Body Artwork Core (34.0%):** Painting misalignment exceeding the 40.0 penalty offset.
  - **16 Rim Zone (32.0%):** 3D perspective disparity on elliptical rim openings.
  - **0 Base Foot Zone (0.0%).**
  - **0 Silhouette Lateral Edge (0.0%).**

---

## II. CLASSIFICATION OF RESEARCH HYPOTHESES

| Phenomenon | Classification | Evidentiary Basis |
| :--- | :--- | :--- |
| **Rim & Foot Chip Elimination by Stage 2 Mask Erosion** | **VERIFIED ROOT CAUSE** | 10 GT bounding boxes have 0.0% to 14.2% mask coverage due to Line 347 erosion. |
| **Interior Facet Chip Dissipation by Local Search K=7** | **VERIFIED ROOT CAUSE** | 7 GTs have $\text{min\_dE} < 28.75$ and zero pixels in `binary_defects` due to Line 451 clipping. |
| **Artwork Chroma Override causing D5 Misclassifications** | **VERIFIED ROOT CAUSE** | Line 838 hardcoded rule forces `pred_class = 3` when `mean_chroma >= 10.0`. |
| **Normal Image Immunity (100% PASS, 0 FP)** | **VERIFIED PROPERTY** | Zero false detections across all 30 Certified Normal images under baseline protocol. |
| **Artwork Penalty Leakage producing 17 Surplus FPs** | **STRONGLY SUPPORTED HYPOTHESIS** | Surplus FPs cluster on high-contrast floral/gold patterns exceeding the 40.0 penalty. |
| **Adaptive Boundary Masking recovering Rim Chips safely** | **UNVERIFIED (Requires Experiment 1)** | Needs empirical validation against Normal images to ensure 0 boundary false alarms. |
| **Dual-Gated Mechanical Relief recovering Facet Chips safely** | **UNVERIFIED (Requires Experiment 2)** | Needs empirical validation to prove gradient relief does not trigger on normal curvature. |

---

## III. DEFINITIVE EXPERIMENTAL DIRECTIVE: WHICH BRANCH TO TEST FIRST

### Decision: EXPERIMENT 1 (BOUNDARY RECOVERY BRANCH) MUST BE TESTED FIRST

#### Scientific Justification:
1. **Dominant Failure Share:** Stage 2 mask erosion accounts for **50.0% of all missed chips (10/20 GTs)**. Resolving this single bottleneck yields the highest potential recall gain (+50.0% chip proposal recovery).
2. **Architectural Cleanliness:** The boundary region ($\Omega_{rim}$ and $\Omega_{foot}$) is spatially decoupled from the complex interior body and artwork zones. It does not risk disturbing internal feature maps or classifier probabilities.
3. **Low Complexity & Verifiable Boundary Conditions:** The pre-eroded vessel mask `common_vase` is already computed at Line 343. Tapping it requires no model retraining, no hyperparameter search, and zero modification to baseline interior logic.

**Experiment 2 (Low-Contrast Mechanical Recovery)** should be developed second, after the boundary recovery protocol has proven safe on normal images.

---

## IV. SUCCESS & REGRESSION ACCEPTANCE CRITERIA

Any implementation of Experiment 1 must satisfy the following strict criteria on the frozen benchmark:

```
[PRIMARY GOAL]   Recover >= 6 of the 10 Stage-2 Chip GTs (IoU >= 0.15 or Cov >= 0.50)
[REGRESSION 1]   30 / 30 Certified Normal images MUST remain Autonomous PASS (100.0%)
[REGRESSION 2]   EXACTLY ZERO (0) new false positives on Certified Normal images
[REGRESSION 3]   Baseline Crack Recall (13/21) and Stain Recall (17/20) must NOT decrease
[ISOLATION]      Boundary Branch must operate in parallel; Baseline Branch remains UNMODIFIED
```

### Protocol Failure Triggers:
- If even a single normal image receives a `FAIL` or `NEEDS_REVIEW` due to a boundary candidate, the experiment is **immediately rejected**.
- If candidate merging introduces duplicate detections on baseline defects ($IoU \ge 0.30$), merging must be aborted.

---
*Certified under strict read-only research protocol. No production files were edited.*
