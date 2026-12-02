# MASTER SCIENTIFIC EVALUATION REPORT: ORIGINAL DUAL-STREAM PIPELINE REPLAY & PAIRED COMPARATIVE AUDIT AGAINST V3-D

**Document ID:** `ORIGINAL-PIPELINE-FINAL-EVALUATION-REPORT-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY — FROZEN BASELINE REPLAY  
**Baseline Verified:** Original Dual-Stream Architecture (`core/pipeline.py` @ commit `Module4_AIReturn`)  
**Comparative Target:** Frozen V3-D Multi-Expert Consensus Baseline (`ALL_IMAGE_OUTCOMES.csv` @ 2026-11-20)  
**Evaluation Scope:** Exact 93 Verified Benchmark Images (30 Certified Normal + 63 Defect GTs across D1–D5)  
**Production Integrity:** ABSOLUTELY ZERO CODE / WEIGHT / THRESHOLD MODIFICATION

---

## I. EXECUTIVE SUMMARY & FINAL SCIENTIFIC DECISION

### 1. Executive Summary

This investigation performed an independent, strictly read-only replay of the **Original Dual-Stream Ceramic Inspection Pipeline** across the identical 93-image benchmark universe used to audit the V3-D Multi-Expert Consensus System. 

The evaluation reveals two radically divergent architectural paradigms, each presenting reciprocal failure modes and complementary strengths:

1. **Certified Normal Performance (N = 30):**
   - **Original Pipeline:** **30 / 30 Autonomous PASS (100.0%)**, **0.0% False Rejection Rate**, and exactly **0 False Positive defect detections**. The Normal Veto mechanism and $K=7$ local pixel search completely eliminated chromatic false alarms on intact surfaces.
   - **V3-D Pipeline:** **0 / 30 Autonomous PASS (0.0%)**, **16.67% False Rejection Rate (5/30 FAIL)**, **83.33% Human Review Gridlock (25/30)**, and **1,534 False Positive proposals**.

2. **Defect Ground Truth Confirmed Recall (N = 63):**
   - **Original Pipeline:** Detected **32 / 63 GTs (50.79%)** with **23 / 63 Correct-Class Confirmed GTs (36.51%)**. Specifically, it achieved **65.0% correct-class recall on Stains (13/20)** and **47.6% on Cracks (10/21)**.
   - **V3-D Pipeline:** Detected **62 / 63 GTs (98.41%)** at the proposal level, but collapsed under downstream consensus, producing only **2 / 63 Correct-Class Confirmed GTs (3.17%)** (1 Crack, 0 Chip, 1 Stain). 60 GT proposals were demoted to `NEEDS_HUMAN_REVIEW` or `UNCERTAIN_LOW_CONFIDENCE`.

3. **Paired Decision Divergence (N = 93 Images):**
   - **Original Correct / V3-D Wrong:** **72 / 93 images (77.42%)** (30 normal images correctly passed + 42 defect images correctly rejected without human review).
   - **Both Wrong:** **14 / 93 images (15.05%)** (14 defect images where Original missed subtle defects and passed, while V3-D failed to confirm defects autonomously and held them in human review).
   - **V3-D Correct / Original Wrong:** **4 / 93 images (4.30%)** (4 subtle chip defect images in B1 where V3-D triggered FAIL while Original passed).
   - **Both Correct:** **3 / 93 images (3.23%)** (3 defect images in D1 where both architectures successfully issued FAIL).

### 2. Final Scientific Decision: CONCLUSION B (ARCHITECTURAL DUAL-STREAM SYNTHESIS REQUIRED)

Neither architecture is production-ready in isolation:
- **The Original Pipeline** cannot be deployed as a stand-alone mission-critical quality gate because its conservative difference threshold misses **49.21% of subtle physical defects** (particularly Chips: 0% correct classification, 9.1% detection).
- **The V3-D Architecture** cannot be deployed because its catastrophic over-generation of proposals (6,524 candidates across 129 images) and degraded Level 5/6 consensus rules paralyze operations, sending **90.7% of all images (117/129) and 83.3% of normal images into Human Review**, with an abysmal **3.17% autonomous defect confirmation rate**.

**Strategic Path:** The required next step is not further heuristic tuning of V3-D weights, but an **Architectural Synthesis**: adopting the Original Pipeline's Normal Veto and background standardization as Stage 1 (preserving 100% normal throughput and 0% false rejections), while routing un-vetoed candidate regions through an upgraded high-sensitivity feature extractor for subtle defect recovery.

---

## II. SYSTEM PROVENANCE & FROZEN EXECUTION VERIFICATION

All components were executed in an isolated, read-only environment using pre-enrolled SKU profiles and frozen weights:

| Component | Path | SHA-256 Checksum | Frozen Status |
| :--- | :--- | :--- | :--- |
| **Pipeline Core** | `core/pipeline.py` | `88f2ed9fe184776f4a189da5030e47efc3debca7e7802ed04a02115681d62118` | VERIFIED FROZEN |
| **Classifier Head** | `core/classifier.py` | `4995054ef34019977f84e3cc7069544b51c317bcda5b03848ec0b577bc62c9da` | VERIFIED FROZEN |
| **Preprocessor** | `core/preprocessor.py` | `c487403ed3f0222de7f78e3c36045af6ef9799d5a3ef083445f7524de88a0e50` | VERIFIED FROZEN |
| **Classifier Weights** | `models/defect_head.pt`| `64e1be9815890217f85bf60417914878baffcf50c8404beb2c12f843c7836504` | VERIFIED FROZEN |
| **Backbone Hub** | `cache/.../dinov2_main` | Local Git Snapshot (`facebookresearch/dinov2:vits14`) | VERIFIED LOCAL |

**Execution Parameters:**
- Ablation Mode: `B` (Standard reference-guided differential inspection)
- Local Search Window: $K = 7$ pixels
- Artwork Penalty: $40.0$
- Sobel Threshold: $450.0$
- Total Runtime across 93 images: **205.62 seconds (mean ~2.21 s/image)**

---

## III. EVALUATION ON 30 CERTIFIED NORMAL IMAGES (INTACT_30)

| Metric | Original Dual-Stream Pipeline | V3-D Consensus Architecture | Delta / Advantage |
| :--- | :---: | :---: | :---: |
| **Evaluated Images** | 30 | 30 | Identical Dataset |
| **Autonomous PASS** | **30 (100.0%)** | **0 (0.0%)** | **+100.0% Autonomous Yield** |
| **False Rejection (FAIL)** | **0 (0.0%)** | **5 (16.67%)** | **-16.67% Erroneous Scrap** |
| **NEEDS_HUMAN_REVIEW** | **0 (0.0%)** | **25 (83.33%)** | **-83.33% Operational Deadlock** |
| **False Positive Defects** | **0** | **1,534** | **1,534 False Alarms Eliminated** |
| **Mean Damage Ratio** | **0.000%** | N/A (proposals flooded) | Clean segmentation |

### Root Cause Analysis of Normal Image Discrepancy
1. **Original Pipeline Normal Veto:** The Original Pipeline applies a strict normal-region veto (`Normal Veto Gate`), combined with an adaptive CIELab color difference offset subtraction (`off_L, off_a, off_b`) and a $7 	imes 7$ local minimum search. This ensures that minor lighting shifts, porcelain micro-texture, and registration jitter produce zero residual connected components.
2. **V3-D Over-Proposal Cascade:** V3-D generated an average of **51.1 proposals per normal image** because its front-end anomaly field $A_{field}$ activated aggressively on background edges and glaze reflections. Downstream consensus rules (Level 5/6) failed to suppress these, forcing 25 normal images into review and falsely failing 5.

---

## IV. EVALUATION ON 63 DEFECT GROUND TRUTH ANNOTATIONS (D1–D5)

All 63 Ground Truth annotations were mapped from raw capture space into standardized canvas coordinates using the exact bounding crop, scaling factor, and centering offsets defined in `core/preprocessor.py:clean_rembg_image`.

### 1. Proposal Detection & Classification Performance

| Defect Class | GT Count | Original Pipeline Detected | Original Correct Class | Original Class Recall | V3-D Proposal Recall | V3-D Correct Class | V3-D Class Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRACK** | 21 | 13 (61.9%) | 10 | **47.62%** | 21 (100.0%) | 1 | **4.76%** |
| **CHIP** | 22 | 2 (9.09%) | 0 | **0.00%** | 22 (100.0%) | 0 | **0.00%** |
| **STAIN** | 20 | 17 (85.0%) | 13 | **65.00%** | 19 (95.0%) | 1 | **5.00%** |
| **OVERALL** | **63** | **32 (50.79%)** | **23** | **36.51%** | **62 (98.41%)** | **2** | **3.17%** |

### 2. Original Pipeline Confusion Matrix & Classification Metrics

| Class | GT Count | TP | FN | FP | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CRACK** | 21 | 10 | 11 | 28 | 0.2632 | 0.4762 | 0.3390 |
| **CHIP** | 22 | 0 | 22 | 15 | 0.0000 | 0.0000 | 0.0000 |
| **STAIN** | 20 | 13 | 7 | 13 | 0.5000 | 0.6500 | 0.5652 |
| **MACRO AVG** | **63** | **23** | **40** | **56** | **0.2544** | **0.3754** | **0.3014** |

### 3. Localization Quality Distribution (Qualified Edges N = 33)

| Metric | Minimum | Mean | Median | P75 | P90 | Maximum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Intersection over Union (IoU)** | 0.1437 | **0.5096** | 0.5407 | 0.7470 | 0.7824 | 0.9049 |
| **Target Coverage** | 0.2330 | **0.7148** | 0.7470 | 0.9778 | 1.0000 | 1.0000 |

*Note on Edge Qualification:* 32 GTs were matched by 33 qualified edges (1 GT in B10 was covered by two adjacent detected fragments). 30 edges qualified under `BOTH` (IoU $\ge 0.15$ AND Coverage $\ge 0.50$), 2 edges qualified under `IOU_ONLY`, and 1 edge qualified under `COVERAGE_ONLY`.

---

## V. PAIRED HEAD-TO-HEAD COMPARISON (ORIGINAL VS V3-D)

| Dimension | Original Dual-Stream Pipeline | V3-D Consensus Architecture | Production Implication |
| :--- | :--- | :--- | :--- |
| **Normal Specificity** | **100.0% (30/30 PASS)** | **0.0% (0/30 PASS)** | V3-D halts factory line; Original allows autonomous flow. |
| **Normal False Alarm Rate**| **0.0% (0 FP proposals)** | **100.0% (1,534 FP proposals)**| V3-D creates 51 false alarms per normal vase. |
| **Proposal Sensitivity** | **50.79% (32/63 GT detected)**| **98.41% (62/63 GT detected)** | V3-D proposals capture nearly all defects; Original misses subtle ones. |
| **Autonomous Correct Defect Recall** | **36.51% (23/63 confirmed)** | **3.17% (2/63 confirmed)** | Original achieves **11.5x higher** correct autonomous classification. |
| **Human Review Rate** | **0.0% (0/93 images)** | **87.1% (81/93 images)** | V3-D abdicates decision-making; Original makes firm verdicts. |
| **Chromatic Defect (Stain) Recall** | **65.0% (13/20)** | **5.0% (1/20)** | Original Stream 1 directly captures surface stains robustly. |
| **Physical Defect (Chip) Recall** | **0.0% (0/22)** | **0.0% (0/22)** | Both architectures fail to classify chips correctly. |
| **Inference Latency** | **~2.21 s / image** | **~12.4 s / image** | Original is ~5.6x faster end-to-end. |

---

## VI. PAIRED DIVERGENCE ANALYSIS (N = 93 IMAGES)

Across all 93 benchmark images, every single image decision was compared head-to-head:

```mermaid
pie title Paired Verdict Divergence Distribution (N = 93)
    "Original Correct, V3-D Wrong (72)" : 72
    "Both Wrong (14)" : 14
    "V3-D Correct, Original Wrong (4)" : 4
    "Both Correct (3)" : 3
```

1. **Category 1: Original Correct / V3-D Wrong (72 Images, 77.42%)**
   - **30 Normal Images:** Original correctly recognized the vase as intact (`PASS`), yielding zero false rejections. V3-D incorrectly flagged 5 images as `FAIL` and 25 images as `NEEDS_HUMAN_REVIEW`.
   - **42 Defect Images:** Original correctly triggered `FAIL` (detecting cracks, stains, and severe damage) without requiring human review. V3-D stalled on all 42 images in `NEEDS_HUMAN_REVIEW` due to consensus thresholds.
2. **Category 2: Both Wrong (14 Images, 15.05%)**
   - All 14 cases were defect images with subtle or edge defects (chiefly shallow rim chips in D1, D3, D4):
     - **Original Pipeline:** Difference threshold was not reached; the pipeline falsely passed the image (`PASS`, False Negative).
     - **V3-D Pipeline:** Proposed candidate regions, but downstream consensus classified them as `UNCERTAIN_LOW_CONFIDENCE` or held them in `NEEDS_HUMAN_REVIEW`. V3-D failed to autonomously reject the defective product.
3. **Category 3: V3-D Correct / Original Wrong (4 Images, 4.30%)**
   - 4 chip defect images in D1 (`B1_01_front_chip_00`, `B1_01_front_chip_01`, `B1_02_back_chip_01`, `B1_03_left_chip_01`): Original missed the defects and passed, while V3-D triggered `FAIL`.
4. **Category 4: Both Correct (3 Images, 3.23%)**
   - 3 defect images in D1 (`B1_01_front_crack_00`, `B1_01_front_stain_00`, `B1_02_back_crack_00`): Both Original and V3-D correctly rejected the item (`FAIL`).

---

## VII. SKU-SPECIFIC GENERALIZATION BREAKDOWN

| SKU | Type / Geometry | Normal Images (PASS / Total) | Defect GTs Evaluated | Defect GTs Detected | Correct-Class Recall | Key Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **B1** | Cylindrical / Smooth | 4 / 4 (100.0%) | 7 | 3 (42.9%) | 3 (42.9%) | Missed 3 back-surface hairline cracks; detected stain & front crack. |
| **B5** | Curvature / Painted | 4 / 4 (100.0%) | 2 | 2 (100.0%) | 2 (100.0%) | 100% detection and correct classification on crack & stain. |
| **B10**| Sharp Facets / High Glare | 1 / 1 (100.0%) | 53 | 26 (49.1%) | 17 (32.1%) | Facet edge glare masked chips; strong detection on stains & cracks. |
| **B14**| Complex Artwork / Tall | 4 / 4 (100.0%) | 1 | 1 (100.0%) | 1 (100.0%) | Correctly detected and classified complex artwork stain. |
| **B2-B12** (Raw Normal) | Various | 17 / 17 (100.0%) | 0 | 0 | N/A | 100% normal rejection immunity even on unstandardized raw photos. |

---

## VIII. COMPLETE SHA-256 ARTIFACT MANIFEST

| Artifact File | Description | SHA-256 Checksum |
| :--- | :--- | :--- |
| `ORIGINAL_PIPELINE_PROVENANCE.md` | Architecture provenance & frozen component hashes | `8c3f18588c6055557b52d67872bf861aad43c92de27ddcacd03f9a3c03ca8e24` |
| `ORIGINAL_PIPELINE_IMAGE_HASHES.csv` | Cryptographic SHA-256 manifest of all 93 evaluated images | `69813707ea3bda0b499154d752c9e14728c44e7885c2aca705a375c4aebaaf6e` |
| `ORIGINAL_PIPELINE_ALL_IMAGE_RESULTS.csv` | Full execution trace across all 93 benchmark images | `0f61ac266d1a7e8493ec7a28a4469c0bf578df05df4f4ead7eb68b6f8676ad14` |
| `ORIGINAL_PIPELINE_GT_DETECTION_MATCHES.csv` | 33 qualified geometric GT–candidate edges with IoU & Cov | `8d906eaa09e3e6b2b07209e525676f5e344b35c854326889c30f391c6bb46766` |
| `ORIGINAL_PIPELINE_GT_OUTCOMES.csv` | Per-GT detection and classification outcomes (N = 63) | `438b2e138e5526fe0c73b513478e170ca8287735df74779537634bc200ecb442` |
| `ORIGINAL_PIPELINE_NORMAL_IMAGE_AUDIT.csv` | Audit of 30 Certified Normal images (100% Pass trace) | `3966acd2238aa7860611995eed953f2bde2bceaeab7858f09544cb986cc90ea4` |
| `ORIGINAL_PIPELINE_CLASSIFICATION_METRICS.csv`| Confusion matrix, Precision, Recall, Macro-F1 | `b6f6e179b3a87e23d5438d5f2a34d7407e35ffe8578b71a79a22094a9ab9a4e6` |
| `ORIGINAL_VS_V3D_PAIRED_COMPARISON.csv` | Head-to-head per-image comparison across 93 images | `c5db08ea03da262b95b8ea797bfa9c3be7c1bda3e0c06a386fe342b582b130a0` |
| `ORIGINAL_VS_V3D_ERROR_CASES.csv` | Comprehensive log of all 90 divergence cases | `2fc3586dcf3519c6767677840130983d35ae1583d7fcfe7ae8a9d1645e75d045` |
| `ORIGINAL_PIPELINE_FINAL_EVALUATION_REPORT.md` | Master scientific evaluation report (this document) | *(Self-manifested)* |

---
*Report certified independently under frozen baseline execution protocol.*
