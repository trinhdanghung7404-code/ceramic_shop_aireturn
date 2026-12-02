# CONTROLLED EXPERIMENT PROTOCOL: LOW-CONTRAST MECHANICAL RECOVERY BRANCH

**Document ID:** `ORIGINAL-LOW-CONTRAST-RECOVERY-PROTOCOL-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY PROTOCOL DESIGN — ZERO PRODUCTION CODE MODIFICATION  
**Target Component:** Interior Facet & Shallow Body Chip Recovery (`core/pipeline.py`)  
**Baseline Verified:** Original Dual-Stream Architecture (`core/pipeline.py @ Module4_AIReturn`)  
**Evaluation Scope:** 7 Low-Contrast Chip GTs (Primary Target) + 30 Certified Normal (Regression Control)  
**Status:** FROZEN EXPERIMENTAL DESIGN SPECIFICATION

---

## I. OBJECTIVE AND ARCHITECTURAL BOTTLENECK

The reconciled root-cause audit (`ORIGINAL_CHIP_STAGE_ATTRITION_RECONCILED.csv`) identified that exactly **7 Chip Ground Truths (35.0% of missed chips)** were eliminated at Stage 4:
- All 7 are shallow mechanical chips located on the interior facet ridges of SKU B10 (GT 27 and GT 34 across D1, D2, D3, D4) and B1 body (`B1_01_front_chip_01` in D1).

### The Irreversible Stage 4 Bottleneck
In the current baseline (`core/pipeline.py:451-454`):
```python
confirmed_score = np.clip((min_dE_full - 25.0) / 25.0, 0.0, 1.0)
confirmed_score[~valid_inspect_mask] = 0.0
binary_defects = (confirmed_score > 0.15).astype(np.uint8) * 255
```
Because shallow chips expose white porcelain bisque under white glaze, the chromatic shift is near zero ($\Delta a, \Delta b \approx 0$). The Local Search $K=7$ finds matching white glaze pixels within a 7-pixel radius, pulling $\text{min\_dE}$ down to $17.65 – 24.80$.

The threshold `confirmed_score > 0.15` requires:
$$\text{min\_dE} > 25.0 + (0.15 \times 25.0) = \mathbf{28.75}$$
Because $\text{min\_dE} < 28.75$, the pixel values are hard-clipped to $0.0$. 

> [!CRITICAL]
> **Architectural Constraint:** It is mathematically impossible to recover these defects by lowering thresholds in Stage 5 or Stage 6, because `binary_defects` is already completely empty in those regions. An independent recovery path **MUST tap into the continuous unthresholded feature maps BEFORE Line 451**.

---

## II. ARCHITECTURAL DESIGN: PRE-THRESHOLDING MECHANICAL TAP POINT

```mermaid
flowchart TD
    A["Aligned CIELab & Grayscale Arrays"] --> B["Stage 4: Local Search K=7"]
    B --> C["min_dE_full Continuous Array"]
    
    C --> D["BASELINE PATH (Unchanged)"]
    D --> D1["Hard Threshold dE > 28.75"]
    D1 --> D2["binary_defects"]
    D2 --> D3["Baseline Contour Extraction"]
    
    B --> E["MECHANICAL RECOVERY PATH (Independent)"]
    E --> E1["Tap Unthresholded Feature Maps BEFORE Line 451"]
    E1 --> E2["Luminance Depression Map: dL <= -12.0"]
    E1 --> E3["Sobel Relief Difference: dSobel >= 180.0"]
    E1 --> E4["Top-Hat Morphological Cavity Map"]
    E2 --> E5["Dual-Gated Mechanical Proposal Generation"]
    E3 --> E5
    E4 --> E5
    E5 --> E6["Mechanical Safeguards Filter"]
    E6 --> E7["Mechanical Candidates Pool"]
    
    D3 --> F["Candidate Merge & NMS Deduplication (IoU >= 0.30)"]
    E7 --> F
    F --> G["Final Unified Inspection Candidates"]
```

### 1. Independent Feature Tap Point (Before Line 451)
The Mechanical Recovery Branch extracts candidate proposals directly from the raw, unthresholded difference arrays:
1. **Local Luminance Depression Map ($\Delta L_{\text{min}}$):**
   $$\Delta L_{\text{min}}(x, y) = r\_lab[x, y, 0] - \min_{(dx, dy) \in K \times K} p\_padded[x+dx, y+dy, 0]$$
2. **High-Frequency Sobel Relief Difference ($\Delta \text{Sobel}$):**
   $$\Delta \text{Sobel}(x, y) = \max\left(0, \text{mag\_ret}(x, y) - \text{mag\_ref\_dil}(x, y)\right)$$
3. **Morphological Cavity Filter (Black-Hat Transform):**
   $$\text{Cavity}(x, y) = \text{BlackHat}_{9 \times 9}\left(\text{ret\_gray}\right)$$

### 2. Dual-Gated Mechanical Proposal Condition
A region is flagged as an eligible mechanical chip candidate if and only if it satisfies both physical criteria:
$$\left(\Delta L_{\text{min}} \le -12.0 \land \Delta \text{Sobel} \ge 180.0\right) \lor \left(\text{Cavity} \ge 15.0 \land \text{Area} \ge 25\text{px}\right)$$
This decouples physical depression detection from color difference ($\Delta E$).

---

## III. FALSE-ALARM SAFEGUARDS AGAINST GLAZE AND ARTWORK NOISE

Because gradient and luminance differences can activate on painted patterns and glaze curvature, this branch implements three strict isolation safeguards:

| Safeguard Gate | Target Artifact | Mathematical Rule | Action |
| :--- | :--- | :--- | :--- |
| **Gate M1: Artwork Zone Exclusion** | Painting edges & gold borders | Candidate overlap with `artwork_zone` $> 0.20$ | Discard candidate immediately. |
| **Gate M2: Curvature Gradient Rejection**| Smooth lighting gradients on curved body | Contour perimeter-to-area compactness $\frac{P^2}{4\pi A} \le 3.5$ (requires localized closed crater) | Discard open or linear gradients. |
| **Gate M3: Normal Porcelain Glaze Floor** | Minor porcelain grain & glaze waviness | Depression depth $\Delta L_{\text{min}} > -8.0$ | Discard weak surface texture. |

---

## IV. CANDIDATE DEDUPLICATION & MERGING PROTOCOL

1. **Spatial Conflict Resolution:**
   - For every mechanical candidate $C_{\text{mech}}$ and baseline candidate $C_{\text{base}}$:
     $$\text{If } IoU(C_{\text{mech}}, C_{\text{base}}) \ge 0.30 \implies \text{Retain single candidate; transfer mechanical flags.}$$
2. **Classification Routing:**
   - Candidates generated solely by the Mechanical Recovery Branch are explicitly tagged with `source = STREAM_MECHANICAL_RECOVERY`.
   - In neural classification (Stage 10), they bypass the Monochrome Glaze Gate (Line 734) which previously killed low-chroma candidates.

---

## V. CONTROLLED EVALUATION PLAN & ACCEPTANCE CRITERIA

Testing must be executed on the frozen 93-image benchmark without modifying baseline code:

### 1. Primary Target (7 Low-Contrast Chip GTs)
- `D1 B1_01_front_chip_01` (GT 4)
- `D1 B10_01_front_chip_00` (GT 27)
- `D2 B10_01_front_chip_00` (GT 27)
- `D2 B10_02_back_chip_01` (GT 34)
- `D3 B10_02_back_chip_01` (GT 34)
- `D4 B10_01_front_chip_00` (GT 27)
- `D4 B10_02_back_chip_01` (GT 34)
- **Success Criteria:** Detection of at least **4 out of the 7 low-contrast Chip GTs** ($IoU \ge 0.15 \lor Coverage \ge 0.50$).

### 2. Regression Controls (MANDATORY ZERO-TOLERANCE)
- **Normal Image Control (30 Certified Normal Images):**
  - **Requirement:** **30 / 30 Autonomous PASS (100.0%)**.
  - **False Alarm Allowance:** **EXACTLY ZERO (0) new false positives**.
  - If even a single proposal is generated on an intact vase body, the experiment is deemed a failure.
- **Defect Regression Control (41 Crack and Stain GTs):**
  - Baseline detection and classification recall on Cracks and Stains must remain strictly $\ge$ baseline levels.

*No source code modification is authorized in this turn.*
