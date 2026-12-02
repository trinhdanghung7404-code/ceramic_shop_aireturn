# CONTROLLED EXPERIMENT PROTOCOL: BOUNDARY RECOVERY BRANCH FOR ORIGINAL PIPELINE

**Document ID:** `ORIGINAL-BOUNDARY-RECOVERY-PROTOCOL-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY PROTOCOL DESIGN — ZERO PRODUCTION CODE MODIFICATION  
**Target Component:** Rim Opening & Foot Pedestal Boundary Recovery (`core/pipeline.py`)  
**Baseline Verified:** Original Dual-Stream Architecture (`core/pipeline.py @ Module4_AIReturn`)  
**Evaluation Scope:** 22 Chip GTs (Primary Target) + 30 Certified Normal (Regression Control) + 41 Crack/Stain GTs  
**Status:** FROZEN EXPERIMENTAL DESIGN SPECIFICATION

---

## I. OBJECTIVE AND JUSTIFICATION

The reconciled root-cause audit (`ORIGINAL_CHIP_STAGE_ATTRITION_RECONCILED.csv`) established that exactly **10 out of the 20 truly missed Chip Ground Truths (50.0%)** were eliminated at Stage 2:
- 5 GTs located at the upper rim opening ($y \le 55\text{px}$).
- 5 GTs located at the bottom foot contact ring ($y \ge 830\text{px}$).

These defects were suppressed because Line 347 of `core/pipeline.py`:
```python
valid_inspect_mask = cv2.erode(common_vase, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
```
applies a uniform $15 \times 15$ elliptical kernel erosion across the entire vessel silhouette. This strips an 8-pixel margin along every boundary. Because physical impact damage (chips) naturally concentrates on the fragile outermost rims and contact pedestals, this protective erosion zeroed out `valid_inspect_mask`, permanently destroying the differential energy before candidate proposal generation.

**Experimental Goal:** Design an independent, non-destructive **Boundary Recovery Branch** that inspects the outermost rim and foot boundaries without weakening or modifying the baseline $15 \times 15$ interior inspection mask.

---

## II. ARCHITECTURAL REQUIREMENTS & CONSTRAINTS

```mermaid
flowchart TD
    A["Aligned Canvas Images (ret_bgr, ref_warped)"] --> B["common_vase Silhouette Mask"]
    B --> C["BASELINE BRANCH (Unchanged)"]
    C --> C1["15x15 Elliptical Erosion"]
    C1 --> C2["Baseline Differential Inspection"]
    C2 --> C3["Baseline Proposals Pool"]
    
    B --> D["BOUNDARY RECOVERY BRANCH (Independent)"]
    D --> D1["Pre-Eroded Vessel Spatial Reference"]
    D1 --> D2["Upper Rim Band (Curvature-Guided)"]
    D1 --> D3["Lower Foot Band (Shadow-Gated)"]
    D2 --> D4["Boundary Safeguards Gate"]
    D3 --> D4
    D4 --> D5["Boundary Proposals Pool"]
    
    C3 --> E["Proposal Merge & NMS Resolution (IoU >= 0.30)"]
    D5 --> E
    E --> F["Harmonized Defect Inspection Output"]
```

### 1. Absolute Preservation of the Baseline Branch
- The existing $15 \times 15$ erosion, CIELab differential engine, Local Search $K=7$, and Normal Veto in `core/pipeline.py` must remain completely intact.
- The baseline branch must continue to run independently and produce its standard candidate pool.

### 2. Pre-Eroded Vessel Mask as Spatial Reference
- The Boundary Recovery Branch must use `common_vase` (the raw binary intersection of `ret_fg` and `ref_fg_warped` prior to erosion) as its outer spatial bound.
- No pixel outside `common_vase` may be processed under any circumstances.

### 3. Decoupling of Rim and Foot Spatial Bands
The protocol rejects the assumption that a uniform vertical slice (such as $y_{norm} \le 0.08$) covers boundary defects:
1. **Upper Rim Boundary Zone ($\Omega_{rim}$):**
   - Must be defined dynamically by tracing the upper elliptical rim contour from the reference profile.
   - Depth: Band extending 12 pixels downward from the rim silhouette edge into the vessel opening.
2. **Lower Foot Boundary Zone ($\Omega_{foot}$):**
   - Defined between the vessel bottom edge and the contact surface limit:
     $$y \in [\text{bottom\_limit} - 25\text{px}, \text{bottom\_limit} - 2\text{px}]$$
   - Must dynamically exclude the lower 2 pixels where contact shadow noise resides.

---

## III. BOUNDARY PHYSICAL SAFEGUARDS

To prevent false alarms on Certified Normal images, any candidate generated in the Boundary Recovery Branch must pass four mandatory physical gates before qualification:

| Safeguard Gate | Physical Hazard | Mathematical / Algorithmic Formulation | Failure Action |
| :--- | :--- | :--- | :--- |
| **Gate B1: Silhouette Containment** | Background & shadow leakage | $\frac{\text{Area}(C \cap \text{common\_vase})}{\text{Area}(C)} \ge 0.95$ | Discard candidate immediately. |
| **Gate B2: Specular Rim Glare Filter** | Chandelier/glaze reflection on rim | $N_{\text{sat}} \le 2$ where $\text{sat} = (B, G, R \ge 245)$, AND $\text{min\_dL} \le -12.0$ | Discard candidate (reflection, not material loss). |
| **Gate B3: Grazing Tangent Ribbon Filter** | Lateral alignment phase disparity | Tangent angle $|\theta_{\text{edge}}| \le 75^\circ$ relative to horizontal rim line | Discard candidate (lateral sliver artifact). |
| **Gate B4: Table Shadow Offset** | Pedestal shadow line | Bounding box $y_{\text{max}} \le \text{bottom\_limit} - 2\text{px}$ | Discard candidate (pedestal contact shadow). |

---

## IV. CANDIDATE EVIDENCE REQUIREMENTS FOR MERGE

A boundary candidate $C_{\text{boundary}}$ generated by this branch may ONLY be merged into the primary candidate pool if it provides explicit physical defect evidence:
1. **Geometric Integrity:** Area $\ge 25\text{px}$, minimum dimension $\text{min}(w, h) \ge 5\text{px}$, solidity $\ge 0.22$.
2. **Luminance Depression:** The 10th percentile luminance difference must indicate true material absence:
   $$\text{p10}(\Delta L) \le -15.0$$
3. **High-Frequency Edge Relief:** Local Sobel gradient difference $\text{max\_sob} \ge 160.0$.
4. **Deduplication / Conflict Resolution:**
   - If $IoU(C_{\text{boundary}}, C_{\text{baseline}}) \ge 0.30$, retain the candidate with higher confidence; do not duplicate detections.
   - If no baseline candidate overlaps, insert $C_{\text{boundary}}$ with source tag `STREAM_BOUNDARY_RECOVERY`.

---

## V. CONTROLLED EVALUATION PLAN & ACCEPTANCE CRITERIA

Testing must follow this strict, frozen protocol on the identical 93-image benchmark:

### 1. Primary Target Evaluation (22 Chip GTs)
- **Primary Goal:** Recover the 10 Chip GTs lost at Stage 2:
  - `D1 B1_01_front_chip_00` (GT 3)
  - `D1 B1_02_back_chip_01` (GT 10)
  - `D1 B1_03_left_chip_01` (GT 16)
  - `D1 B10_01_front_chip_01` (GT 28)
  - `D2 B10_01_front_chip_01` (GT 28)
  - `D2 B10_02_back_chip_00` (GT 33)
  - `D3 B10_01_front_chip_01` (GT 28)
  - `D3 B10_02_back_chip_00` (GT 33)
  - `D4 B10_02_back_chip_00` (GT 33)
  - `D5 B10_02_back_chip_00` (GT 33)
- **Success Threshold:** Geometric detection ($IoU \ge 0.15 \lor Coverage \ge 0.50$) of at least **6 out of the 10 Stage-2 Chip GTs** (+27.3% Chip Recall).

### 2. Regression Controls (MANDATORY ZERO-TOLERANCE)
- **Normal Image Control (30 Certified Normal Images):**
  - **Requirement:** **30 / 30 Autonomous PASS (100.0%)**.
  - **False Alarm Allowance:** **EXACTLY ZERO (0) new false positives**.
  - Any proposal triggered on a normal rim or foot aborts the experiment.
- **Defect Regression Control (41 Crack and Stain GTs):**
  - **Requirement:** Baseline detection recall (13/21 Cracks, 17/20 Stains) must not decrease by even 1 GT.

*No source code modification is authorized in this turn.*
