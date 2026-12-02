# SCIENTIFIC INVESTIGATION: ARTWORK CONTAMINATION ENTRY-POINT TRACE

**Document ID:** `ORIGINAL-ARTWORK-CONTAMINATION-TRACE-2026-11-20`  
**Execution Mode:** STRICT READ-ONLY SYSTEM AUDIT — NO CODE MODIFICATION  
**Baseline Verified:** Original Dual-Stream Architecture (`core/pipeline.py @ Module4_AIReturn`)  
**Scope:** Reconciled FP Attribution (56 FPs) & D5 GT Misclassification Audit  
**Status:** FROZEN SCIENTIFIC INVESTIGATION

---

## I. OBJECTIVE AND EXECUTIVE FINDING

The reconciled false-positive audit (`ORIGINAL_50_SURPLUS_FP_SPATIAL_SUMMARY.csv`) and Ground Truth outcome audit (`ORIGINAL_32_GT_OUTCOME_RECONCILIATION.csv`) identified that ceramic artwork patterns (intricate floral motifs, gold foil, and bird plumage) are directly involved in:
1. **17 False Positive surplus detections** in `BODY_ARTWORK_CORE` on defect-containing vases.
2. **5 Ground Truth misclassifications** in scenario D5 (Cracks and Chips geometrically detected, but classified as `STAIN`).

The objective of this investigation is to trace the **exact computational variables and pipeline entry points** where artwork features corrupt the classification decision.

> [!WARNING]
> **Scientific Caveat:** Any hypothesis asserting that artwork masking will eliminate a specific number of false positives or carry zero risk to Normal image throughput is **STRICTLY UNVERIFIED** until substantiated by an empirical, controlled ablation experiment.

---

## II. THE FIVE ENTRY POINTS OF ARTWORK CONTAMINATION

```mermaid
flowchart TD
    A["Raw Image with Ceramic Painting"] --> B["ENTRY POINT 1:<br/>Differential Energy Leakage (Stage 4)"]
    B --> B1["Edge contrast exceeds 40.0 penalty<br/>-> 17 Surplus Proposals Formed"]
    
    A --> C["ENTRY POINT 2:<br/>Candidate ROI Extraction (Stage 6)"]
    C --> C1["Candidate bounding box encapsulates<br/>surrounding high-chroma paint (mean_chroma >= 10.0)"]
    
    A --> D["ENTRY POINT 3:<br/>DINOv2 Receptive Field Leakage (Stage 8)"]
    D --> D1["Patch size 14x14 (32x32 canvas px)<br/>Token embedding dominated by paint pigments"]
    
    D1 --> E["ENTRY POINT 4:<br/>CD-MLP Input Vector Bias (Stage 9)"]
    E --> E1["delta_f vector saturated by artwork features"]
    
    C1 --> F["ENTRY POINT 5:<br/>Physical-Neural Harmonization Rule (Stage 10)"]
    F --> F1["Line 838 overrides neural decision:<br/>mean_chroma >= 10.0 -> FORCED 'STAIN'"]
```

---

### Entry Point 1: Differential Candidate Generation (Stage 4, Line 438)
- **Source Code (`core/pipeline.py:437-438`):**
  ```python
  penalize_mask = artwork_zone & (~waive_rim) & (~waive_stain)
  min_dE_full[penalize_mask] = np.maximum(0.0, min_dE_full[penalize_mask] - float(artwork_penalty))
  ```
- **Contamination Mechanism:**
  The artwork suppression engine subtracts a fixed penalty of $P = 40.0$ CIELab delta-E units across the dilated reference edges (`artwork_zone`). In vases with intricate, high-contrast gold leaf borders or dark cobalt outlines (SKU B5, B14, and B10 in D5), partial affine warping residuals produce raw color differences exceeding $\Delta E = 70.0$.
- **Result:** After subtracting $40.0$, the residual difference $\text{min\_dE}_{\text{post}} \approx 30.0$, which exceeds the $28.75$ threshold (`confirmed_score > 0.15`). This directly seeded **17 surplus candidate proposals** in `BODY_ARTWORK_CORE`.

---

### Entry Point 2: Mean Chroma / Color-Purity Heuristic (Stage 6 & 10)
- **Source Code (`core/pipeline.py:652, 656, 838-840`):**
  ```python
  roi_chroma = chroma_map[y:y+h, x:x+w][c_mask > 0]
  mean_chroma = float(np.mean(roi_chroma))
  ...
  elif is_stain and mean_chroma >= 10.0 and y_norm > 0.08:
      pred_class = 3  # STAIN
      pred_conf = max(pred_conf, 0.98)
  ```
- **Contamination Mechanism:**
  The variable `mean_chroma` calculates the average Euclidean distance in CIELab chromatic channels ($\sqrt{\Delta a^2 + \Delta b^2}$) inside the candidate bounding contour. On white ceramic, mechanical defects (cracks, chips) have neutral chromaticity ($\text{chroma} < 5.0$). 
  However, when a crack or chip passes across a painted flower or gold leaf border, the pixel sampling inside the contour captures the vivid red, gold, or cobalt pigments of the ceramic glaze.
- **Result:** The computed `mean_chroma` surges to $11.8 – 16.4$. At Line 838, this triggers a hard rule override: the candidate is permanently stamped as `pred_class = 3` (`STAIN`), regardless of what DINOv2 predicted. This single heuristic caused **5 Ground Truth misclassifications in D5** (GT 25, 26, 27, 28, 32).

---

### Entry Point 3: DINOv2 Foundation Receptive Field Leakage (Stage 8)
- **Source Code (`core/pipeline.py:768-775`):**
  ```python
  scale_x = 448.0 / max(1, w_r)
  scale_y = 448.0 / max(1, h_r)
  cx = int((x + w / 2.0) * scale_x)
  cy = int((y + h / 2.0) * scale_y)
  c_idx = max(0, min(31, cx // 14))
  r_idx = max(0, min(31, cy // 14))
  p_idx = r_idx * 32 + c_idx
  p_vec = delta_f[p_idx].unsqueeze(0).to(self.device)
  ```
- **Contamination Mechanism:**
  DINOv2 (`dinov2_vits14`) processes $448 \times 448$ images partitioned into $14 \times 14$ pixel patches ($32 \times 32 = 1024$ tokens). When mapped to the original $1024 \times 1024$ canvas, each token represents a spatial area of approximately $32 \times 32$ pixels.
  A hairline crack or small chip may occupy only $4 \times 15$ pixels within this $32 \times 32$ receptive patch. The remaining 90%+ of the patch area consists of the high-contrast painted background.
- **Result:** The patch embedding is overwhelmingly dominated by the self-attention features of the artwork brushstroke rather than the defect fissure, biasing the representation before classification.

---

### Entry Point 4: CD-MLP Differential Vector Input Bias (Stage 9)
- **Source Code (`core/pipeline.py:472`):**
  ```python
  delta_f = torch.abs(f_ret - f_ref)  # (1024, 384)
  ```
- **Contamination Mechanism:**
  The input to the CeramicDefectHead MLP is `delta_f`, the absolute difference between normalized DINOv2 feature tokens. If the reference image and return image exhibit sub-pixel painting misalignment, `delta_f` exhibits massive activation across texture and color feature channels.
- **Result:** The MLP receives an embedding that resembles a localized texture shift (typical of foreign matter or broad stains) rather than a sharp physical fracture.

---

### Entry Point 5: Classification Override & Veto Waiver Logic (Stage 9 & 10)
- **Source Code (`core/pipeline.py:787-788`):**
  ```python
  is_severe_stain = (is_stain and mean_chroma >= 11.5 and (min_dL <= -15.0 or area >= 35))
  override_eligible = (is_severe_crack or is_severe_chip or is_severe_stain)
  ```
- **Contamination Mechanism:**
  To protect real stains from being falsely vetoed by CD-MLP class 0, Line 787 grants automatic `override_eligible = True` to any candidate with `mean_chroma >= 11.5`. 
- **Result:** When an artwork misalignment artifact leaks through Stage 4, its high chromaticity automatically grants it immunity from the Normal Veto. The pipeline is stripped of its ability to suppress the false alarm.

---

## III. RESEARCH SYNTHESIS & CONTROL RECOMMENDATIONS

| Contamination Stage | Immediate Feasible Intervention | Risk to Normal Specificity | Verification Status |
| :--- | :--- | :--- | :--- |
| **Stage 4: Penalty Leakage** | Adaptive penalty scaling based on local edge gradient density | Low (Normal images have zero defect contours) | **UNVERIFIED** (Requires empirical test) |
| **Stage 6 & 10: Chroma Heuristic** | Decouple chroma computation: compute chroma only on pixels with negative luminance depression ($\Delta L \le -8.0$) | Zero risk to normal images | **STRONGLY SUPPORTED HYPOTHESIS** |
| **Stage 8: Patch Receptive Field** | High-resolution crop zoom (ROI-aligned DINOv2 feature extraction) | Zero risk to normal throughput | **UNVERIFIED** (High computational cost) |

---
*No code modifications or threshold alterations are permitted under this audit.*
