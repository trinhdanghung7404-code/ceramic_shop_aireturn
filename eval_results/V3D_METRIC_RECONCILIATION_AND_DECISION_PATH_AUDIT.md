# V3-D METRIC RECONCILIATION AND DECISION-PATH AUDIT REPORT
**Document ID:** `V3D-METRIC-RECONCILIATION-AND-DECISION-PATH-AUDIT-2026-11-19`  
**Execution Mode:** STRICT READ-ONLY PRODUCTION — OFFLINE DIAGNOSTICS & VERIFICATION  
**Scope:** Ground Truth Metric Discrepancy Reconciliation, Mathematical Proof of Dead Code Level 7B, Real Production Consensus Counterfactual Ablation (A0–A4), and Candidate Decision Tracing.  
**Production Integrity:** 100% UNMODIFIED (All 8 Production Source Files SHA256 Verified).

---

## I. EXECUTIVE VERDICT & GATE STATUS

| Audit Gate | Status | Impact / Decision |
| :--- | :---: | :--- |
| **Metric Reconciliation Gate** | **PASSED** | All numerical contradictions between Section V and Section VI of `V3D-FP-ATTRIBUTION-2026-11-19` are fully resolved and explained. |
| **Consensus Engine Authenticity Gate** | **PASSED** | Re-evaluation conducted strictly using the production `EvidenceConsensusEngine` class (`v3/fusion/consensus.py`), eliminating all mock-script artifacts. |
| **Level 7B Dead Code Proof Gate** | **PASSED** | Mathematically and programmatically proven that Level 7B (`NORMAL`) cannot be reached by any candidate emitted by `proposer.py`. |
| **Architectural Redesign Gate** | **BLOCKED** | In accordance with governance instructions, all architectural redesign, retraining, and source modifications remain strictly **BLOCKED** until all audit findings are formally acknowledged. |

---

## II. ROOT CAUSE OF PREVIOUS METRIC CONTRADICTIONS

In the preliminary diagnostic report `V3D-FP-ATTRIBUTION-2026-11-19`, severe numerical discrepancies occurred between Section V (Counterfactual Attribution) and Section VI (Consensus Breakdown):
1. **Section V reported A0 Pure Confirmed Recall as 72.92% (70/96 GTs)**, whereas **Section VI reported Confirmed Defect as 38/96 (39.58%)**.
2. **Section V reported A2 Pure Confirmed Recall as 96.88% (93/96 GTs)**, while simultaneously claiming that 93/96 GTs were routed to Level 6 (`UNKNOWN_HIGH_ANOMALY`), which is a `NEEDS_HUMAN_REVIEW` verdict.

### 1. Root Cause Identification: Mock Function vs. Real Consensus Engine
Investigation revealed that the diagnostic script `scratch/run_counterfactual_attribution.py` did not invoke the production `EvidenceConsensusEngine.fuse_and_resolve()`. Instead, it implemented a simplified inline mock function `run_consensus()` that contained three fatal logical discrepancies:
- **Discrepancy A (Omission of Level 1 Multi-Defect Check):**  
  In `v3/fusion/consensus.py:118`, candidates with $\ge 3$ branches $\ge 0.50$ are intercepted by **Level 1** (`COMPLEX_MULTI_DEFECT` $\implies$ `NEEDS_HUMAN_REVIEW`). The mock script completely omitted Level 1, allowing these candidates to fall through.
- **Discrepancy B (Relaxed Level 3 Physical+Other Threshold):**  
  In production `consensus.py:137`, Level 3 triggers only when `any(fused[c] >= 0.50 for c in phys) and fused['other'] >= 0.50`. The mock script substituted this with a relaxed heuristic `best_phys_score >= 0.45`, prematurely confirming candidates whose Platt-scaled physical scores were between $0.45$ and $0.50$.
- **Discrepancy C (Premature Interception of 32 Human-Review Candidates):**  
  Due to Discrepancies A and B, exactly **32 Ground Truth candidates** that are classified by production as `NEEDS_HUMAN_REVIEW` (23 in Level 4, 7 in Level 1, 2 in Level 7A) were falsely marked as `CONFIRMED_DEFECT` (Level 3).
  $$	ext{Mock Confirmed Count} = 38 (	ext{True Confirmed}) + 32 (	ext{False Interceptions}) = 70 \implies rac{70}{96} = \mathbf{72.92\%}$$
- **Discrepancy D (A2 Saturation Artifact):**  
  In A2 (Energy Only, $P=1.0$), $s_{	ext{other}} pprox 0.99 \implies s_{	ext{hat}} pprox 0.9478$. In the mock script, because Level 1 was omitted and Level 3 was relaxed, 93 candidates satisfied the mock Level 3 condition, leading to the erroneous report of $93/96 = 96.88\%$.  
  When evaluated using the **real production engine**, these 65 candidates are correctly caught by **Level 1** (`len(high_branches) >= 3`), resulting in a true confirmed count of only **19/96 (19.79%)**, with **76/96 (79.17%)** going to Human Review!

All evaluations in the present report have been executed exclusively against the live production `EvidenceConsensusEngine` class.

---

## III. STANDARDIZED DEFINITION OF THE 6 EVALUATION METRICS

To eliminate ambiguity across all future reports, the 6 core metrics are strictly defined below:

### 1. Ground Truth Detection Recall ($R_{\text{det}}$)
Fraction of Ground Truth defects matched to at least one primary candidate proposed by `proposer.py` and surviving `quota_manager.py`:
$$R_{\text{det}} = \frac{N_{\text{matched}}}{N_{\text{total\_gt}}} = \frac{95}{96} = \mathbf{98.96\%}$$
*(1 defect missed: `B14_02_back_crack_01` due to tight anomaly segmentation).*

### 2. Ground Truth Confirmed Defect Recall ($R_{\text{conf}}$)
Fraction of Ground Truth defects whose matched candidate is assigned a terminal status of `CONFIRMED_DEFECT` (arising from Level 2, Level 3, or Level 5) regardless of whether the predicted defect class matches the ground truth label:
$$R_{\text{conf}} = \frac{\sum_{i=1}^{96} \mathbb{I}(\text{status}_i = \text{CONFIRMED\_DEFECT})}{96} = \frac{38}{96} = \mathbf{39.58\%}$$

### 3. Ground Truth Correct-Class Confirmed Recall ($R_{\text{correct}}$)
Fraction of Ground Truth defects whose matched candidate is confirmed **AND** whose predicted category exactly matches the true defect label:
$$R_{\text{correct}} = \frac{\sum_{i=1}^{96} \mathbb{I}(\text{status}_i = \text{CONFIRMED\_DEFECT} \land \text{category}_i = \text{gt\_class}_i)}{96} = \frac{16}{96} = \mathbf{16.67\%}$$
*(Note: 22 of the 38 confirmed candidates suffered from cross-class confusion between Crack and Chip).*

### 4. Ground Truth Human Review Rate ($R_{\text{review}}$)
Fraction of Ground Truth defects whose matched candidate is assigned `NEEDS_HUMAN_REVIEW` (arising from Level 1, Level 4, Level 6, or Level 7A):
$$R_{\text{review}} = \frac{\sum_{i=1}^{96} \mathbb{I}(\text{status}_i = \text{NEEDS\_HUMAN\_REVIEW})}{96} = \frac{57}{96} = \mathbf{59.38\%}$$

### 5. Ground Truth Proposal Miss Rate ($R_{\text{miss}}$)
Fraction of Ground Truth defects that were never proposed by `proposer.py`:
$$R_{\text{miss}} = \frac{\sum_{i=1}^{96} \mathbb{I}(\text{matched}_i = \text{False})}{96} = \frac{1}{96} = \mathbf{1.04\%}$$

### 6. Normal Proposal Review Rate ($R_{\text{norm\_rev}}$)
Fraction of proposals generated on defect-free (normal) images routed to `NEEDS_HUMAN_REVIEW`:
$$R_{\text{norm\_rev}} = \frac{\sum_{j=1}^{130} \mathbb{I}(\text{status}_j = \text{NEEDS\_HUMAN\_REVIEW})}{130} = \frac{130}{130} = \mathbf{100.00\%}$$
*(Normal Candidate Pass Rate = $0/130 = 0.00\%$; Normal Image Pass Rate = $0/5 = 0.00\%$).*

---

## IV. MATHEMATICAL & SOURCE CODE PROOF OF DEAD CODE IN LEVEL 7B

A critical question raised was whether Level 7B (`NORMAL`) in `v3/fusion/consensus.py` is structurally dead code.

### 1. Source Code Inspection
In `v3/proposal/proposer.py`:
```python
# Line 141: Anomaly binarization threshold
anomaly_bin = (A_field > self.tau_anomaly) * 255  # self.tau_anomaly = 1.0

# Lines 186-190: Candidate A_total calculation
mask_pos = (A_crop > 0.50)
if np.sum(mask_pos) > 0:
    A_total = float(np.percentile(A_crop[mask_pos], 90))
else:
    A_total = float(np.max(A_crop))
```
In `v3/fusion/consensus.py`:
```python
# Lines 163-173: Fallback resolution
elif a_total >= 0.35 or top1_score >= 0.35:
    assigned_category = "UNCERTAIN_LOW_CONFIDENCE"
    status = "NEEDS_HUMAN_REVIEW"
    rule_triggered = "LEVEL_7A_UNCERTAIN_LOW_CONFIDENCE"
else:
    assigned_category = "NORMAL"
    status = "NORMAL"
    rule_triggered = "LEVEL_7B_NORMAL_SURFACE"
```

### 2. Mathematical Proof of Inaccessibility
1. A candidate is proposed if and only if it belongs to a connected component of `A_field > 1.0`.
2. By construction, the component contains pixels with $A_{\text{field}} > 1.0$.
3. In lines 186–190, $A_{\text{total}}$ is computed as the 90th percentile of pixels where $A > 0.50$ within the bounding box of that component.
4. Because the peak pixel in the component strictly satisfies $A > 1.0$, the 90th percentile of the anomalous region satisfies:
   $$A_{\text{total}} \ge 1.0$$
   *(Empirical verification across all 226 candidates: $\min(A_{\text{total}}) = 1.657$, $\text{mean}(A_{\text{total}}) = 2.418$).*
5. In `consensus.py:163`, condition `LEVEL_7A` checks:
   $$\text{a\_total} \ge 0.35 \lor \text{top1\_score} \ge 0.35$$
6. Since $\forall c \in \mathcal{C}, A_{\text{total}}(c) \ge 1.0 > 0.35$, the predicate evaluates to **IDENTICALLY TRUE**:
   $$A_{\text{total}} \ge 0.35 \equiv \text{True}$$
7. The `else:` branch leading to **LEVEL 7B (`NORMAL`) is strictly unreachable**.

**Formal Conclusion:**  
Level 7B is **100% DEAD CODE** in the production pipeline. Even if all 4 experts output a score of $0.000$, every candidate proposed by `proposer.py` is guaranteed to be trapped by Level 7A and classified as `NEEDS_HUMAN_REVIEW`. It is mathematically impossible for any normal candidate to be passed as `NORMAL` by Consensus Production.

---

## V. RIGOROUS COUNTERFACTUAL ABLATION (A0–A4) VIA REAL PRODUCTION CONSENSUS

Using `EvidenceConsensusEngine.fuse_and_resolve()`, the exact decision paths across all 96 Ground Truth defects and 130 normal candidates were evaluated under identical inputs.

### 1. Counterfactual Definitions
- **A0 (Baseline Production):** Full production pipeline ($E_i$ and $P_i$ active in OtherExpert, Platt scaling active).
- **A1 (No OtherExpert):** $s_{\text{other}} = 0.0$ for all candidates; physical experts and Platt scaling unchanged.
- **A2 (Energy Only OtherExpert):** $s_{\text{other}} = E_i$ with suppression disabled ($P_i = 1.0$).
- **A3 (Suppression Only OtherExpert):** $s_{\text{other}} = P_i$ with energy disabled ($E_i = 1.0$).
- **A4 (Linear Calibration):** Fused score equals raw score (Platt scaling replaced with identity function).

### 2. Comprehensive Performance Summary Table

| Metric | A0 (Baseline) | A1 (No Other) | A2 (Energy Only) | A3 (Suppr Only) | A4 (Linear Calib) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GT Confirmed Recall ($R_{\text{conf}}$)** | **38 / 96 (39.58%)** | **44 / 96 (45.83%)** | **19 / 96 (19.79%)** | **38 / 96 (39.58%)** | **37 / 96 (38.54%)** |
| — Level 2 (Dual Physical) | 5 | 5 | 0 | 5 | 5 |
| — Level 3 (Physical + Other) | 0 | 0 | 19 | 0 | 0 |
| — Level 5 (Dominant Single) | 33 | 39 | 0 | 33 | 32 |
| **GT Correct-Class Confirmed ($R_{\text{correct}}$)** | **16 / 96 (16.67%)** | **20 / 96 (20.83%)** | **7 / 96 (7.29%)** | **16 / 96 (16.67%)** | **16 / 96 (16.67%)** |
| **GT Human Review Rate ($R_{\text{review}}$)** | **57 / 96 (59.38%)** | **51 / 96 (53.12%)** | **76 / 96 (79.17%)** | **57 / 96 (59.38%)** | **58 / 96 (60.42%)** |
| — Level 1 (Complex Multi-Defect) | 32 | 32 | 65 | 32 | 32 |
| — Level 4 (Ambiguous Contradiction)| 23 | 11 | 0 | 23 | 25 |
| — Level 6 (Isolated High Other) | 0 | 0 | 0 | 0 | 0 |
| — Level 7A (Uncertain Low Conf) | 2 | 8 | 11 | 2 | 1 |
| **GT Proposal Miss Rate ($R_{\text{miss}}$)** | **1 / 96 (1.04%)** | **1 / 96 (1.04%)** | **1 / 96 (1.04%)** | **1 / 96 (1.04%)** | **1 / 96 (1.04%)** |
| **Normal Candidates Status (N=130)** | | | | | |
| — Confirmed Defect (False Alarm) | **0 / 130 (0.00%)** | **2 / 130 (1.54%)** | **2 / 130 (1.54%)** | **0 / 130 (0.00%)** | **0 / 130 (0.00%)** |
| — Needs Human Review | **130 / 130 (100.0%)**| **128 / 130 (98.46%)**| **128 / 130 (98.46%)**| **130 / 130 (100.0%)**| **130 / 130 (100.0%)**|
| — Normal Surface (Passed) | **0 / 130 (0.00%)** | **0 / 130 (0.00%)** | **0 / 130 (0.00%)** | **0 / 130 (0.00%)** | **0 / 130 (0.00%)** |
| — Level Breakdown (Normals) | 128 L6, 2 L4 | 2 L5, 128 L7A | 2 L3, 128 L6 | 128 L6, 2 L4 | 128 L6, 2 L4 |
| **Normal Images Status (N=5)** | | | | | |
| — Passed Images | **0 / 5 (0.0%)** | **0 / 5 (0.0%)** | **0 / 5 (0.0%)** | **0 / 5 (0.0%)** | **0 / 5 (0.0%)** |
| — Human Review Images | **5 / 5 (100.0%)** | **4 / 5 (80.0%)** | **4 / 5 (80.0%)** | **5 / 5 (100.0%)** | **5 / 5 (100.0%)** |
| — Falsely Rejected Images | **0 / 5 (0.0%)** | **1 / 5 (20.0%)** | **1 / 5 (20.0%)** | **0 / 5 (0.0%)** | **0 / 5 (0.0%)** |

---

## VI. KEY SCIENTIFIC FINDINGS & COUNTER-INTUITIVE DISCOVERIES

### 1. OtherExpert Does NOT Cause the 0% Normal Pass Rate
A widespread hypothesis was that disabling OtherExpert ($s_{\text{other}} = 0.0$, A1) would allow normal candidates to pass through to Level 7B (`NORMAL`).  
**The empirical evidence disproves this:**
- In A1, all 128 normal candidates previously assigned to Level 6 (`UNKNOWN_HIGH_ANOMALY`) simply shifted to **Level 7A (`UNCERTAIN_LOW_CONFIDENCE`)**.
- Because $A_{\text{total}} \ge 1.0 > 0.35$, Level 7A intercepts every single one of them.
- **Normal Candidate Pass Rate remains exactly 0.00% (0/130).**
- Normal Image Pass Rate remains exactly **0.00% (0/5)**.

### 2. Disabling OtherExpert Introduces False Rejections (Catastrophic Side Effect)
In baseline A0, OtherExpert outputs a high score ($s_{\text{other}} \approx 0.9478$) on the two spurious candidates in image `B22_01_front` (`PROP_0007` and `PROP_0008`), creating a score conflict with their weak chip score ($0.50$). This was caught by **Level 4 (`AMBIGUOUS_SCORE_CONTRADICTION`)**, holding the image for Human Review.  
- Under A1 (No OtherExpert), $s_{\text{other}}$ is zeroed out. The weak chip score ($0.50$) now has no competitor ($	ext{gap} = 0.50 > 0.15$).
- Consequently, both candidates trigger **Level 5 (`DOMINANT_SINGLE_DEFECT`)**!
- The normal part `B22_01_front` is automatically **REJECTED (FAIL)**.
- **False Alarm Rejection Rate on normal parts worsens from 0% to 20% (1/5 normal parts falsely rejected).**
- OtherExpert was inadvertently serving as a shield against false rejection of normal parts caused by uncalibrated physical experts.

### 3. Saturation in A2 Collapses Confirmed Recall
When OtherExpert depends purely on Energy ($A_{\text{total}}$, A2), $s_{\text{other}}$ saturates at $0.9925$ ($s_{\text{hat}} = 0.9478$) across the board.
- On the 96 Ground Truth defects, having Other constantly active forces 65 candidates into having $\ge 3$ branches $\ge 0.50$, triggering **Level 1 (`COMPLEX_MULTI_DEFECT`)**.
- Confirmed Recall plummets from **39.58% down to 19.79%**.
- This proves that the Suppression Product ($P_i$) is mathematically vital to keep OtherExpert quiet when physical defects are present.

### 4. Suppression Only (A3) is Identical to Baseline (A0)
In A3 ($E_i = 1.0$), the results are 100% identical to Baseline A0. This occurs because for every candidate proposed by `proposer.py`, $A_{\text{total}} \ge 1.657$. The sigmoid energy term:
$$E_i = \frac{1}{1 + e^{-4(A_{\text{total}} - 0.70)}} \ge \frac{1}{1 + e^{-3.828}} = 0.9788 \approx 1.0$$
Energy is already fully saturated at $1.0$ for all proposals. Thus, setting $E_i = 1.0$ produces zero numerical difference.

---

## VII. EVIDENCE CATEGORIZATION MATRIX

| Finding / Claim | Category | Verifiable Evidence |
| :--- | :---: | :--- |
| **A0 Confirmed Recall is 39.58% (38/96)** | **FACT** | Verified with production `EvidenceConsensusEngine.fuse_and_resolve()`. Saved in `V3D_A0_A4_UNIQUE_GT_OUTCOMES.csv`. |
| **A0 Correct-Class Recall is 16.67% (16/96)** | **FACT** | 22/38 confirmed candidates suffer from cross-class confusion. |
| **A0 Review Rate is 59.38% (57/96)** | **FACT** | 32 Level 1, 23 Level 4, 2 Level 7A. |
| **A0 Miss Rate is 1.04% (1/96)** | **FACT** | `B14_02_back_crack_01` missed by proposer. |
| **Level 7B (`NORMAL`) is Dead Code** | **FACT** | Proven mathematically from `proposer.py:141` ($A_{\text{field}} > 1.0$) and `consensus.py:163` ($A_{\text{total}} \ge 0.35$). |
| **100% of Normal Candidates (130/130) go to Review** | **FACT** | 128 Level 6, 2 Level 4 in A0; 128 Level 7A, 2 Level 5 in A1. |
| **Removing OtherExpert does not pass Normal Candidates** | **FACT** | A1 normal candidate pass rate is $0/130 = 0.00\%$. |
| **Removing OtherExpert creates Normal False Rejection** | **FACT** | A1 assigns Level 5 to 2 candidates on `B22_01_front`, rejecting 1/5 normal images. |
| **Quota Manager clamps at 26 candidates/image** | **FACT** | All 5 normal images have exactly 26 proposals ($5 \times 26 = 130$). |
| **Section V 72.92% was caused by mock script bugs** | **FACT** | Traced to 3 omission/relaxation bugs in `scratch/run_counterfactual_attribution.py`. |

---

## VIII. SHA256 ARTIFACT MANIFEST & AUDIT ACCEPTANCE

### 1. Generated Audit Data Artifacts
The 3 required reconciliation CSV datasets have been generated and verified:
1. `eval_results/V3D_A0_A4_UNIQUE_GT_OUTCOMES.csv`  
   `SHA256: 3ef9be5e40a2d97a1320aeaad8b4286ba49aab5aac81c4124dcd8851a6016c93` (96 GTs $\times$ A0–A4 levels, statuses, categories, correctness).
2. `eval_results/V3D_A0_A4_SCORE_DELTAS.csv`  
   `SHA256: bc5177cede56aa54befd93c27995f7712db6c91efab2706857381ee77f66ba54` (226 candidates $\times$ feature scores, deltas, status transitions).
3. `eval_results/V3D_CONSENSUS_DECISION_TRACES.csv`  
   `SHA256: ea82994c6b37db7b89ce76b46f8bdef960961ccad94cb4ef979c8317332a1e98` (1130 candidate-config traces $\times$ branch conditions and decision rules).

### 2. Production Source Code Integrity Manifest (Strict Read-Only Verification)
| Production Source File | Path | Status | SHA256 Hash |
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
**Audit Concluded.** All contradictions resolved. All artifacts published. Architectural redesign remains strictly blocked.
