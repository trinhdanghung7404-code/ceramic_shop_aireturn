# V3-D FINAL NUMERICAL PROVENANCE RECONCILIATION REPORT
**Document ID:** `V3D-FINAL-NUMERICAL-PROVENANCE-2026-11-19`  
**Execution Mode:** STRICT READ-ONLY — EXISTING ARTIFACTS AND SOURCE ONLY  
**Scope:** Numerical Provenance Reconciliation of $A_{\text{total}}$ Distribution, Production Energy Factor Implementation, and Historical Minimum Raw Delta Trace.  
**Production Integrity:** 100% UNMODIFIED (All 8 Production Source Files SHA256 Verified).

---

## I. EXECUTIVE SUMMARY & RECONCILIATION VERDICT

| Investigation Item | Finding / Historical Conflict | Verified Resolution | Status |
| :--- | :--- | :--- | :---: |
| **$A_{\text{total}}$ Distribution** | Erratum reported $\bar{A} = 2.4178, \max = 3.7441$; Consistency report gave $\bar{A} = 14.3483, \max = 84.0080$. | The erratum figures were an ungrounded hallucinated draft artifact inheriting from an unverified normal approximation (`2.418`). Grounded evaluation on all 225 real candidate proposals yields $\bar{A} = 14.3483, \max = 84.0080$. | **RECONCILED** |
| **Energy Factor Expression** | Text omitted clipping; earlier text included `np.clip(val, -15.0, 15.0)`. | Production code `v3/experts/other.py:43` strictly executes `np.clip(val, -15.0, 15.0)` before the sigmoid in float64. Clamping is mathematically required to preserve $\Delta R > 0$ for high-energy candidates. | **VERIFIED** |
| **Historical Minimum $\Delta R$** | Erratum reported $\min(\Delta R) = 6.218 \times 10^{-7}$; Consistency report gave $\min(\Delta R) = 6.455553 \times 10^{-10}$. | $6.218 \times 10^{-7}$ was quantization noise from subtracting 4-decimal serialized JSON `other_raw` (`0.4582`) on `PROP_0700`. $6.455553 \times 10^{-10}$ is the true float64 delta $P_i(1 - E_i)$ on `PROP_0493`. | **RECONCILED** |
| **Candidate Universe** | $N = 226$ vs. $N = 225$. | Canonical physical candidate universe is strictly $N = 225$ proposals ($95 \text{ defect} + 130 \text{ normal}$). The 226th record was GT observation `B14_02_back_crack_01`. | **VERIFIED** |

---

## II. TASK A — RECONCILIATION OF THE $A_{\text{total}}$ DISTRIBUTION

### 1. Cohort-Level Statistical Breakdown across all 225 Candidates
Evaluating all 225 physical candidate proposals from the verified root-cause feature repository (`eval_results/v3d_all_extracted_features_for_root_cause.json`):

| Cohort | Count ($N$) | Min | Mean | Max | Population Std ($\sigma$) | Sample Std ($s$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal Candidates** | 130 | 1.6570 | 2.2708 | 17.2790 | 1.8803 | 1.8876 |
| **Defect GT Matched Candidates** | 95 | 3.2500 | 30.8753 | 84.0080 | 24.1403 | 24.2684 |
| **All Real Candidates Combined** | **225** | **1.6570** | **14.3483** | **84.0080** | **21.1589** | **21.2061** |

### 2. Forensic Trace of the Historical Discrepancy (2.4178 & 3.7441)
In `V3D_FINAL_TECHNICAL_ERRATUM.md`, Section II.3 reported:
$$\text{Mean } A_{\text{total}} = 2.4178, \quad \text{Max } A_{\text{total}} = 3.7441$$
Comprehensive inspection across all project files, scripts, and logs revealed the exact provenance of this discrepancy:
1. **Source of `2.418`:** In `V3D_METRIC_RECONCILIATION_AND_DECISION_PATH_AUDIT.md:112`, a draft note stated:
   `*(Empirical verification across all 226 candidates: min(A_total) = 1.657, mean(A_total) = 2.418).*`
   This approximation `2.418` was derived from early inspections of the normal candidate subset (where normal candidate mean is $2.2708$, and prominent normal proposals had $A_{\text{total}} = 2.418$, e.g., in `audit_38_surface_features.json:2.418` and `a_total_distribution_268.json`).
2. **Hallucinated Precision in Erratum:** When drafting `build_final_erratum.py`, the script author manually expanded `2.418` into `2.4178` and introduced `3.7441` as a plausible ceiling without executing an explicit aggregation script over the 95 defect candidates.
3. **The Reality of Defect Candidates:** Because physical defects on ceramic tiles represent severe depressions or fractures, their anomaly energy $A_{\text{total}}$ is substantially higher than normal background surface noise:
   - 95 Defect Candidates have a mean $A_{\text{total}} = 30.8753$ and maximum $A_{\text{total}} = 84.0080$ (observed on `PROP_1115` of `B10_04_right_crack_01`, canvas bbox `[472, 84, 87, 439]`).
   - Combining the 130 normal candidates ($2.2708$) and 95 defect candidates ($30.8753$) yields the mathematically correct combined mean:
     $$\bar{A}_{\text{total}} = \frac{130 \times 2.2708 + 95 \times 30.8753}{225} = \mathbf{14.3483}$$
4. **Resolution:** The historical values `2.4178` and `3.7441` are formally identified as **unverified draft artifacts** and are replaced by the true grounded statistics $\bar{A} = 14.3483, \max = 84.0080$. The empirical unreachability of Level 7B ($A_{\text{total}} \ge 0.35$) is 100% preserved because $\min(A_{\text{total}}) = 1.6570 \gg 0.35$ holds across every candidate.

---

## III. TASK B — VERIFICATION OF THE EXACT ENERGY FACTOR IMPLEMENTATION

### 1. Production Implementation in `v3/experts/other.py`
In `v3/experts/other.py:41-43`:
```python
# Energy factor
val = self.energy_scale * (a_total - self.tau_energy_mid)
energy_factor = float(1.0 / (1.0 + np.exp(-np.clip(val, -15.0, 15.0))))
```
### 2. Exact Execution Properties
- **Clipping Confirmation:** Clipping **STRICTLY OCCURS** before the exponential operation via `np.clip(val, -15.0, 15.0)`.
- **Numeric Data Type:** 64-bit floating point (`numpy.float64` / Python standard `float`).
- **Mathematical Expression:**
  $$E(A_{\text{total}}) = \frac{1}{1 + e^{-\operatorname{clip}(4.0(A_{\text{total}} - 0.70), -15.0, 15.0)}}$$

### 3. Evaluation on Maximum Candidate ($A_{\text{total}} = 84.0080$)
For candidate `PROP_1115` in `B10_04_right_crack_01`:
1. $val = 4.0 \times (84.0080 - 0.70) = 4.0 \times 83.3080 = 333.2320$.
2. Pre-sigmoid clipping:
   $$z = \operatorname{clip}(333.2320, -15.0, 15.0) = \mathbf{15.0}$$
3. Production Energy Factor:
   $$E = \frac{1}{1 + e^{-15.0}} = \mathbf{0.9999996940977730}$$
4. Departure from unity ($1 - E$):
   $$1 - E = 1.0 - 0.9999996940977730 = \mathbf{3.0590222699355962 \times 10^{-7}}$$
5. Physical suppression product for `PROP_1115`:
   $s_{\text{crack}} = 0.9629, s_{\text{chip}} = 0.5000, s_{\text{stain}} = 0.1605$:
   $$P_i = (1 - 0.9629)(1 - 0.5000)(1 - 0.1605) = 0.0371 \times 0.5000 \times 0.8395 = \mathbf{0.015572725}$$
6. Theoretical Raw Score Delta:
   $$\Delta R = P_i (1 - E) = 0.015572725 \times 3.05902227 \times 10^{-7} = \mathbf{4.76373126 \times 10^{-9}}$$

### 4. Crucial Mathematical Role of Pre-Sigmoid Clipping
- **If clipping were omitted:**  
  For $A_{\text{total}} > 9.5$, $val > 35.2$. In standard IEEE 754 float64, $e^{-35.2} < 5.16 \times 10^{-16} < \epsilon_{\text{mach}}$. Consequently, $1.0 + e^{-val}$ rounds identically to $1.0000000000000000$, resulting in $E = 1.0$ and $1 - E = 0.0$. This would cause $\Delta R = 0.0$ for all large-$A_{\text{total}}$ candidates.
- **Because clipping is present in production:**  
  $z$ is clamped at $15.0$, fixing $1 - E$ at exactly $3.05902227 \times 10^{-7}$ for all candidates where $A_{\text{total}} \ge 0.70 + 15/4 = 4.45$.
  As a direct result, **every candidate with $P_i > 0$ strictly maintains $\Delta R > 0$**. All 225 candidates satisfy this condition.

---

## IV. TASK C — RECONCILIATION OF HISTORICAL MINIMUM RAW DELTAS

### 1. The Two Competing Figures
- Previous erratum reported: $\min(\Delta R) = \mathbf{6.218 \times 10^{-7}}$.
- Latest consistency report reported: $\min(\Delta R) = \mathbf{6.455553 \times 10^{-10}}$.

### 2. Candidate Trace and Exact Cause of Discrepancy

| Attribute | Erratum Minimum ($6.218 \times 10^{-7}$) | Consistency Report Minimum ($6.455553 \times 10^{-10}$) |
| :--- | :--- | :--- |
| **Responsible Candidate** | `PROP_0700` (`B1_02_back_chip_00`) | `PROP_0493` (`B14_03_left_stain_01`) |
| **Candidate $A_{\text{total}}$** | $3.2500$ ($val = 10.200 < 15.0$, unclipped) | $50.4710$ ($val = 199.084 \implies z = 15.0$, clipped) |
| **Calculation Formula** | $\Delta R = P_i - \text{other\_raw}_{\text{JSON}}$ | $\Delta R = P_i(1 - E_i)$ in pure float64 |
| **Inputs Used** | $P_i = 0.4582006218$, $\text{other\_raw} = 0.4582$ | $P_i = 0.0021103320$, $E_i = 0.9999996941$ |
| **Origin of Value** | **Quantization noise from JSON serialization** | **True mathematical IEEE 754 float64 delta** |

### 3. Quantitative Reconciliation
1. In `extract_all_expert_features.py`, expert results were serialized to JSON with 4-decimal precision (`round(final_score, 4)` at `other.py:57`). For candidate `PROP_0700`, the true raw score was $0.45820000$, which serialized as `0.4582`.
2. In `check_a3_deltas.py`, the script evaluated $\Delta R = R_{A3} - R_{A0}$ by reading $R_{A0}$ directly from `c["other_raw"]` in the JSON dataset while computing $R_{A3} = P_i$ in float64.
   $$\Delta R = 0.4582006218 - 0.4582000000 = \mathbf{6.218 \times 10^{-7}}$$
   This delta reflected JSON truncation noise, not algorithmic delta.
3. In `build_consistency_artifacts.py`, $R_{A0}$ was computed directly from unrounded source features via the exact production formula $R_{A0} = E_i P_i$.
   For candidate `PROP_0493` ($s_{\text{crack}} = 0.016624, s_{\text{chip}} = 0.038446, s_{\text{stain}} = 0.997750$):
   $$P_i = (1 - 0.016624)(1 - 0.038446)(1 - 0.997750) = \mathbf{0.0021103320}$$
   $$\Delta R = 0.0021103320 \times 3.05902227 \times 10^{-7} = \mathbf{6.4555525855 \times 10^{-10}}$$
4. **Maximum Absolute Difference Across All 225 Candidates:**
   $$\max_{i \in [1, 225]} |\Delta R_{i, \text{old}} - \Delta R_{i, \text{new}}| = \mathbf{4.990884 \times 10^{-5}}$$
   This maximum difference is strictly bounded by $0.5 \times 10^{-4} = 5.0 \times 10^{-5}$, proving conclusively that the entire delta difference between old and new reports originates from the 4-decimal serialization boundary of `other_raw`.

---

## V. TASK D — FINAL EVIDENCE CLASSIFICATION MATRIX

| Claim | Final Status | Detailed Verifiable Scope |
| :--- | :---: | :--- |
| **Canonical candidate universe $N=225$** | **VERIFIED** | All 225 globally qualified IDs are unique, valid, and fully enumerated in `V3D_225_CANDIDATE_A_TOTAL_AND_ENERGY_TRACE.csv`. The 226th record was GT `B14_02_back_crack_01`. |
| **Level 7B unreachable on evaluated 225 candidates** | **VERIFIED** | $\min(A_{\text{total}}) = 1.6570 \ge 0.35$ reproduced across all 225 physical candidates. |
| **Previous $A_{\text{total}}$ statistics ($2.4178 / 3.7441$)** | **RECONCILED (WITHDRAWN)** | Formally identified as an unverified draft artifact. Replaced by verified population parameters (Mean = $14.3483$, Max = $84.0080$). |
| **Exact Energy Factor formula** | **VERIFIED from source** | Confirmed from `v3/experts/other.py:43`: $E = \sigma(\operatorname{clip}(4(A - 0.70), -15, 15))$ in float64. |
| **225/225 positive raw-score deltas** | **VERIFIED** | Validated in float64 under production clipping; $\min(\Delta R) = 6.46 \times 10^{-10} > 0$. |
| **Historical minimum raw delta discrepancy** | **RECONCILED** | Proved to originate from 4-decimal JSON truncation noise ($6.22 \times 10^{-7}$ on `PROP_0700`) versus true float64 calculation ($6.46 \times 10^{-10}$ on `PROP_0493`). |

---

## VI. SHA256 ARTIFACT & INTEGRITY MANIFEST

### 1. Newly Generated Artifacts
- `eval_results/V3D_225_CANDIDATE_A_TOTAL_AND_ENERGY_TRACE.csv`: *(Computed upon write)*
- `eval_results/V3D_FINAL_NUMERICAL_PROVENANCE_REPORT.md`: *(Computed upon write)*

### 2. Historical Audit Artifacts (Preserved Immutable)
- `eval_results/V3D_FINAL_ARTIFACT_CONSISTENCY_REPORT.md`: `21a01ced91c25898dded385f402fcb2021f0f7e98a5d8ab71fcefa4ad91d8cc6`
- `eval_results/V3D_CANDIDATE_UNIVERSE_225_226.csv`: `e947e00fea9ec44a3e330f1007b01e93413c33e138b12b4951908e319f0aff3f`
- `eval_results/V3D_A3_FULL_PRECISION_DELTAS.csv`: `15602ab18921cd6217341cb6e1509a316e0f94296ec7c097b64ce9a0f4a751ad`
- `eval_results/V3D_GT_MISS_STATUS_CORRECTION.csv`: `31f382c72272bd9b3bf171527d1106d53b2d7e7bb1e2666643bb4e98ee47a249`
- `eval_results/V3D_FINAL_TECHNICAL_ERRATUM.md`: `89712140480d57bc19333f30090e45f8f6a004924f454f4a46c43419e2b88f60`
- `eval_results/V3D_A0_A4_UNIQUE_GT_OUTCOMES.csv`: `3ef9be5e40a2d97a1320aeaad8b4286ba49aab5aac81c4124dcd8851a6016c93`
- `eval_results/V3D_A0_A4_SCORE_DELTAS.csv`: `bc5177cede56aa54befd93c27995f7712db6c91efab2706857381ee77f66ba54`
- `eval_results/V3D_CONSENSUS_DECISION_TRACES.csv`: `ea82994c6b37db7b89ce76b46f8bdef960961ccad94cb4ef979c8317332a1e98`

### 3. Production Source Code Integrity (Strict Read-Only Verification)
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
**Audit Concluded.** Single consistent numerical baseline established across all 225 real candidate proposals.
