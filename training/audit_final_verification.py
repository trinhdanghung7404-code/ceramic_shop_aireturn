import json
import numpy as np
from collections import Counter

# Load shifted 36 candidates
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/shifted_candidates_analysis.json') as f:
    shifted = json.load(f)

print(f"Total shifted: {len(shifted)}")

# Check components
print("--- AUDIT 36 CANDIDATES ---")
for i, c in enumerate(shifted):
    # What was raw and platt in baseline, and what in config 4
    # Note: s_crater is NOT implemented in current pipeline code!
    # In config 4, ChipRaw_surface = min(0.20, 0.20 * s_rough + 0.20 * s_spec)
    s_rough = c['s_rough']
    s_spec = c['s_spec']
    chip_raw_cfg4 = min(0.20, 0.20 * s_rough + 0.20 * s_spec)
    # Platt scaling (lambda_k=6.0, gamma_k=-3.0)
    v = 6.0 * chip_raw_cfg4 - 3.0
    s_chip_cfg4 = float(1.0 / (1.0 + np.exp(-np.clip(v, -15.0, 15.0))))
    print(f"{i+1:2d} | {c['img']:19s} | {c['cid']:9s} | bbox={str(c['bbox']):16s} | is_b={c['is_border']} | s_rough={s_rough:.4f} | s_spec={s_spec:.4f} | RawBase={c['chip_v4_raw']:.4f} -> S_Base={c['chip_fused_p0']:.4f} | RawCfg4={chip_raw_cfg4:.4f} -> S_Cfg4={s_chip_cfg4:.4f} | StatusBase={c['status_p0']} | StatusCfg4=NORMAL")
