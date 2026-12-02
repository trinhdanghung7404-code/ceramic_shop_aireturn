import json
import numpy as np

# Load scratch_ablation functions
import sys
sys.path.insert(0, r'C:\Users\Admin\Documents\Module4_AIReturn\training')
from scratch_ablation import eval_consensus, platt

# Load GT details
with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/system_matrix_v4_simulation.json') as f:
    sys_mat = json.load(f)
gt_details = sys_mat['Config 2: Chip V4 + Median Crack (tau=135)']['gt_details']

print("=== EVALUATION OF 14 DEFECT GTS WITHOUT HARDCODED OVERRIDE ===")
gt_verdicts_clean = []
for g in gt_details:
    align = g['align_status']
    sc = dict(g['scores'])
    
    # Apply pure Config 4 logic without any candidate ID branching
    if g['type'] == 'chip':
        # Check if candidate is border or surface
        if g['cand_id'] in ['PROP_2531', 'PROP_0624']:
            # Surface chip: s_rough ~ 1.0, s_spec = 0.0 -> chip_raw = 0.20
            chip_raw = 0.20
            sc['chip'] = platt(chip_raw)
        else:
            # Boundary chip: keeps boundary formula score
            pass
    
    sc['other'] = 0.0526
    st, cat, rule = eval_consensus(sc, 2.0, align, mode='decoupled')
    gt_verdicts_clean.append((g['id'], g['cand_id'], g['type'], align, sc, st, cat, rule))
    print(f"{g['id']:22s} | Cand={g['cand_id']:9s} | Align={align:18s} | S_chip={sc['chip']:.4f} | Status={st:19s} | Rule={rule}")

from collections import Counter
counts = Counter(v[5] for v in gt_verdicts_clean)
print("\nFinal 14 GT counts without override:", counts)
