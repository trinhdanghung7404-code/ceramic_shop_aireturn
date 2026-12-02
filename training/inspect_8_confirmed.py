import sys, json
sys.path.insert(0, r'C:\Users\Admin\Documents\Module4_AIReturn\training')
from scratch_ablation import eval_consensus, platt

with open(r'C:/Users/Admin/Documents/Module4_AIReturn/eval_results/policy_c_deep_trace_268.json') as f:
    trace = json.load(f)

cfg4_conf = []
for c in trace:
    align = 'ALIGNMENT_DEGRADED' if ('B5' in c['img'] or 'B14' in c['img']) else 'ALIGNMENT_OPTIMAL'
    if not c['is_border']:
        chip_raw = min(0.20, 0.20 * c['s_rough'] + 0.20 * c['s_spec'])
        chip_s = platt(chip_raw)
    else:
        chip_s = c['chip_fused_p0']
    scores = {'crack': c['scores_p0']['crack'], 'chip': chip_s, 'stain': c['scores_p0']['stain'], 'other': 0.0526}
    st, cat, rule = eval_consensus(scores, c['A_total'], align, mode='decoupled')
    if st == 'CONFIRMED_DEFECT':
        cfg4_conf.append({
            'cid': c['cid'], 'img': c['img'], 'bbox': c['bbox'], 'area': c['area_px'],
            'scores': scores, 'align': align, 'cat': cat, 'rule': rule,
            'is_border': c['is_border'], 's_def': c['s_def'], 's_tan': c['s_tan'],
            'inward_deficit': c['inward_deficit'], 'deficit_area': c['deficit_area']
        })

print(f"Total Confirmed FPs in Config 4: {len(cfg4_conf)}")
for i, c in enumerate(cfg4_conf):
    print(f"{i+1:2d} | {c['img']:19s} | {c['cid']:9s} | bbox={str(c['bbox']):16s} | area={c['area']:3d} | cat={c['cat']:5s} | rule={c['rule']}")
    print(f"    Scores: Cr={c['scores']['crack']:.4f}, Ch={c['scores']['chip']:.4f}, St={c['scores']['stain']:.4f}, Ot={c['scores']['other']:.4f}")
    print(f"    Evidence: is_border={c['is_border']}, inward_def={c['inward_deficit']}, def_area={c['deficit_area']}, s_tan={c['s_tan']}")
