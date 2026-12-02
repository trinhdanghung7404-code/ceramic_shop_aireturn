import json

with open(r'C:\Users\Admin\Documents\Module4_AIReturn\eval_results\v3d_discriminative_feature_and_consensus_audit.json') as f:
    d = json.load(f)

print('Hypothesis audit:')
print(json.dumps(d['hypothesis_verification'], indent=2))

print('\nStatistical distribution summary:')
for cname, cdata in d['statistical_distributions'].items():
    cnt = cdata['count']
    print(f"\nClass: {cname} (count={cnt})")
    for fname in ['aspect_ratio', 'solidity', 'compactness', 'max_dL_dep', 'max_dE_chroma', 's_rough', 'deficit_1d', 'deficit_2d_normal_max']:
        fstats = cdata['features'][fname]
        print(f"  {fname:22s}: mean={fstats['mean']:7.2f}, med={fstats['median']:7.2f}, min={fstats['min']:7.2f}, max={fstats['max']:7.2f}, p25={fstats['p25']:7.2f}, p75={fstats['p75']:7.2f}")

print('\nChip Comparison Table:')
print(json.dumps(d['chip_contour_normal_audit'], indent=2))

print('\nOptical Cross-Talk Correlation Matrix:')
print(json.dumps(d['optical_cross_talk_audit']['correlation_matrix'], indent=2))

print('\nB22 Reconciliation:')
print(json.dumps(d['b22_reconciliation'], indent=2))
