import json
import os

p = r"C:\Users\Admin\Documents\Module4_AIReturn\data\final_audit_report_pipeline_2280.json"
data = json.load(open(p, encoding="utf-8"))

for sc, v in data.items():
    print(f"\n==================== SCENARIO: {sc} - {v['name']} ====================")
    print(f"Total images: {v['total_images']}, Processed: {v['processed']}, Failed: {v['failed_execution']}")
    print(f"Damage detection rate: {v['damage_detection_rate']:.2f}% ({v['processed'] - v['damage_detection_rate']*v['processed']/100:.0f} missed damage)")
    print(f"Misclassified: {v['misclassified']}, Off-target FP: {v['off_target_fp']}")
    print(f"Latency: Mean={v['mean_latency_ms']:.2f}ms, P95={v['p95_latency_ms']:.2f}ms")
    print(f"Macro F1: {v['macro_f1']}")
    print("Per class:")
    for c, metrics in v["per_class"].items():
        print(f"  [{c.upper()}] TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']} | Prec={metrics['precision']}%, Rec={metrics['recall']}%, F1={metrics['f1']}")
