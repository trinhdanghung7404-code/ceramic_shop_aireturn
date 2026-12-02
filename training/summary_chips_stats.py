import json

data = json.load(open(r"C:\Users\Admin\Documents\Module4_AIReturn\data\audit_consistency_760_chips.json", encoding="utf-8"))
for sc, content in data.items():
    print("=" * 60)
    print(f"Scenario: {sc} (Total: {content['total_chips']})")
    print("Stats:")
    for k, v in content["stats"].items():
        print(f"  {k}: {v}")
