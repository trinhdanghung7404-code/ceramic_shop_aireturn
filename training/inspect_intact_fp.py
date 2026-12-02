import json

data = json.load(open(r"C:\Users\Admin\Documents\Module4_AIReturn\data\pipeline_v2_small_batch_results.json", encoding="utf-8"))
for item in data["per_image"]:
    if item["id"] == "intact_B1_front":
        print("intact_B1_front detections:")
        for d in item.get("defects_detected", []):
            print(" ", d)
