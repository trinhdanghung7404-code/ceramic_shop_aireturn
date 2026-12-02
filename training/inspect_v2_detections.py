import json

data = json.load(open(r"C:\Users\Admin\Documents\Module4_AIReturn\data\pipeline_v2_small_batch_results.json", encoding="utf-8"))
per_img = data["per_image"]

for item in per_img:
    if item["id"] in ["intact_B5_front", "B1_front_crack_00", "B1_front_chip_00_rim", "B10_front_chip_00_body"]:
        print("=" * 60)
        print("Item:", item["id"], "GT:", item["type"], "Outcome:", item["outcome"])
        print("Matched:", item.get("matched_defect"))
        print("Off-target Detections count:", len(item.get("defects_detected", [])))
        for d in item.get("defects_detected", [])[:5]:
            print("  Off-target:", d["category"], d["label"], d["bbox_raw"])
