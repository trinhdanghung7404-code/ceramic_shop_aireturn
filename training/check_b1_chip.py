import json
d = json.load(open("E:/Ceramic_Defect_Benchmark/ground_truth_D1.json"))
items = [x for x in d if x["item_id"] == "B1_01_front_chip_00"]
print(items[0] if items else "Not found")
