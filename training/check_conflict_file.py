import os
import json
import time

f_path = r"C:\Users\Admin\Documents\Module4_AIReturn\uploads\B1_01_front_B1_01_front_chip_00_report.json"
stat = os.stat(f_path)
print("File:", f_path)
print("Last modified:", time.ctime(stat.st_mtime))
print("File size:", stat.st_size)

rep = json.load(open(f_path, encoding="utf-8"))
print("Product ID:", rep.get("product_id"))
print("Image Name:", rep.get("image_name"))
print("Defects:", json.dumps(rep.get("defects"), indent=2))
print("Candidate Audit:", json.dumps(rep.get("candidate_audit"), indent=2))
