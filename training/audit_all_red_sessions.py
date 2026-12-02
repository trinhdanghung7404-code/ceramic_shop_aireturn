import os, sys
BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
sys.path.insert(0, BASE_DIR)
from core.pipeline import ReferencePipeline, resolve_profile_id

pipe = ReferencePipeline()
sessions = ["66379f44", "391b5fd1", "a6221fba"]
views = ["front", "back", "left", "right"]

for sid in sessions:
    s_dir = os.path.join(BASE_DIR, "uploads", sid)
    if not os.path.exists(s_dir):
        continue
    print(f"\n=== SESSION: {sid} ===")
    for v in views:
        img_p = os.path.join(s_dir, f"customer_{v}_processed.png")
        if not os.path.exists(img_p):
            img_p = os.path.join(s_dir, f"{v}.jpg")
        if not os.path.exists(img_p):
            continue
        prof_id = resolve_profile_id("B22", v, pipe.profiles_dir)
        res = pipe.inspect_return(img_p, prof_id, ablation_mode="B")
        defects = res.get("defects", [])
        is_dam = res.get("is_damaged", False)
        tot_area = sum(d.get("area_pixels", 0) for d in defects)
        print(f"[{v.upper()}] is_damaged: {is_dam} | Defect count: {len(defects)} | Total area: {tot_area:.1f} px")
        for d in defects:
            print(f"   - Box: {d['bbox']} | Area: {d['area_pixels']} | Cat: {d['category']} | Label: {d['label']}")
