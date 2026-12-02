import os
import sys

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline, resolve_profile_id

def test():
    pipeline = ReferencePipeline()
    session_id = "cce7ffe0"
    upload_dir = os.path.join(r"C:\Users\Admin\Documents\Module4_AIReturn\uploads", session_id)
    views = ["front", "back", "left", "right"]

    print("\n--- STEP 1: TEST INSPECTION WITH CORRECT PER-VIEW PROFILES ---")
    for v in views:
        img_name = f"customer_{v}_processed.png"
        p = os.path.join(upload_dir, img_name)
        if not os.path.exists(p):
            legacy_map = {"front": "truoc.jpg", "back": "sau.jpg", "left": "trai.jpg", "right": "phai.jpg"}
            p = os.path.join(upload_dir, legacy_map[v])
        
        prof_id = resolve_profile_id("B22", v, pipeline.profiles_dir)
        print(f"\n[VIEW] Testing {v} against profile '{prof_id}'...")
        try:
            res = pipeline.inspect_return(p, product_id=prof_id, output_dir=upload_dir)
            cnt = res.get("defect_count", 0)
            sev = res.get("severity", "UNKNOWN")
            print(f"       ==> Defects: {cnt} | Severity: {sev}")
            for d in res.get("defect_details", []):
                print(f"           - {d.get('category')}: {d.get('label')} at box {d.get('box')}")
        except Exception as e:
            print(f"[ERROR] View {v} failed: {e}")

if __name__ == "__main__":
    test()
