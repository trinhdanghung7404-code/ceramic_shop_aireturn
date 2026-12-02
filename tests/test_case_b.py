import os
import sys

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline, resolve_profile_id

def test():
    pipe = ReferencePipeline()
    case_b_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\test_cases\B22\case_b_defective"
    views = ["front", "back", "left", "right"]
    
    print("=== TESTING BENCHMARK CASE B (DEFECTIVE B22) ===")
    for v in views:
        im_path = os.path.join(case_b_dir, f"{v}.png")
        prof_id = resolve_profile_id("B22", v, pipe.profiles_dir)
        res = pipe.inspect_return(im_path, product_id=prof_id, output_dir=case_b_dir)
        print(f"  • {v.upper():<6}: count={res.get('defect_count')} | severity={res.get('severity')}")
        for d in res.get("defects", []):
            print(f"      - {d.get('category')}: {d.get('label')} at box {d.get('bbox')}")

if __name__ == "__main__":
    test()
