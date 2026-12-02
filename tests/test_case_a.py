import os
import sys

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")
from core.pipeline import ReferencePipeline, resolve_profile_id

def test():
    pipe = ReferencePipeline()
    case_a_dir = r"C:\Users\Admin\Documents\Module4_AIReturn\data\test_cases\B22\case_a_intact"
    views = ["front", "back", "left", "right"]
    
    print("=== TESTING BENCHMARK CASE A (INTACT B22) ===")
    for v in views:
        im_path = os.path.join(case_a_dir, f"{v}.png")
        prof_id = resolve_profile_id("B22", v, pipe.profiles_dir)
        res = pipe.inspect_return(im_path, product_id=prof_id, output_dir=case_a_dir)
        print(f"  • {v.upper():<6}: count={res.get('defect_count')} | severity={res.get('severity')}")

if __name__ == "__main__":
    test()
