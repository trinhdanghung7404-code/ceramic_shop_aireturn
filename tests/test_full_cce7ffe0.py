import os
import sys
import cv2

sys.path.insert(0, r"C:\Users\Admin\Documents\Module4_AIReturn")

from core.preprocessor import clean_rembg_image
from core.pipeline import ReferencePipeline, resolve_profile_id

def main():
    session_id = "cce7ffe0"
    upload_dir = os.path.join(r"C:\Users\Admin\Documents\Module4_AIReturn\uploads", session_id)
    views = ["front", "back", "left", "right"]
    legacy_map = {"front": "truoc.jpg", "back": "sau.jpg", "left": "trai.jpg", "right": "phai.jpg"}

    print("=== 1. PREPROCESSING cce7ffe0 WITH REMBG ENABLED ===")
    for v in views:
        raw_path = os.path.join(upload_dir, legacy_map[v])
        out_path = os.path.join(upload_dir, f"customer_{v}_processed.png")
        if os.path.exists(raw_path):
            clean_img = clean_rembg_image(raw_path, target_size=1024)
            if clean_img is not None:
                cv2.imwrite(out_path, clean_img)
                print(f"  Preprocessed {v}: {out_path} ({clean_img.shape})")

    print("\n=== 2. RUNNING INSPECTION PIPELINE WITH RIGID AFFINE & CALIBRATED CD-MLP ===")
    pipe = ReferencePipeline()
    summary = {}
    for v in views:
        out_path = os.path.join(upload_dir, f"customer_{v}_processed.png")
        if not os.path.exists(out_path):
            continue
        prof_id = resolve_profile_id("B22", v, pipe.profiles_dir)
        print(f"\n[INSPECT] Inspecting {v} against {prof_id}...")
        res = pipe.inspect_return(out_path, product_id=prof_id, output_dir=upload_dir)
        cnt = res.get("defect_count", 0)
        sev = res.get("severity", "UNKNOWN")
        summary[v] = {"count": cnt, "severity": sev}
        print(f"  ==> {v.upper()} Result: Defects={cnt} | Severity={sev}")
        for d in res.get("defects", [])[:5]:
            print(f"      - {d.get('category')}: {d.get('label')} at {d.get('bbox')}")

    print("\n=== FINAL INSPECTION SUMMARY FOR cce7ffe0 ===")
    for v, s in summary.items():
        print(f"  • {v.upper():<6}: {s['count']} defects -> {s['severity']}")

if __name__ == "__main__":
    main()
