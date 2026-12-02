import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2, numpy as np, torch
from core.pipeline import ReferencePipeline
from config import PROFILES_DIR

# Let's test current code on historical sessions before and after
sessions = {
    "d711adbf": "B22",
    "d5fb7b1b": "B6",
    "82281fcd": "B6",
    "cce7ffe0": "B22",
    "e5a41425": "B15"
}

uploads_dir = os.path.join(PROJECT_ROOT, "uploads")
views = ["front", "back", "left", "right"]

pipe = ReferencePipeline(profiles_dir=PROFILES_DIR)

for sess_id, vase_id in sessions.items():
    sess_dir = os.path.join(uploads_dir, sess_id)
    print(f"\n--- Session: {sess_id} (Vase {vase_id}) ---")
    for idx, v in enumerate(views, 1):
        img_p = os.path.join(sess_dir, f"customer_{v}_processed.png")
        if not os.path.exists(img_p):
            continue
        pid = f"{vase_id}_{idx:02d}_{v}"
        res = pipe.inspect_return(img_p, pid, output_dir=sess_dir)
        status = "INTACT" if not res.get("is_damaged") else f"DEFECTIVE ({len(res.get('defects', []))} defects)"
        print(f"  [{v:<5}] {status}")
        for d in res.get("defects", []):
            print(f"       -> {d.get('category')} ({d.get('label')}) at bbox={d.get('bbox')}, y_norm={d.get('y_norm')}")
