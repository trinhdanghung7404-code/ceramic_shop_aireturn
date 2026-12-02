import os

app_path = r"C:\Users\Admin\Documents\Module4_AIReturn\app.py"
with open(app_path, "r", encoding="utf-8") as f:
    content = f.read()

target = """    if not session:
        if os.path.isdir(session_dir):
            views_info = {}
            for v in VIEWS:
                if os.path.exists(os.path.join(session_dir, f"{v}.jpg")):
                    views_info[v] = {"status": "uploaded", "url": f"/uploads/{session_id}/{v}.jpg"}
                else:
                    views_info[v] = {"status": "pending", "url": None}
            session = {
                "product_id": "B1",
                "views": views_info,
                "status": "complete" if all(v["status"] == "uploaded" for v in views_info.values()) else "in_progress",
            }
        else:
            return HTMLResponse("<h2 style='color:red'>Session không tồn tại hoặc đã hết hạn</h2>", status_code=404)"""

replacement = """    if not session:
        if os.path.isdir(session_dir):
            views_info = {}
            legacy_rev = {"front": "truoc", "back": "sau", "left": "trai", "right": "phai"}
            for v in VIEWS:
                candidates = [
                    f"customer_{v}_processed.png",
                    f"{v}.jpg",
                    f"{v}.png",
                    f"{legacy_rev.get(v, v)}.jpg",
                    f"{legacy_rev.get(v, v)}.png"
                ]
                found_url = None
                for c in candidates:
                    if os.path.exists(os.path.join(session_dir, c)):
                        found_url = f"/uploads/{session_id}/{c}"
                        break
                views_info[v] = {"status": "uploaded" if found_url else "pending", "url": found_url}

            resolved_pid = "B22"
            det_p = os.path.join(session_dir, "detect_meta.json")
            if os.path.exists(det_p):
                try:
                    import json
                    with open(det_p, "r", encoding="utf-8") as df:
                        dm = json.load(df)
                        for d_val in dm.values():
                            if isinstance(d_val, dict) and "product_id" in d_val:
                                resolved_pid = d_val["product_id"].split("_")[0]
                                break
                except Exception:
                    pass

            session = {
                "product_id": resolved_pid,
                "views": views_info,
                "status": "complete" if any(v["status"] == "uploaded" for v in views_info.values()) else "in_progress",
            }
        else:
            return HTMLResponse("<h2 style='color:red'>Session không tồn tại hoặc đã hết hạn</h2>", status_code=404)"""

content_norm = content.replace("\r\n", "\n")
target_norm = target.replace("\r\n", "\n")
if target_norm in content_norm:
    content_norm = content_norm.replace(target_norm, replacement)
    with open(app_path, "w", encoding="utf-8") as f:
        f.write(content_norm)
    print("Replaced successfully in app.py")
else:
    print("Target not found in content!")
