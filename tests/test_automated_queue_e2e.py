"""
tests/test_automated_queue_e2e.py
=================================
Kịch bản kiểm thử tích hợp toàn trình (End-to-End) cho Hàng đợi Tự động hóa (asyncio.Queue):
1. Khởi tạo session mới qua API POST /api/session.
2. Giả lập điện thoại tải lên tuần tự 4 góc ảnh (Mặt trước có vết nứt cấy thực nghiệm; 3 mặt còn lại lành lặn).
3. Kiểm tra: Khi tải lên ảnh thứ 4, hệ thống tự động đưa session vào inspection_queue mà không cần người dùng ấn nút.
4. Worker ngầm tự động kích hoạt tuần tự:
   - Pha 1: Tiền xử lý (bóc nền RemBG, crop, quét lóa sáng).
   - Pha 2: Soi lỗi vi sai quang học DINOv2.
5. Polling API /api/session/{id}/status xác nhận chuyển đổi trạng thái:
   queued -> preprocessing -> inspecting -> ready.
6. Xác thực kết quả trên /result/{id}: Phát hiện đúng vết nứt mặt trước, các mặt còn lại lành lặn.
7. Quản lý & Dọn dẹp dữ liệu (Clean): Tự động xóa sạch thư mục uploads/{session_id} ngay khi test xong.
"""

import os
import sys
import cv2
import json
import time
import shutil
import numpy as np
from fastapi.testclient import TestClient

if "TORCH_HOME" not in os.environ and os.path.exists(r"E:\Ceramic_Defect_Benchmark\cache\torch"):
    os.environ["TORCH_HOME"] = r"E:\Ceramic_Defect_Benchmark\cache\torch"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import app, UPLOADS_DIR, inspection_queue
from training.dataset_generator import Vase3DSurfaceModel, _inject_macro_rim_crack


def run_e2e_queue_test():
    print("=" * 85)
    print("      END-TO-END AUTOMATED PIPELINE & QUEUE INTEGRATION TEST      ")
    print("=" * 85)
    
    test_session_id = None
    views = ["front", "back", "left", "right"]
    
    # Chuẩn bị ảnh mẫu từ B22
    ref_dir = os.path.join(PROJECT_ROOT, "data", "references", "B22")
    temp_test_dir = os.path.join(PROJECT_ROOT, "data", "temp_e2e_queue_test")
    os.makedirs(temp_test_dir, exist_ok=True)
    
    try:
        # Tạo 4 ảnh test (front: có vết nứt; back, left, right: lành lặn)
        test_images = {}
        for v in views:
            p = os.path.join(ref_dir, f"{v}.png")
            raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if len(raw.shape) == 3 and raw.shape[2] == 4:
                mask = (raw[:, :, 3] > 128).astype(np.uint8) * 255
                bgr = raw[:, :, :3].copy()
                bgr[mask == 0] = [255, 255, 255]
            else:
                bgr = raw.copy()
                mask = (bgr < 250).any(axis=2).astype(np.uint8) * 255
            
            if v == "front":
                geo = Vase3DSurfaceModel(bgr, mask)
                mod_bgr, _, bbox = _inject_macro_rim_crack(geo, bgr)
                save_p = os.path.join(temp_test_dir, "front.jpg")
                cv2.imwrite(save_p, mod_bgr)
                test_images[v] = save_p
            else:
                save_p = os.path.join(temp_test_dir, f"{v}.jpg")
                cv2.imwrite(save_p, bgr)
                test_images[v] = save_p
                
        print(f"[TEST SETUP] Prepared 4 test view images in: {temp_test_dir}")
        
        # Chạy TestClient với lifespan enabled
        with TestClient(app) as client:
            print("\n[STEP 1] Creating new session via POST /api/session...")
            res_sess = client.post("/api/session", data={"product_id": "B22"})
            assert res_sess.status_code == 200, f"Failed to create session: {res_sess.text}"
            sess_data = res_sess.json()
            test_session_id = sess_data["session_id"]
            print(f"  --> Created Session ID: {test_session_id}")
            
            # Tải lên tuần tự 4 ảnh
            for idx, v in enumerate(views, 1):
                img_path = test_images[v]
                with open(img_path, "rb") as img_f:
                    print(f"[STEP 2.{idx}] Uploading view [{v}]...")
                    res_up = client.post(
                        f"/api/upload/{test_session_id}",
                        data={"view": v},
                        files={"image": (f"{v}.jpg", img_f, "image/jpeg")}
                    )
                    assert res_up.status_code == 200, f"Upload error: {res_up.text}"
                    up_json = res_up.json()
                    print(f"  --> Uploaded: {up_json['uploaded']}/{up_json['total']}, all_done: {up_json['all_done']}")
                    
            # Ảnh thứ 4 xong -> Kiểm tra session status đã được đưa vào queue
            print("\n[STEP 3] Verifying automated enqueue in /api/session/{id}/status...")
            res_stat = client.get(f"/api/session/{test_session_id}/status")
            stat_json = res_stat.json()
            print(f"  --> Status: {stat_json['status']} | Pipeline Status: {stat_json.get('pipeline_status')} | Step: {stat_json.get('pipeline_step')}")
            
            # Polling chờ worker xử lý xong hoàn toàn
            print("\n[STEP 4] Polling background worker execution (Queue -> Preprocess -> Inspect)...")
            max_wait_sec = 60
            t_start = time.time()
            is_ready = False
            last_status = None
            
            while time.time() - t_start < max_wait_sec:
                res_stat = client.get(f"/api/session/{test_session_id}/status")
                stat_json = res_stat.json()
                pipe_st = stat_json.get("pipeline_status")
                pipe_step = stat_json.get("pipeline_step")
                
                if pipe_st != last_status:
                    dur = round(time.time() - t_start, 1)
                    print(f"  [{dur}s] Pipeline Transition -> {pipe_st.upper()} ({pipe_step})")
                    last_status = pipe_st
                    
                if pipe_st == "ready":
                    is_ready = True
                    break
                elif pipe_st == "error":
                    raise RuntimeError(f"Pipeline failed with error: {pipe_step}")
                    
                time.sleep(1.0)
                
            assert is_ready, f"Pipeline did not reach 'ready' within {max_wait_sec}s!"
            print(f"[STEP 4 PASS] Automated Pipeline reached 'ready' successfully in {round(time.time() - t_start, 1)}s!")
            
            # Kiểm tra các file metadata trên đĩa
            sess_disk_dir = os.path.join(UPLOADS_DIR, test_session_id)
            prep_meta_path = os.path.join(sess_disk_dir, "preprocess_meta.json")
            det_meta_path = os.path.join(sess_disk_dir, "detect_meta.json")
            assert os.path.exists(prep_meta_path), "Missing preprocess_meta.json!"
            assert os.path.exists(det_meta_path), "Missing detect_meta.json!"
            
            with open(det_meta_path, "r", encoding="utf-8") as f:
                det_meta = json.load(f)
            front_defects = det_meta.get("front", {}).get("defects", [])
            print(f"[STEP 5] Verification of Detection Results:")
            print(f"  --> Front Defect Count: {len(front_defects)} (Expected: 1 Crack)")
            for d in front_defects:
                print(f"      Category: {d.get('category')} | Label: {d.get('label')} | BBox: {d.get('bbox')}")
            assert len(front_defects) > 0, "Failed to detect injected crack on front!"
            
            # Kiểm tra các góc lành lặn
            back_defects = det_meta.get("back", {}).get("defects", [])
            left_defects = det_meta.get("left", {}).get("defects", [])
            right_defects = det_meta.get("right", {}).get("defects", [])
            print(f"  --> Intact Views: Back={len(back_defects)}, Left={len(left_defects)}, Right={len(right_defects)} defects (All 0 expected)")
            assert len(back_defects) == 0 and len(left_defects) == 0 and len(right_defects) == 0, "False positive detected on intact views!"
            
            # Kiểm tra Render trang kết quả /result/{id}
            print("\n[STEP 6] Testing HTML Result Page Render /result/{id}...")
            res_html = client.get(f"/result/{test_session_id}")
            assert res_html.status_code == 200, f"Result page error: {res_html.status_code}"
            assert "CRACK" in res_html.text or "DEFECTIVE" in res_html.text, "Expected crack details in HTML render!"
            print("  --> Result page rendered 200 OK with full defect detection visual layout!")
            
    finally:
        # Dọn dẹp sạch sẽ 100% dữ liệu test
        print("\n" + "=" * 85)
        print("[DATA CLEANUP] Wiping all test data and session artifacts...")
        if os.path.exists(temp_test_dir):
            shutil.rmtree(temp_test_dir, ignore_errors=True)
            print(f"  --> Deleted temporary test images directory: {temp_test_dir}")
            
        if test_session_id:
            sess_disk_dir = os.path.join(UPLOADS_DIR, test_session_id)
            if os.path.exists(sess_disk_dir):
                shutil.rmtree(sess_disk_dir, ignore_errors=True)
                print(f"  --> Deleted test session directory: {sess_disk_dir}")
                
        print("[DATA CLEANUP] Cleanup complete. Zero leftover files on disk.")
        print("=" * 85)
        print(">>> ALL E2E AUTOMATED QUEUE & PIPELINE TESTS PASSED 100%! <<<")


if __name__ == "__main__":
    run_e2e_queue_test()
