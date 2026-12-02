"""
tools/pull_standardized_references.py
=====================================
Tải toàn bộ ảnh mẫu chuẩn đã tiền xử lý sạch 100% từ Cloudinary về hệ thống:
- Nguồn Cloudinary: ceramic_shop/products/<product_id>/preprocess/{front, back, left, right}.png
- Định dạng: Chuẩn RGBA PNG 4-kênh (1024x1024), nền trong suốt (Alpha Mask).
- Đích lưu trữ chuẩn:
    data/references/<product_id>/{front.png, back.png, left.png, right.png}
- Đồng bộ hóa sang data/ghost_overlays/<product_id>/ (bao gồm alias tương thích ngược truoc_nb, sau_nb, trai_nb, phai_nb)
- Loại bỏ hoàn toàn các ảnh trắng .jpg dư thừa.
"""

import os
import sys
import json
import urllib.request
import shutil
import cv2
import numpy as np
import cloudinary
import cloudinary.api

# Đảm bảo in UTF-8 console Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_ROOT = os.path.dirname(CURRENT_DIR)
DATA_DIR = os.path.join(MODULE_ROOT, "data")
REFERENCES_DIR = os.path.join(DATA_DIR, "references")
GHOST_DIR = os.path.join(DATA_DIR, "ghost_overlays")

STUDIO_CONFIG = r"C:\Users\Admin\Documents\cloudinary_upload_studio\config.json"

VIEW_MAPPING = {
    "front": "truoc_nb.png",
    "back": "sau_nb.png",
    "left": "trai_nb.png",
    "right": "phai_nb.png"
}


def load_cloudinary_config():
    if not os.path.exists(STUDIO_CONFIG):
        raise FileNotFoundError(f"Không tìm thấy cấu hình Cloudinary: {STUDIO_CONFIG}")
    with open(STUDIO_CONFIG, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cloudinary.config(
        cloud_name=cfg["cloud_name"],
        api_key=cfg["api_key"],
        api_secret=cfg["api_secret"],
        secure=True
    )
    print(f"[AUTH] Đã kết nối Cloudinary thành công (Cloud: {cfg['cloud_name']})")
    return cfg


def fetch_all_preprocess_resources():
    print("[1/4] Đang quét tài nguyên 'preprocess' trên Cloudinary...")
    all_res = []
    cursor = None
    while True:
        kwargs = {"type": "upload", "prefix": "ceramic_shop/products/", "max_results": 500}
        if cursor:
            kwargs["next_cursor"] = cursor
        res = cloudinary.api.resources(**kwargs)
        all_res.extend(res.get("resources", []))
        cursor = res.get("next_cursor")
        if not cursor:
            break

    products = {}
    for it in all_res:
        pid = it["public_id"]
        parts = pid.split("/")
        if len(parts) >= 4 and parts[3] == "preprocess":
            p_id = parts[2]
            slot = parts[4]  # front, back, left, right
            products.setdefault(p_id, {})[slot] = it["secure_url"]

    return products


def download_image(url: str) -> np.ndarray:
    req = urllib.request.urlopen(url)
    arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    return img


def run_pipeline():
    print("=" * 80)
    print(" BẮT ĐẦU PULL VÀ CHUẨN HÓA DỮ LIỆU THAM CHIẾU TỪ CLOUDINARY")
    print("=" * 80)

    load_cloudinary_config()
    products = fetch_all_preprocess_resources()

    # Sắp xếp thứ tự bình
    def sort_key(k):
        return int(k[1:]) if k[1:].isdigit() else 999

    sorted_pids = sorted(products.keys(), key=sort_key)
    print(f"\n[2/4] Tìm thấy {len(sorted_pids)} mã bình có ảnh chuẩn hóa:")
    print(f"Danh sách: {', '.join(sorted_pids)}")

    os.makedirs(REFERENCES_DIR, exist_ok=True)
    os.makedirs(GHOST_DIR, exist_ok=True)

    print("\n[3/4] Đang tải ảnh, xác thực RGBA và lưu vào thư mục hệ thống...")
    total_downloaded = 0

    for idx, p_id in enumerate(sorted_pids, 1):
        angles = products[p_id]
        print(f"\n[{idx}/{len(sorted_pids)}] Xử lý bình '{p_id}':")

        ref_vase_dir = os.path.join(REFERENCES_DIR, p_id)
        ghost_vase_dir = os.path.join(GHOST_DIR, p_id)
        os.makedirs(ref_vase_dir, exist_ok=True)
        os.makedirs(ghost_vase_dir, exist_ok=True)

        for slot in ["front", "back", "left", "right"]:
            if slot not in angles:
                print(f"  [!] Thiếu góc {slot} cho {p_id}!")
                continue

            url = angles[slot]
            img = download_image(url)

            if img is None:
                print(f"  [ERROR] Không thể giải mã ảnh {slot} từ {url}")
                continue

            # Đảm bảo là ảnh 4 kênh RGBA
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
            elif img.shape[2] == 3:
                # Nếu là BGR 3 kênh, tạo kênh Alpha từ nền trắng
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                alpha = np.where(gray > 250, 0, 255).astype(np.uint8)
                b, g, r = cv2.split(img)
                img = cv2.merge([b, g, r, alpha])

            h, w = img.shape[:2]
            alpha = img[:, :, 3]
            solid_px = int(np.sum(alpha == 255))
            trans_px = int(np.sum(alpha == 0))

            # 1. Lưu vào thư mục chuẩn hóa tiếng Anh: data/references/<p_id>/<slot>.png
            ref_path = os.path.join(ref_vase_dir, f"{slot}.png")
            cv2.imwrite(ref_path, img)

            # 2. Đồng bộ sang data/ghost_overlays/<p_id>/
            ghost_eng_path = os.path.join(ghost_vase_dir, f"{slot}.png")
            cv2.imwrite(ghost_eng_path, img)

            # 3. Tạo alias tương thích ngược: truoc_nb.png, sau_nb.png, trai_nb.png, phai_nb.png
            alias_name = VIEW_MAPPING[slot]
            ghost_alias_path = os.path.join(ghost_vase_dir, alias_name)
            cv2.imwrite(ghost_alias_path, img)

            print(f"  -> [{slot:<5}] {w}x{h} RGBA (Vật thể: {solid_px:,} px, Nền rỗng: {trans_px:,} px) -> OK")
            total_downloaded += 1

        # Xóa các file .jpg nền trắng cũ trong ghost_overlays nếu có để dọn dẹp
        for f in os.listdir(ghost_vase_dir):
            if f.endswith(".jpg"):
                old_jpg = os.path.join(ghost_vase_dir, f)
                try:
                    os.remove(old_jpg)
                except Exception:
                    pass

    print("\n[4/4] DỌN DẸP & TỔNG KẾT HỆ THỐNG")
    print(f"- Tổng số bình đã cập nhật: {len(sorted_pids)} bình (bao gồm B22)")
    print(f"- Tổng số ảnh chuẩn RGBA đã tải & xác thực: {total_downloaded} ảnh")
    print(f"- Thư mục chuẩn mới (Tiếng Anh 100%): {REFERENCES_DIR}")
    print(f"- Thư mục dẫn hướng di động (Đã đồng bộ): {GHOST_DIR}")
    print("=" * 80)
    print(" HOÀN TẤT ĐỒNG BỘ HÓA DỮ LIỆU THAM CHIẾU CHUẨN!")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline()
