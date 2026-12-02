"""
training/generate_benchmark_scenarios.py
========================================
Sinh toàn bộ 5 tập dữ liệu khuyết tật vật lý (D1 -> D5) phục vụ Benchmark học thuật:
- D1: Standard Benchmark (Điều kiện chuẩn)
- D2: Specular Glare (Lóa sáng men bóng do đèn flash)
- D3: Illumination Variation (Biến thiên độ sáng và nhiệt độ màu)
- D4: Perspective Tilt & Handheld Misalignment (Nghiêng góc & rung lắc)
- D5: Intricate Artistry (Khuyết tật đè lên hoa văn vẽ tay nghệ nhân phức tạp)

Lưu toàn bộ dữ liệu vật lý và ground-truth JSON sang ổ E: (E:\Ceramic_Defect_Benchmark\)
"""

import os
import sys
import cv2
import json
import time
import math
import random
import shutil
import numpy as np
from typing import List, Dict, Any, Tuple

# Đảm bảo in tiếng Việt chuẩn trên Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def inject_specular_glare(rgba: np.ndarray, bbox: List[int]) -> np.ndarray:
    """
    Kịch bản D2: Mô phỏng đốm lóa sáng phản xạ gương (Specular Glare) trên men gốm bóng.
    Tạo đốm lóa có tâm bão hòa (RGB >= 245), tăng sáng thuần túy Delta L > 20, 
    không có rãnh tối và tiêu sắc (Delta Chroma < 5).
    """
    out = rgba.copy()
    bgr = out[:, :, :3].astype(np.float32)
    alpha = out[:, :, 3]
    h, w = bgr.shape[:2]

    # Tìm vùng thân bình (alpha > 200) cách xa vết lỗi hoặc ở vùng lân cận
    bx, by, bw, bh = bbox
    cx_def, cy_def = bx + bw // 2, by + bh // 2

    # Lấy các điểm ngẫu nhiên trên thân bình
    y_indices, x_indices = np.where(alpha > 220)
    if len(x_indices) == 0:
        return out

    # Chọn 1-2 đốm lóa trên thân bình
    num_glares = random.randint(1, 2)
    for _ in range(num_glares):
        # Chọn vị trí lóa (cố gắng cách vết lỗi ít nhất 30px hoặc đặt ở nửa thân bình)
        for _attempt in range(20):
            idx = random.randint(0, len(x_indices) - 1)
            gx, gy = int(x_indices[idx]), int(y_indices[idx])
            dist = math.hypot(gx - cx_def, gy - cy_def)
            if dist > 35:
                break

        # Bán kính đốm lóa
        rx = random.randint(15, 32)
        ry = random.randint(10, 24)
        angle = random.uniform(-30, 30)

        # Tạo mặt nạ ellipse Gauss
        Y, X = np.ogrid[:h, :w]
        rad = math.radians(angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        dx = X - gx
        dy = Y - gy
        x_rot = dx * cos_a + dy * sin_a
        y_rot = -dx * sin_a + dy * cos_a
        dist_sq = (x_rot / max(1, rx)) ** 2 + (y_rot / max(1, ry)) ** 2

        # Cường độ lóa giảm dần theo hàm Gauss
        glare_intensity = np.exp(-dist_sq * 1.8) * (alpha > 100)
        glare_surge = glare_intensity[:, :, np.newaxis] * 210.0

        # Áp lóa sáng thuần túy (Pure additive surge)
        bgr = np.clip(bgr + glare_surge, 0, 255)

        # Tâm lóa bão hòa cảm biến camera (R, G, B >= 245)
        core_mask = (dist_sq < 0.25) & (alpha > 150)
        bgr[core_mask] = np.clip(bgr[core_mask] * 0.2 + 250.0 * 0.8, 0, 255)

    out[:, :, :3] = bgr.astype(np.uint8)
    return out


def apply_illumination_variation(rgba: np.ndarray) -> np.ndarray:
    """
    Kịch bản D3: Biến thiên độ rọi sáng và nhiệt độ màu (Ánh sáng vàng / Thiếu sáng phòng).
    """
    out = rgba.copy()
    bgr = out[:, :, :3].astype(np.float32)
    alpha = (out[:, :, 3].astype(np.float32) / 255.0)[:, :, np.newaxis]
    h, w = bgr.shape[:2]

    mode = random.choice(["dim_warm", "bright_cool", "directional_shadow"])

    if mode == "dim_warm":
        # Thiếu sáng phòng ngủ + Đèn sợi đốt ánh vàng
        gamma = random.uniform(0.70, 0.85)
        bgr = 255.0 * np.power(bgr / 255.0, 1.0 / gamma)
        # Tăng đỏ/vàng, giảm xanh dương
        bgr[:, :, 0] *= random.uniform(0.75, 0.85)  # B
        bgr[:, :, 1] *= random.uniform(0.95, 1.05)  # G
        bgr[:, :, 2] *= random.uniform(1.10, 1.20)  # R
    elif mode == "bright_cool":
        # Sáng gắt + Đèn huỳnh quang ánh xanh lạnh
        gamma = random.uniform(1.15, 1.35)
        bgr = 255.0 * np.power(bgr / 255.0, 1.0 / gamma)
        bgr[:, :, 0] *= random.uniform(1.10, 1.20)  # B
        bgr[:, :, 2] *= random.uniform(0.85, 0.95)  # R
    else:
        # Ánh sáng đổ bóng một bên (Directional lighting gradient)
        X = np.linspace(-1.0, 1.0, w)[np.newaxis, :, np.newaxis]
        grad = 1.0 + 0.35 * X * random.choice([-1.0, 1.0])
        bgr = bgr * grad

    # Giữ nguyên nền ngoài, chỉ áp biến thiên lên thân bình
    bgr_clean = np.clip(bgr, 0, 255)
    orig_bgr = rgba[:, :, :3].astype(np.float32)
    final_bgr = bgr_clean * alpha + orig_bgr * (1.0 - alpha)

    out[:, :, :3] = np.clip(final_bgr, 0, 255).astype(np.uint8)
    return out


def apply_perspective_tilt(rgba: np.ndarray, bbox: List[int]) -> Tuple[np.ndarray, List[int]]:
    """
    Kịch bản D4: Mô phỏng cầm tay tự do chụp bị nghiêng góc 5-10 độ và rung lắc nhẹ.
    Đồng thời biến đổi tọa độ Bounding Box qua ma trận Homography để nhãn ground-truth chuẩn xác.
    """
    h, w = rgba.shape[:2]
    angle = random.uniform(-7.5, 7.5)
    scale = random.uniform(0.96, 1.04)
    tx = random.uniform(-12, 12)
    ty = random.uniform(-10, 10)

    # Tâm xoay
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    # Thêm biến dạng phối cảnh nhẹ (Perspective shear)
    pts1 = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    pts2 = cv2.transform(pts1.reshape(-1, 1, 2), M).reshape(-1, 2)
    # Thêm jitter nhẹ vào 4 góc
    shear = random.uniform(-8, 8)
    pts2[0, 0] += shear
    pts2[1, 0] -= shear
    H_mat = cv2.getPerspectiveTransform(pts1, pts2)

    warped = cv2.warpPerspective(rgba, H_mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=[0, 0, 0, 0])

    # Chuyển đổi tọa độ Bounding Box qua H_mat
    bx, by, bw, bh = bbox
    box_corners = np.float32([
        [bx, by],
        [bx + bw, by],
        [bx + bw, by + bh],
        [bx, by + bh]
    ]).reshape(-1, 1, 2)

    warped_corners = cv2.perspectiveTransform(box_corners, H_mat).reshape(-1, 2)
    x_min = int(max(0, np.floor(warped_corners[:, 0].min())))
    y_min = int(max(0, np.floor(warped_corners[:, 1].min())))
    x_max = int(min(w - 1, np.ceil(warped_corners[:, 0].max())))
    y_max = int(min(h - 1, np.ceil(warped_corners[:, 1].max())))
    new_bbox = [x_min, y_min, max(5, x_max - x_min), max(5, y_max - y_min)]

    # Thêm rung lắc mờ chuyển động nhẹ (Motion blur kernel 3px trên 35% ảnh)
    if random.random() < 0.35:
        ksize = 3
        kernel = np.zeros((ksize, ksize))
        kernel[int((ksize - 1) / 2), :] = np.ones(ksize)
        kernel /= ksize
        warped_bgr = cv2.filter2D(warped[:, :, :3], -1, kernel)
        warped[:, :, :3] = warped_bgr

    return warped, new_bbox


def inject_intricate_artistry(rgba: np.ndarray, bbox: List[int]) -> np.ndarray:
    """
    Kịch bản D5: Khuyết tật đè trực tiếp lên nét vẽ hoa văn nghệ nhân (rồng, sen màu lam đậm).
    Bổ sung các nét cọ màu lam thủ công (Cobalt Blue Artisan Strokes) vắt ngang hoặc ôm sát vết lỗi
    để thử thách năng lực bóc tách vi sai delta_f -> 0 của mô hình.
    """
    out = rgba.copy()
    bgr = out[:, :, :3]
    alpha = out[:, :, 3]
    h, w = bgr.shape[:2]

    bx, by, bw, bh = bbox
    cx, cy = bx + bw // 2, by + bh // 2

    # Màu lam gốm Bát Tràng truyền thống (Cobalt Blue: B=130..165, G=60..85, R=20..40)
    cobalt_bgr = np.array([random.randint(130, 165), random.randint(60, 85), random.randint(20, 40)], dtype=np.uint8)

    # Vẽ 2-3 nét cọ uốn lượn nghệ nhân cắt ngang vết lỗi
    stroke_layer = np.zeros((h, w, 3), dtype=np.uint8)
    stroke_mask = np.zeros((h, w), dtype=np.uint8)

    num_strokes = random.randint(2, 4)
    for _ in range(num_strokes):
        # Điểm bắt đầu và kết thúc đi xuyên qua khu vực bbox
        p_start = (int(cx + random.uniform(-bw * 1.5, bw * 1.5)), int(cy + random.uniform(-bh * 1.5, -bh * 0.3)))
        p_mid   = (int(cx + random.uniform(-bw * 0.8, bw * 0.8)), cy)
        p_end   = (int(cx + random.uniform(-bw * 1.5, bw * 1.5)), int(cy + random.uniform(bh * 0.3, bh * 1.5)))

        curve_pts = []
        for t in np.linspace(0, 1, 20):
            # Đường cong Bezier bậc 2
            bx_t = (1 - t)**2 * p_start[0] + 2 * (1 - t) * t * p_mid[0] + t**2 * p_end[0]
            by_t = (1 - t)**2 * p_start[1] + 2 * (1 - t) * t * p_mid[1] + t**2 * p_end[1]
            curve_pts.append([int(bx_t), int(by_t)])
        curve_pts = np.array(curve_pts, dtype=np.int32)

        thickness = random.randint(2, 4)
        cv2.polylines(stroke_layer, [curve_pts], isClosed=False, color=cobalt_bgr.tolist(), thickness=thickness, lineType=cv2.LINE_AA)
        cv2.polylines(stroke_mask, [curve_pts], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)

    # Làm mờ mép nét cọ nghệ nhân như mực loang trên men
    stroke_mask = cv2.GaussianBlur(stroke_mask, (3, 3), 0)
    valid_stroke = (stroke_mask > 20) & (alpha > 180)

    # Trộn màu mực lam vào men gốm bán trong suốt (alpha blending 0.70)
    opacity = random.uniform(0.65, 0.82)
    bgr[valid_stroke] = np.clip(
        bgr[valid_stroke] * (1.0 - opacity) + stroke_layer[valid_stroke] * opacity, 0, 255
    ).astype(np.uint8)

    out[:, :, :3] = bgr
    return out


def generate_all_scenarios(
    gt_json_path: str,
    output_root: str = r"E:\Ceramic_Defect_Benchmark"
):
    print("=" * 76)
    print("      QUY TRÌNH SINH 5 TẬP DỮ LIỆU KHUYẾT TẬT VẬT LÝ HỌC THUẬT (D1 -> D5)      ")
    print("=" * 76)
    print(f">> Thư mục gốc lưu trữ: {output_root}")

    if not os.path.exists(gt_json_path):
        raise FileNotFoundError(f"Không tìm thấy file ground truth: {gt_json_path}")

    with open(gt_json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    total_records = len(records)
    print(f">> Đọc thành công {total_records} mẫu khuyết tật ground-truth chuẩn.")

    # Tạo 5 thư mục kịch bản
    scenarios = {
        "D1": ("D1_Standard", "Điều kiện chuẩn (Standard Benchmark)"),
        "D2": ("D2_Specular_Glare", "Lóa sáng men bóng (Specular Glare)"),
        "D3": ("D3_Illumination", "Biến thiên ánh sáng (Illumination Variation)"),
        "D4": ("D4_Perspective_Tilt", "Nghiêng góc & Rung lắc (Perspective Tilt)"),
        "D5": ("D5_Intricate_Artistry", "Hoa văn nghệ nhân phức tạp (Intricate Artistry)")
    }

    dirs = {}
    catalogs = {k: [] for k in scenarios.keys()}

    for k, (subfolder, desc) in scenarios.items():
        p = os.path.join(output_root, subfolder)
        os.makedirs(p, exist_ok=True)
        dirs[k] = p
        print(f"  [{k}] {desc:<48} -> {p}")

    print("-" * 76)
    print(f"[*] Bắt đầu sinh 5 x {total_records} = {total_records * 5} ảnh vật lý chất lượng cao...")

    start_time = time.time()
    showcase_sample = None

    for idx, r in enumerate(records, 1):
        src_path = r["synthetic_image_path"]
        if not os.path.exists(src_path):
            continue

        im_rgba = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
        if im_rgba is None:
            continue

        item_id = r["item_id"]
        bbox = r["bbox_xywh"]
        fn = f"{item_id}.png"

        # 1. D1: Standard Benchmark (Ảnh gốc sạch)
        d1_path = os.path.join(dirs["D1"], fn)
        cv2.imwrite(d1_path, im_rgba)
        r_d1 = r.copy()
        r_d1["scenario"] = "D1"
        r_d1["image_path"] = d1_path
        catalogs["D1"].append(r_d1)

        # 2. D2: Specular Glare (Lóa sáng men bóng)
        im_d2 = inject_specular_glare(im_rgba, bbox)
        d2_path = os.path.join(dirs["D2"], fn)
        cv2.imwrite(d2_path, im_d2)
        r_d2 = r.copy()
        r_d2["scenario"] = "D2"
        r_d2["image_path"] = d2_path
        catalogs["D2"].append(r_d2)

        # 3. D3: Illumination Variation (Biến thiên ánh sáng & nhiệt độ màu)
        im_d3 = apply_illumination_variation(im_rgba)
        d3_path = os.path.join(dirs["D3"], fn)
        cv2.imwrite(d3_path, im_d3)
        r_d3 = r.copy()
        r_d3["scenario"] = "D3"
        r_d3["image_path"] = d3_path
        catalogs["D3"].append(r_d3)

        # 4. D4: Perspective Tilt & Handheld Misalignment
        im_d4, bbox_d4 = apply_perspective_tilt(im_rgba, bbox)
        d4_path = os.path.join(dirs["D4"], fn)
        cv2.imwrite(d4_path, im_d4)
        r_d4 = r.copy()
        r_d4["scenario"] = "D4"
        r_d4["image_path"] = d4_path
        r_d4["bbox_xywh"] = bbox_d4
        catalogs["D4"].append(r_d4)

        # 5. D5: Intricate Artistry (Khuyết tật đè lên hoa văn vẽ tay rực rỡ)
        im_d5 = inject_intricate_artistry(im_rgba, bbox)
        d5_path = os.path.join(dirs["D5"], fn)
        cv2.imwrite(d5_path, im_d5)
        r_d5 = r.copy()
        r_d5["scenario"] = "D5"
        r_d5["image_path"] = d5_path
        catalogs["D5"].append(r_d5)

        # Lưu lại mẫu đại diện đầu tiên để làm Showcase so sánh
        if showcase_sample is None and "crack_00" in item_id:
            showcase_sample = {
                "item_id": item_id,
                "ref_path": r["reference_image_path"],
                "d1": im_rgba,
                "d2": im_d2,
                "d3": im_d3,
                "d4": im_d4,
                "d5": im_d5,
                "bbox": bbox
            }

        if idx % 50 == 0 or idx == total_records:
            elapsed = time.time() - start_time
            rate = idx * 5 / max(1e-4, elapsed)
            print(f"  -> Tiến độ: {idx:3d}/{total_records} mẫu ({idx*5:4d}/{total_records*5} ảnh) - {rate:.1f} ảnh/s")

    total_time = time.time() - start_time

    # Lưu 5 file ground truth JSON độc lập
    for k in scenarios.keys():
        json_file = os.path.join(output_root, f"ground_truth_{k}.json")
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(catalogs[k], f, ensure_ascii=False, indent=2)
        print(f">> Đã lưu sổ ground-truth {k}: {json_file} ({len(catalogs[k])} mẫu)")

    # Lưu Master Manifest
    manifest = {
        "dataset_name": "Bat Trang Ceramic Defect Benchmark (D1-D5)",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images": total_records * 5,
        "scenarios": {k: {"folder": scenarios[k][0], "count": len(catalogs[k]), "description": scenarios[k][1]} for k in scenarios.keys()}
    }
    manifest_file = os.path.join(output_root, "benchmark_manifest.json")
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # 6. Tạo ảnh Showcase 5 kịch bản phục vụ Luận văn
    if showcase_sample is not None:
        create_benchmark_showcase(showcase_sample, output_root)

    print("=" * 76)
    print(f"✅ HOÀN TẤT SINH {total_records * 5} ẢNH VẬT LÝ TRONG {total_time:.2f} GIÂY!")
    print(f"📂 Vị trí lưu trữ dữ liệu hoàn chỉnh: {output_root}")
    print("=" * 76)


def create_benchmark_showcase(sample: Dict[str, Any], output_root: str):
    """Vẽ bảng so sánh trực quan 5 kịch bản (D1 -> D5) cho Báo cáo Luận văn"""
    print("[*] Đang tạo ảnh minh chứng trực quan 5 kịch bản (benchmark_scenarios_showcase.png)...")
    h_target = 600

    def prepare_tile(img_rgba: np.ndarray, title: str) -> np.ndarray:
        bgr = img_rgba[:, :, :3].copy()
        h, w = bgr.shape[:2]
        scale = h_target / float(h)
        resized = cv2.resize(bgr, (int(w * scale), h_target), interpolation=cv2.INTER_AREA)

        # Header bar
        header = np.full((55, resized.shape[1], 3), 28, dtype=np.uint8)
        cv2.putText(header, title, (12, 38), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([header, resized])

    t1 = prepare_tile(sample["d1"], "D1: Standard")
    t2 = prepare_tile(sample["d2"], "D2: Specular Glare")
    t3 = prepare_tile(sample["d3"], "D3: Illumination")
    t4 = prepare_tile(sample["d4"], "D4: Perspective Tilt")
    t5 = prepare_tile(sample["d5"], "D5: Intricate Art")

    board = np.hstack([t1, t2, t3, t4, t5])

    # Thêm tiêu đề lớn
    banner = np.full((80, board.shape[1], 3), 15, dtype=np.uint8)
    cv2.putText(banner, f"BO 5 KICH BAN QUANG HOC THU THACH DANH GIA MO HINH (D1 -> D5) - MAU: {sample['item_id']}", 
                (30, 52), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 240, 255), 2, cv2.LINE_AA)
    final_showcase = np.vstack([banner, board])

    out_p1 = os.path.join(output_root, "benchmark_scenarios_showcase.png")
    cv2.imwrite(out_p1, final_showcase)

    # Sao chép vào thư mục artifact để xem trực tiếp
    artifact_dir = r"C:\Users\Admin\.gemini\antigravity\brain\0be54c72-c011-48ac-8bc0-05b3b2dece32"
    if os.path.isdir(artifact_dir):
        out_p2 = os.path.join(artifact_dir, "benchmark_scenarios_showcase.png")
        cv2.imwrite(out_p2, final_showcase)

    print(f">> Đã lưu ảnh Showcase tại: {out_p1}")


if __name__ == "__main__":
    gt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_truth_defects.json")
    out_dir = r"E:\Ceramic_Defect_Benchmark"
    generate_all_scenarios(gt_path, out_dir)
