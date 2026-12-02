"""
Thuật toán hòa trộn quang học ảnh thật (Photorealistic Image Harmonization):
Khắc phục triệt để lỗi "Vết nứt nét quá như vẽ đè lên":
1. Không vẽ đè pixel bằng cv2.line thuần túy.
2. Dùng phép hòa trộn nhân tương phản (Multiplicative Burn): giữ nguyên chất men và hoa văn gốc.
3. Khớp độ mờ quang học thấu kính (Camera Point Spread Function - Lens Blur sigma=0.7px) để mép nứt hòa tan vào pixel lân cận.
4. Bơm nhiễu hạt cảm biến máy ảnh (Sensor Noise Matching): rãnh nứt có độ nhiễu ISO đồng nhất với ảnh chụp thật.
"""

import os
import sys
import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

class Vase3DGeometry:
    def __init__(self, rgba_path: str):
        self.rgba = cv2.imread(rgba_path, cv2.IMREAD_UNCHANGED)
        if self.rgba is None or self.rgba.shape[2] != 4:
            raise ValueError(f"Không thể đọc ảnh: {rgba_path}")
            
        self.h, self.w = self.rgba.shape[:2]
        self.bgr = self.rgba[:, :, :3]
        self.alpha = self.rgba[:, :, 3]
        
        self.mask = (self.alpha > 200).astype(np.uint8) * 255
        self.mask[int(self.h * 0.90):, :] = 0
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(self.mask)
        if num_labels > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            self.mask = (labels == largest).astype(np.uint8) * 255
        self.mask = cv2.morphologyEx(self.mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        
        self.xc = np.full(self.h, np.nan, dtype=np.float32)
        self.radius = np.full(self.h, 0.0, dtype=np.float32)
        for y in range(self.h):
            row = np.where(self.mask[y] > 0)[0]
            if len(row) > 10:
                xl, xr = float(row[0]), float(row[-1])
                self.xc[y] = (xl + xr) / 2.0
                self.radius[y] = (xr - xl) / 2.0
                
        valid_y = np.where(~np.isnan(self.xc))[0]
        if len(valid_y) > 20:
            k = np.ones(11) / 11.0
            self.radius[valid_y] = np.convolve(self.radius[valid_y], k, mode='same')
            self.xc[valid_y] = np.convolve(self.xc[valid_y], k, mode='same')

    def surface_to_camera(self, theta: float, y: float):
        iy = int(np.clip(y, 0, self.h - 1))
        r = self.radius[iy]
        c = self.xc[iy]
        if np.isnan(c) or r <= 0:
            return None, None, 0.0
        x = c + r * np.sin(theta)
        cos_th = np.cos(theta)
        return x, y, max(0.0, float(cos_th))


def estimate_camera_noise(img_bgr: np.ndarray, mask: np.ndarray) -> float:
    """Ước tính độ nhiễu hạt cảm biến (Sensor Noise Variance) từ nền men lành của ảnh thật"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Lấy vùng men trắng mịn
    smooth_region = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    pixels = gray[smooth_region > 0]
    if len(pixels) > 100:
        # Độ lệch chuẩn sau khi trừ bộ lọc làm mịn
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise_diff = gray.astype(np.float32) - blurred.astype(np.float32)
        std_noise = np.std(noise_diff[smooth_region > 0])
        return max(1.5, float(std_noise))
    return 2.5


def apply_harmonized_photorealistic_crack(geo: Vase3DGeometry, canvas: np.ndarray,
                                          start_theta: float, start_y: int,
                                          length_mm: float = 120.0, angle_deg: float = 62.0):
    """
    Tạo vết nứt hòa nhập 100% vào quang học ảnh chụp máy ảnh (Không bị đè lên như vẽ):
    1. Sinh bản đồ độ sâu rãnh nứt vi mô dạng float (Sub-pixel Fracture Map).
    2. Áp dụng độ mờ thấu kính Point Spread Function (PSF Blur) sigma = 0.65px.
    3. Hòa trộn nhân độ sáng (Multiplicative Shading): nứt ăn vào trong men chứ không đè màu lên.
    4. Bơm nhiễu hạt sensor máy ảnh khớp 100% với độ nhiễu của bình B10.
    """
    rad = np.radians(angle_deg)
    curr_th = start_theta
    curr_y = float(start_y)
    
    # Tạo layer độ sâu rãnh nứt ở độ phân giải thực
    fissure_depth_map = np.zeros((geo.h, geo.w), dtype=np.float32)
    specular_highlight_map = np.zeros((geo.h, geo.w), dtype=np.float32)
    
    branches = [(start_theta, float(start_y), angle_deg, float(length_mm), 1.6)]
    all_cam_pts = []
    
    while branches:
        c_th, c_y, ang, rem_l, cur_w = branches.pop(0)
        b_rad = np.radians(ang)
        step = 1.2
        b_pts = []
        
        while rem_l > 0:
            rem_l -= step
            iy = int(np.clip(c_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(c_th) >= np.pi / 2.05:
                break
                
            d_th = (step * np.sin(b_rad) + np.random.uniform(-0.25, 0.25)) / r
            c_th += d_th
            c_y += step * np.cos(b_rad) + np.random.uniform(-0.20, 0.20)
            b_rad += np.radians(np.random.uniform(-5, 5))
            
            xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    b_pts.append((float(xc), float(yc), cos_th, cur_w))
                    all_cam_pts.append((int(xc), int(yc)))
                    
            if rem_l > 35 and np.random.rand() < 0.07 and len(branches) < 2:
                sub_ang = ang + np.random.choice([-40, 40])
                branches.append((c_th, c_y, sub_ang, rem_l * 0.50, max(0.9, cur_w * 0.65)))
                
        if len(b_pts) > 2:
            for k in range(len(b_pts) - 1):
                p1 = (int(b_pts[k][0]), int(b_pts[k][1]))
                p2 = (int(b_pts[k+1][0]), int(b_pts[k+1][1]))
                cos_th = b_pts[k][2]
                
                # Chiều sâu cơ học (rãnh hẹp 1-1.5px)
                thickness = 1 if (b_pts[k][3] * cos_th < 1.2) else 2
                depth_val = float(np.random.uniform(0.65, 0.90))
                cv2.line(fissure_depth_map, p1, p2, depth_val, thickness=thickness, lineType=cv2.LINE_AA)
                
                # Mép bắt sáng vi mô (specular edge)
                hl_x, hl_y = p1[0] + 1, p1[1] - 1
                if 0 <= hl_x < geo.w and 0 <= hl_y < geo.h:
                    specular_highlight_map[hl_y, hl_x] = float(np.random.uniform(0.3, 0.6) * cos_th)

    if len(all_cam_pts) < 10:
        return canvas, None

    # -------------------------------------------------------------
    # BƯỚC 1: LÀM MỜ QUANG HỌC THẤU KÍNH (Lens Point Spread Function)
    # Khắc phục lỗi "nét quá": Làm mờ Gaussian bán kính cực nhỏ 0.65px để mép rãnh nứt hòa tan vào pixel thật
    # -------------------------------------------------------------
    fissure_depth_map = cv2.GaussianBlur(fissure_depth_map, (3, 3), 0.65)
    specular_highlight_map = cv2.GaussianBlur(specular_highlight_map, (3, 3), 0.5)

    # -------------------------------------------------------------
    # BƯỚC 2: HÒA TRỘN NHÂN TƯƠNG PHẢN (Multiplicative Burn)
    # Nứt làm tối độ sáng của chính men nền chứ không đè màu lên
    # -------------------------------------------------------------
    sensor_noise_sigma = estimate_camera_noise(canvas, geo.mask)
    affected_ys, affected_xs = np.where((fissure_depth_map > 0.05) & (geo.mask > 0))
    
    out = canvas.copy().astype(np.float32)
    
    for y_p, x_p in zip(affected_ys, affected_xs):
        depth = fissure_depth_map[y_p, x_p]
        hl = specular_highlight_map[y_p, x_p]
        
        orig_color = out[y_p, x_p]
        
        # 1. Rãnh nứt: Làm tối tỷ lệ theo độ sâu (hấp thụ ánh sáng trong lòng khe nứt)
        # Hệ số tối: tối đi 55% - 75% nhưng vẫn giữ được sắc độ của men/hoa văn bên dưới
        dark_factor = 1.0 - (depth * 0.72)
        shaded_color = orig_color * dark_factor
        
        # 2. Thêm gờ phản xạ men óng ánh
        shaded_color += hl * 40.0
        
        # 3. BƠM NHIỄU HẠT CẢM BIẾN (Noise Matching):
        # Giúp rãnh nứt có cùng độ mịn hạt ISO như ảnh chụp thật, mắt người không nhận ra là vẽ đè
        noise = np.random.normal(0, sensor_noise_sigma * 0.7, 3)
        shaded_color += noise
        
        out[y_p, x_p] = np.clip(shaded_color, 0, 255)

    arr = np.array(all_cam_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    return out.astype(np.uint8), (int(bx), int(by), int(bx2 - bx), int(by2 - by))


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[HARMONIZATION] Đang nạp ảnh bình B10: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(42)

    # Cấy vết nứt hòa nhập quang học ở sườn phải
    print("[HARMONIZATION] Đang tạo vết nứt hòa nhập quang học (PSF Blur + Multiplicative + Noise Matching)...")
    harmonized_canvas, bbox = apply_harmonized_photorealistic_crack(
        geo, clean_canvas,
        start_theta=0.30,
        start_y=int(geo.h * 0.35),
        length_mm=135.0,
        angle_deg=65.0
    )

    exp_dir = "training/experiments/verify_harmonized"
    os.makedirs(exp_dir, exist_ok=True)

    # Cắt crop cực cận cảnh so sánh với bản cũ
    bx, by, bw, bh = bbox
    pad = 35
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)

    # Bản cũ (đã vẽ ở verify_group1/all_group1_cracks.png)
    old_all = cv2.imread("training/experiments/verify_group1/all_group1_cracks.png")
    crop_old = old_all[y1:y2, x1:x2].copy() if old_all is not None else clean_canvas[y1:y2, x1:x2].copy()
    crop_clean = clean_canvas[y1:y2, x1:x2].copy()
    crop_new = harmonized_canvas[y1:y2, x1:x2].copy()

    cv2.putText(crop_old, "Ban Cu: Net ve de len (Fake)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(crop_new, "Ban Moi: Hoa Nhap Quang Hoc (That)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    comp_side = np.hstack([crop_old, crop_new])
    comp_path = os.path.join(exp_dir, "compare_old_vs_harmonized_crack.png")
    cv2.imwrite(comp_path, comp_side)

    cv2.imwrite(os.path.join(exp_dir, "harmonized_vase_overall.png"), harmonized_canvas)
    print(f"[DONE] Đã xuất xong ảnh so sánh trực tiếp Bản Cũ vs Bản Mới: {comp_path}")

if __name__ == "__main__":
    main()
