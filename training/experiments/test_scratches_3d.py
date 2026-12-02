"""
Thử nghiệm chuyên sâu: Triển khai 2 hàm khuyết tật xước gốm sứ chuẩn vật lý:
1. apply_surface_scuff: Xước to cọ xát diện rộng (Tán xạ mờ sương Milky Haze, mất bóng men, hoa văn mờ)
2. apply_deep_gouge: Xước sâu rạch thủng men (Rãnh chữ V, mép men vỡ vảy cá, gờ bắt sáng, cắt hoa văn)
Tách rời độc lập với lớp hình học Vase3DGeometry dùng chung.
"""

import os
import sys
import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

class Vase3DGeometry:
    """Bộ tái tạo hình học 3D mặt tròn xoay dùng chung (chạy 1 lần duy nhất)"""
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
        self.x_left = np.full(self.h, np.nan, dtype=np.float32)
        self.x_right = np.full(self.h, np.nan, dtype=np.float32)
        
        for y in range(self.h):
            row = np.where(self.mask[y] > 0)[0]
            if len(row) > 10:
                xl = float(row[0])
                xr = float(row[-1])
                r = (xr - xl) / 2.0
                c = (xl + xr) / 2.0
                if r > 5.0:
                    self.xc[y] = c
                    self.radius[y] = r
                    self.x_left[y] = xl
                    self.x_right[y] = xr
                    
        valid_y = np.where(~np.isnan(self.xc))[0]
        if len(valid_y) > 20:
            k = np.ones(11) / 11.0
            self.radius[valid_y] = np.convolve(self.radius[valid_y], k, mode='same')
            self.xc[valid_y] = np.convolve(self.xc[valid_y], k, mode='same')

    def surface_to_camera(self, theta: float, y: float):
        """Ánh xạ tọa độ mặt cong 3D (theta, y) ra tọa độ pixel camera kèm hệ số co ngắn cos(theta)"""
        iy = int(np.clip(y, 0, self.h - 1))
        r = self.radius[iy]
        c = self.xc[iy]
        if np.isnan(c) or r <= 0:
            return None, None, 0.0
        x = c + r * np.sin(theta)
        cos_th = np.cos(theta)
        return x, y, max(0.0, float(cos_th))


def apply_surface_scuff(geo: Vase3DGeometry, canvas: np.ndarray,
                        center_theta: float, center_y: int,
                        width_mm: float = 12.0, length_mm: float = 65.0,
                        angle_deg: float = 35.0, intensity: float = 0.45):
    """
    HÀM 1: VẾT XƯỚC TO CỌ XÁT DIỆN RỘNG (Surface Scuff & Abrasion)
    - Cơ chế: Cọ xát thùng carton/mạt cát làm xước vi mô bề mặt men ngoài cùng.
    - Hiệu ứng quang học:
      1. Mất độ bóng gương -> Tán xạ sương mờ trắng (Milky Haze).
      2. Chùm nhiều vết xước song song siêu mảnh chạy dọc theo hướng cọ xát.
      3. HOA VĂN BÊN DƯỚI KHÔNG BỊ ĐỨT, chỉ bị nhòe mờ đi.
      4. Tuyệt đối không có lòng rãnh đen hay bóng đổ hốc lún.
    """
    iy = int(np.clip(center_y, 0, geo.h - 1))
    r = geo.radius[iy]
    if r <= 10:
        return canvas, None
        
    xc_mid, yc_mid, cos_mid = geo.surface_to_camera(center_theta, center_y)
    if xc_mid is None or geo.mask[int(yc_mid), int(xc_mid)] == 0:
        return canvas, None
        
    rad = np.radians(angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    
    # Tạo layer mờ sương cục bộ
    haze_mask = np.zeros((geo.h, geo.w), dtype=np.float32)
    scratch_lines_mask = np.zeros((geo.h, geo.w), dtype=np.float32)
    
    # Số bước theo chiều dài và chiều rộng dải xước
    half_l = length_mm / 2.0
    half_w = width_mm / 2.0
    
    # 1. Tạo vệt mờ sương tổng thể (Milky Haze) hình dải bầu dục uốn theo mặt cong 3D
    num_samples_l = 40
    num_samples_w = 20
    all_cam_pts = []
    
    for dl in np.linspace(-half_l, half_l, num_samples_l):
        for dw in np.linspace(-half_w, half_w, num_samples_w):
            # Tọa độ tương đối theo hệ trục của vết xước
            # Tọa độ cung mặt cong (ds_theta, dy)
            ds_th = dl * sin_a - dw * cos_a
            dy = dl * cos_a + dw * sin_a
            
            cur_th = center_theta + (ds_th / r)
            cur_y = center_y + dy
            
            if abs(cur_th) < np.pi / 2.05:
                cam_x, cam_y, cos_th = geo.surface_to_camera(cur_th, cur_y)
                if cam_x is not None and 0 <= cam_x < geo.w and 0 <= cam_y < geo.h:
                    ix, iy = int(cam_x), int(cam_y)
                    if geo.mask[iy, ix] > 0:
                        # Hệ số mờ sương: đậm ở giữa dải, nhạt dần ra 2 biên (Gaussian-like)
                        norm_l = (dl / half_l)**2
                        norm_w = (dw / half_w)**2
                        w_factor = np.exp(-1.5 * norm_w - 0.8 * norm_l)
                        haze_mask[iy, ix] = max(haze_mask[iy, ix], float(w_factor))
                        all_cam_pts.append((ix, iy))
                        
    # Làm mượt lớp sương mờ
    haze_mask = cv2.GaussianBlur(haze_mask, (9, 9), 0)
    
    # 2. Sinh chùm các đường xước vi mô song song (Parallel micro-striations) bên trong dải mờ
    num_micro_scratches = int(width_mm * 1.8)
    for _ in range(num_micro_scratches):
        offset_w = np.random.uniform(-half_w * 0.9, half_w * 0.9)
        scratch_pts = []
        # Chiều dài đường xước con hơi so le ngẫu nhiên
        sub_l_start = np.random.uniform(-half_l * 0.95, -half_l * 0.3)
        sub_l_end = np.random.uniform(half_l * 0.3, half_l * 0.95)
        
        for dl in np.linspace(sub_l_start, sub_l_end, 30):
            ds_th = dl * sin_a - offset_w * cos_a
            dy = dl * cos_a + offset_w * sin_a
            cur_th = center_theta + (ds_th / r)
            cur_y = center_y + dy
            if abs(cur_th) < np.pi / 2.05:
                cam_x, cam_y, cos_th = geo.surface_to_camera(cur_th, cur_y)
                if cam_x is not None and 0 <= cam_x < geo.w and 0 <= cam_y < geo.h:
                    scratch_pts.append((int(cam_x), int(cam_y)))
                    
        if len(scratch_pts) > 2:
            for k in range(len(scratch_pts) - 1):
                p1, p2 = scratch_pts[k], scratch_pts[k+1]
                cv2.line(scratch_lines_mask, p1, p2, float(np.random.uniform(0.3, 0.7)), thickness=1, lineType=cv2.LINE_AA)

    # 3. Áp dụng hiệu ứng quang học men sứ:
    # Vệt sương mờ trắng: Tán xạ màu trắng đục nhẹ (245, 245, 245) đè lên men gốc
    # Hoa văn bên dưới bị giảm tương phản (nhòe mờ) nhưng KHÔNG MẤT NÉT
    affected = np.where((haze_mask > 0.05) & (geo.mask > 0))
    if len(affected[0]) == 0:
        return canvas, None
        
    white_haze_color = np.array([242, 242, 245], dtype=np.float32)
    
    for y_p, x_p in zip(affected[0], affected[1]):
        h_val = haze_mask[y_p, x_p] * intensity
        s_val = scratch_lines_mask[y_p, x_p] * 0.35
        total_alpha = np.clip(h_val + s_val, 0.0, 0.65)
        
        orig_px = canvas[y_p, x_p].astype(np.float32)
        # Giảm tương phản hoa văn nhẹ (mờ qua kính nhám)
        diffuse_px = orig_px * 0.85 + white_haze_color * 0.15
        blended = orig_px * (1.0 - total_alpha) + diffuse_px * total_alpha
        # Vệt xước sọc vi mô bắt sáng trắng mờ
        blended += s_val * 35.0
        
        canvas[y_p, x_p] = np.clip(blended, 0, 255).astype(np.uint8)

    arr_pts = np.array(all_cam_pts)
    bx, by = np.min(arr_pts, axis=0)
    bx2, by2 = np.max(arr_pts, axis=0)
    return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))


def apply_deep_gouge(geo: Vase3DGeometry, canvas: np.ndarray,
                     start_theta: float, start_y: int,
                     length_mm: float = 75.0, angle_deg: float = 50.0,
                     gouge_width_px: float = 2.2):
    """
    HÀM 2: VẾT XƯỚC SÂU RẠCH THỦNG MEN (Deep Gouge & Chisel Groove)
    - Cơ chế: Đinh sắt, dao nhọn tì đè mạnh rạch thủng lớp men vào xương gốm.
    - Hiệu ứng quang học:
      1. Rãnh chữ V sắc nhọn, hẹp ($1.5 - 2.5px$).
      2. CẮT ĐỨT DỨT KHOÁT HOA VĂN VẼ TAY BÊN DƯỚI.
      3. Đáy rãnh đổ bóng đen sâu (Ambient Occlusion do rãnh cơ học).
      4. Mép rãnh có men vỡ dăm vảy cá li ti (micro-chipping).
      5. Gờ men vỡ bắt sáng trắng chói sắc lẹm 1px ở sườn đối diện.
    """
    iy = int(np.clip(start_y, 0, geo.h - 1))
    r = geo.radius[iy]
    if r <= 10:
        return canvas, None
        
    rad = np.radians(angle_deg)
    curr_th = start_theta
    curr_y = float(start_y)
    
    pts = []
    step = 2.0
    rem_len = float(length_mm)
    
    while rem_len > 0:
        rem_len -= step
        iy = int(np.clip(curr_y, 0, geo.h - 1))
        r = geo.radius[iy]
        if r <= 10 or abs(curr_th) >= np.pi / 2.05:
            break
            
        # Đường rạch của vật cứng: Hướng đi dứt khoát, chỉ có độ rung cơ học rất nhỏ (jitter 0.15)
        d_th = (step * np.sin(rad) + np.random.uniform(-0.15, 0.15)) / r
        curr_th += d_th
        curr_y += step * np.cos(rad) + np.random.uniform(-0.15, 0.15)
        
        xc, yc, cos_th = geo.surface_to_camera(curr_th, curr_y)
        if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
            if geo.mask[int(yc), int(xc)] > 0:
                pts.append((int(xc), int(yc), cos_th))
                
    if len(pts) < 4:
        return canvas, None
        
    all_box_pts = []
    
    for i in range(len(pts) - 1):
        p1 = (pts[i][0], pts[i][1])
        p2 = (pts[i+1][0], pts[i+1][1])
        cos_th = pts[i][2]
        
        all_box_pts.extend([p1, p2])
        
        # Bề rộng rãnh co hẹp theo cos_th góc nghiêng
        w_curr = max(1, int(gouge_width_px * max(cos_th, 0.35)))
        
        # 1. Đáy rãnh chữ V tối sẫm (Dark Core Shadow):
        # Vật sắc cào thủng men làm đứt nét hoa văn, bóng hốc sâu màu nâu xám sẫm
        core_color = (25, 22, 20)
        cv2.line(canvas, p1, p2, core_color, thickness=w_curr, lineType=cv2.LINE_AA)
        
        # 2. Mép men vỡ vụn vảy cá (Micro-spalling):
        # Dọc theo mép rạch xuất hiện các đốm mẻ men li ti để lộ xương gốm đất nung
        if np.random.rand() < 0.35:
            # Lệch sang một bên đường rãnh 1-2px
            side = np.random.choice([-1, 1])
            dx_perp = int(-np.sin(rad) * side * 2.0)
            dy_perp = int(np.cos(rad) * side * 2.0)
            spall_pt = (p1[0] + dx_perp, p1[1] + dy_perp)
            if 0 <= spall_pt[0] < geo.w and 0 <= spall_pt[1] < geo.h:
                if geo.mask[spall_pt[1], spall_pt[0]] > 0:
                    # Màu cốt gốm nhám ngà
                    biscuit_c = (195, 185, 175)
                    cv2.circle(canvas, spall_pt, radius=1, color=biscuit_c, thickness=-1)
                    
        # 3. Gờ men vỡ bắt sáng sắc lẹm (Specular Lip Highlight - 1px):
        # Mép men thủy tinh hướng lên trên hứng ánh đèn rọi vào sẽ lóe sáng trắng
        hl_pt1 = (p1[0] + 1, p1[1] - 1)
        hl_pt2 = (p2[0] + 1, p2[1] - 1)
        if 0 <= hl_pt1[0] < geo.w and 0 <= hl_pt1[1] < geo.h:
            if geo.mask[hl_pt1[1], hl_pt1[0]] > 0:
                orig_c = canvas[hl_pt1[1], hl_pt1[0]].astype(np.float32)
                hl_c = np.clip(orig_c + (45.0 * cos_th), 0, 255).astype(np.uint8)
                canvas[hl_pt1[1], hl_pt1[0]] = hl_c

    arr = np.array(all_box_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[INIT] Nạp ảnh và khởi tạo mô hình 3D dùng chung: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    # 1. Canvas sạch gốc
    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    # 2. Canvas kiểm thử Vết xước to cọ xát (Scuff Haze)
    canvas_scuff = clean_canvas.copy()
    print("[TEST 1] Cấy Vết Xước To cọ xát (Scuff Haze) cắt ngang họa tiết chuồn chuồn...")
    # Tọa độ tại vùng bụng bình có hoa văn chuồn chuồn và cành cây
    canvas_scuff, bbox_scuff = apply_surface_scuff(
        geo, canvas_scuff,
        center_theta=-0.15, center_y=int(geo.h * 0.42),
        width_mm=16.0, length_mm=90.0, angle_deg=25.0, intensity=0.55
    )

    # 3. Canvas kiểm thử Vết xước sâu rạch thủng men (Deep Gouge)
    canvas_gouge = clean_canvas.copy()
    print("[TEST 2] Cấy Vết Xước Sâu rạch men (Deep Gouge) rạch xuyên qua nét vẽ cành cây...")
    canvas_gouge, bbox_gouge = apply_deep_gouge(
        geo, canvas_gouge,
        start_theta=0.10, start_y=int(geo.h * 0.30),
        length_mm=85.0, angle_deg=50.0, gouge_width_px=2.2
    )

    # 4. Canvas phối hợp cả 2 vết xước trên cùng một bình
    canvas_both = clean_canvas.copy()
    print("[TEST 3] Cấy cả 2 dạng xước trên cùng 1 bình hoàn chỉnh...")
    canvas_both, _ = apply_surface_scuff(geo, canvas_both, center_theta=-0.15, center_y=int(geo.h * 0.42), width_mm=16.0, length_mm=90.0, angle_deg=25.0, intensity=0.55)
    canvas_both, _ = apply_deep_gouge(geo, canvas_both, start_theta=0.10, start_y=int(geo.h * 0.30), length_mm=85.0, angle_deg=50.0, gouge_width_px=2.2)

    exp_dir = "training/experiments"
    os.makedirs(exp_dir, exist_ok=True)

    # Lưu các ảnh toàn cảnh
    cv2.imwrite(os.path.join(exp_dir, "scuff_only.png"), canvas_scuff)
    cv2.imwrite(os.path.join(exp_dir, "gouge_only.png"), canvas_gouge)
    cv2.imwrite(os.path.join(exp_dir, "both_scratches.png"), canvas_both)

    # Cắt crop zoom cận cảnh để so sánh độ chân thực
    # Crop 1: Zoom vết xước to mờ sương (vùng chuồn chuồn)
    y_s_min, y_s_max = int(geo.h * 0.32), int(geo.h * 0.54)
    x_s_min, x_s_max = int(geo.w * 0.15), int(geo.w * 0.65)
    crop_scuff_clean = clean_canvas[y_s_min:y_s_max, x_s_min:x_s_max]
    crop_scuff_damaged = canvas_scuff[y_s_min:y_s_max, x_s_min:x_s_max]
    cv2.putText(crop_scuff_clean, "Binh Chuan Goc", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(crop_scuff_damaged, "Xuoc To: Mo Suong (Haze)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    crop_scuff_comp = np.hstack([crop_scuff_clean, crop_scuff_damaged])
    cv2.imwrite(os.path.join(exp_dir, "crop_comparison_scuff.png"), crop_scuff_comp)

    # Crop 2: Zoom vết xước sâu rạch thủng men (cắt cành cây)
    y_g_min, y_g_max = int(geo.h * 0.26), int(geo.h * 0.48)
    x_g_min, x_g_max = int(geo.w * 0.40), int(geo.w * 0.88)
    crop_gouge_clean = clean_canvas[y_g_min:y_g_max, x_g_min:x_g_max]
    crop_gouge_damaged = canvas_gouge[y_g_min:y_g_max, x_g_min:x_g_max]
    cv2.putText(crop_gouge_clean, "Binh Chuan Goc", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(crop_gouge_damaged, "Xuoc Sau: Rach Men (Gouge)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    crop_gouge_comp = np.hstack([crop_gouge_clean, crop_gouge_damaged])
    cv2.imwrite(os.path.join(exp_dir, "crop_comparison_gouge.png"), crop_gouge_comp)

    # Ảnh dải ngang 3 bình so sánh
    scale = 650.0 / geo.h
    nw, nh = int(geo.w * scale), 650
    p1 = cv2.resize(clean_canvas, (nw, nh))
    p2 = cv2.resize(canvas_scuff, (nw, nh))
    p3 = cv2.resize(canvas_gouge, (nw, nh))
    cv2.putText(p1, "1. Binh Chuan Goc", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(p2, "2. Xuoc To (Mo Suong)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(p3, "3. Xuoc Sau (Rach Men)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    strip = np.hstack([p1, p2, p3])
    cv2.imwrite(os.path.join(exp_dir, "comparison_scratches_strip.png"), strip)

    print("[DONE] Đã xuất toàn bộ ảnh kiểm thử xước thành công!")
    print(f" - BBox Xước To: {bbox_scuff}")
    print(f" - BBox Xước Sâu: {bbox_gouge}")

if __name__ == "__main__":
    main()
