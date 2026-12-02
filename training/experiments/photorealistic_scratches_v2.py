"""
Nâng cấp thuật toán Vết Xước To (Cọ xát) và Vết Xước Sâu (Rãnh lõm bóng tối):
Đúng bản chất cảm nhận của mắt người và vật lý quang học:
1. apply_surface_scuff_v2: Mắt người thấy rõ chùm vệt cào xước ma sát song song (có độ tương phản thực), hoa văn bên dưới mờ nhưng không mất.
2. apply_deep_gouge_v2:
   - Có vùng xước phụ cào quẹt kèm theo xung quanh.
   - Lộ chính xác màu chất liệu xương gốm đất nung của bình.
   - Màu đen ở đáy rãnh là BÓNG TỐI VẬT LÝ (Ambient Occlusion gradient) theo hướng sáng, không vẽ mực đen.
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
        self.x_left = np.full(self.h, np.nan, dtype=np.float32)
        self.x_right = np.full(self.h, np.nan, dtype=np.float32)
        
        for y in range(self.h):
            row = np.where(self.mask[y] > 0)[0]
            if len(row) > 10:
                xl, xr = float(row[0]), float(row[-1])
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
        iy = int(np.clip(y, 0, self.h - 1))
        r = self.radius[iy]
        c = self.xc[iy]
        if np.isnan(c) or r <= 0:
            return None, None, 0.0
        x = c + r * np.sin(theta)
        cos_th = np.cos(theta)
        return x, y, max(0.0, float(cos_th))


def apply_surface_scuff_v2(geo: Vase3DGeometry, canvas: np.ndarray,
                           center_theta: float, center_y: int,
                           width_mm: float = 18.0, length_mm: float = 85.0,
                           angle_deg: float = 30.0):
    """
    VẾT CỌ XÁT BỀ MẶT DIỆN RỘNG (MẮT NGƯỜI NHẬN BIẾT RÕ RÀNG):
    - Chùm 35-50 vệt cào xước song song có độ dài ngắn so le.
    - Các vệt xước có màu xám bụi ma sát (RGB 150-185) do mạt cát/carton cọ vào, xen kẽ vệt phản xạ sáng (RGB 250).
    - Mảng men bị chà nhám làm mờ hoa văn bên dưới nhưng vẫn giữ nguyên đường nét gốc.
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
    
    half_l = length_mm / 2.0
    half_w = width_mm / 2.0
    
    all_cam_pts = []
    
    # 1. Tạo chùm 45 vệt xước cào ma sát song song
    num_striations = int(width_mm * 2.8)
    for i in range(num_striations):
        # Vị trí ngang dải xước (phân phối tự nhiên, dày ở giữa dải)
        offset_w = np.random.normal(0, half_w * 0.45)
        offset_w = np.clip(offset_w, -half_w, half_w)
        
        # Độ dài vệt xước con so le ngẫu nhiên
        l_start = np.random.uniform(-half_l * 0.95, -half_l * 0.2)
        l_end = np.random.uniform(half_l * 0.2, half_l * 0.95)
        
        pts = []
        for dl in np.linspace(l_start, l_end, 35):
            # Tọa độ mặt cong
            ds_th = dl * sin_a - offset_w * cos_a
            dy = dl * cos_a + offset_w * sin_a
            
            cur_th = center_theta + (ds_th / r)
            cur_y = center_y + dy
            
            if abs(cur_th) < np.pi / 2.05:
                cx, cy, cos_th = geo.surface_to_camera(cur_th, cur_y)
                if cx is not None and 0 <= cx < geo.w and 0 <= cy < geo.h:
                    if geo.mask[int(cy), int(cx)] > 0:
                        pts.append((int(cx), int(cy)))
                        all_cam_pts.append((int(cx), int(cy)))
                        
        if len(pts) > 2:
            # Độ đậm của từng sợi xước ma sát: xen kẽ sợi xám bụi (do ma sát mài mòn) và sợi bắt sáng
            is_dark_scratch = (np.random.rand() < 0.65)
            alpha_scratch = np.random.uniform(0.35, 0.70)
            
            for k in range(len(pts) - 1):
                p1, p2 = pts[k], pts[k+1]
                # Lấy màu gốc tại điểm vẽ
                orig = canvas[p1[1], p1[0]].astype(np.float32)
                
                if is_dark_scratch:
                    # Màu xám ma sát (bụi carton/cát cọ vào men)
                    scratch_c = np.clip(orig * 0.70 - np.array([20, 20, 15]), 90, 210)
                else:
                    # Sợi men xước bắt sáng
                    scratch_c = np.clip(orig + 35.0, 0, 255)
                    
                blended = (orig * (1.0 - alpha_scratch) + scratch_c * alpha_scratch).astype(np.uint8)
                cv2.line(canvas, p1, p2, tuple(int(c) for c in blended), thickness=1, lineType=cv2.LINE_AA)

    # 2. Tạo một quầng tán xạ mờ nhám (Matte scuff patch) bao trùm dải xước
    # Làm mờ hoa văn nhẹ (như nhìn qua kính xước nhám)
    if len(all_cam_pts) > 10:
        arr = np.array(all_cam_pts)
        bx, by = np.min(arr, axis=0)
        bx2, by2 = np.max(arr, axis=0)
        
        # Mờ nhẹ cục bộ
        roi = canvas[by:by2, bx:bx2].copy()
        blurred_roi = cv2.GaussianBlur(roi, (5, 5), 0)
        # Pha nhẹ 25% làm nhòe men mà hoa văn vẫn rõ
        canvas[by:by2, bx:bx2] = (roi.astype(np.float32) * 0.75 + blurred_roi.astype(np.float32) * 0.25).astype(np.uint8)
        return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))

    return canvas, None


def apply_deep_gouge_v2(geo: Vase3DGeometry, canvas: np.ndarray,
                        start_theta: float, start_y: int,
                        length_mm: float = 80.0, angle_deg: float = 48.0,
                        gouge_core_width: float = 2.0):
    """
    VẾT XƯỚC SÂU ĐÚNG BẢN CHẤT VẬT LÝ VÀ BÓNG TỐI:
    1. VÙNG XƯỚC PHỤ XUNG QUANH: Có các vệt xước cào quẹt kèm theo dọc hai bên rãnh.
    2. CHẤT LIỆU XƯƠNG GỐM CỦA BÌNH: Lộ lớp cốt đất nung nhám mờ màu trắng ngà (#E6E0D4) dọc mép vỡ.
    3. ĐÁY RÃNH LÀ BÓNG TỐI (SHADOW / AMBIENT OCCLUSION):
       - Ánh sáng chiếu từ trên xuống -> Vách trên rãnh đổ bóng tối dần xuống đáy (Gradient chuyển mượt).
       - Tuyệt đối không vẽ một nét mực đen phẳng.
       - Vách đối diện hứng sáng có gờ phản xạ men óng ánh.
    """
    iy = int(np.clip(start_y, 0, geo.h - 1))
    r = geo.radius[iy]
    if r <= 10:
        return canvas, None
        
    rad = np.radians(angle_deg)
    curr_th = start_theta
    curr_y = float(start_y)
    
    # Hướng vector ánh sáng (chiếu xiên từ trên-trái xuống)
    light_vec = np.array([0.4, 0.8], dtype=np.float32)
    light_vec /= np.linalg.norm(light_vec)
    
    pts = []
    step = 2.0
    rem_len = float(length_mm)
    
    while rem_len > 0:
        rem_len -= step
        iy = int(np.clip(curr_y, 0, geo.h - 1))
        r = geo.radius[iy]
        if r <= 10 or abs(curr_th) >= np.pi / 2.05:
            break
            
        d_th = (step * np.sin(rad) + np.random.uniform(-0.12, 0.12)) / r
        curr_th += d_th
        curr_y += step * np.cos(rad) + np.random.uniform(-0.12, 0.12)
        
        xc, yc, cos_th = geo.surface_to_camera(curr_th, curr_y)
        if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
            if geo.mask[int(yc), int(xc)] > 0:
                pts.append((int(xc), int(yc), cos_th))
                
    if len(pts) < 4:
        return canvas, None
        
    all_box_pts = []
    
    # -------------------------------------------------------------
    # BƯỚC 1: TẠO VÙNG XƯỚC PHỤ XUNG QUANH (COLLATERAL SCUFFING)
    # Khi vật nhọn cào rạch mạnh, hai bên mép luôn bị trầy xước kèm theo
    # -------------------------------------------------------------
    for i in range(len(pts) - 1):
        p1, p2 = pts[i][:2], pts[i+1][:2]
        all_box_pts.extend([p1, p2])
        # Sinh các vệt xước nông nhỏ kèm theo lệch 2 bên rãnh 2-6px
        if np.random.rand() < 0.45:
            side = np.random.choice([-1, 1])
            dist = np.random.uniform(2.0, 6.0) * side
            # Vector vuông góc với hướng rạch
            nx = -np.sin(rad) * dist
            ny = np.cos(rad) * dist
            sp1 = (int(p1[0] + nx), int(p1[1] + ny))
            sp2 = (int(p2[0] + nx + np.random.uniform(-1, 1)), int(p2[1] + ny + np.random.uniform(-1, 1)))
            if 0 <= sp1[0] < geo.w and 0 <= sp1[1] < geo.h and geo.mask[sp1[1], sp1[0]] > 0:
                orig_sp = canvas[sp1[1], sp1[0]].astype(np.float32)
                # Vệt xước nông màu nhạt hơn men
                sc_c = np.clip(orig_sp * 0.78 + np.array([25, 25, 25]), 0, 255).astype(np.uint8)
                cv2.line(canvas, sp1, sp2, tuple(int(c) for c in sc_c), thickness=1, lineType=cv2.LINE_AA)

    # -------------------------------------------------------------
    # BƯỚC 2: CHẤT LIỆU XƯƠNG GỐM LỘ RA Ở MÉP RÃNH (CERAMIC BISCUIT CORE)
    # Lớp men bị vỡ vụn bộc lộ màu đất sét nung ngà nhám của chính bình B10
    # -------------------------------------------------------------
    # Lấy mẫu màu men chuẩn xung quanh bình để pha màu xương gốm đồng điệu
    sample_colors = []
    for p in pts[::3]:
        sample_colors.append(canvas[p[1], p[0]])
    median_c = np.median(sample_colors, axis=0) if len(sample_colors) > 0 else np.array([235, 235, 235])
    # Cốt đất sét Bát Tràng: Màu ngà ngả xám nhạt (#E6E0D4), độ phản xạ thấp hơn men bóng
    biscuit_color = np.clip(median_c * 0.86 - np.array([8, 6, 4]), 160, 225).astype(np.float32)

    # Vẽ dải xương gốm lộ ra (bề rộng 3-4px)
    for i in range(len(pts) - 1):
        p1, p2 = pts[i][:2], pts[i+1][:2]
        # Thêm hạt nhám vi mô của đất nung (grain noise)
        noise_biscuit = np.clip(biscuit_color + np.random.normal(0, 4, 3), 0, 255).astype(np.uint8)
        # Nét xương gốm bề ngang 3px cắt đứt hoàn toàn hoa văn
        cv2.line(canvas, p1, p2, tuple(int(c) for c in noise_biscuit), thickness=3, lineType=cv2.LINE_AA)

    # -------------------------------------------------------------
    # BƯỚC 3: ĐÁY RÃNH CHỮ V LÀ BÓNG TỐI VẬT LÝ (AMBIENT OCCLUSION GRADIENT)
    # Tuyệt đối không vẽ màu đen kịt. Đáy rãnh tối là do ánh sáng bị che khuất!
    # -------------------------------------------------------------
    for i in range(len(pts) - 1):
        p1, p2 = pts[i][:2], pts[i+1][:2]
        cos_th = pts[i][2]
        
        # Hướng pháp tuyến rãnh (vuông góc với đường rạch)
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        len_seg = np.hypot(dx, dy) + 1e-5
        # Vector vuông góc chỉ về phía vách bị che khuất ánh sáng
        norm_perp = np.array([-dy / len_seg, dx / len_seg], dtype=np.float32)
        
        # Góc giữa vách rãnh và hướng chiếu sáng -> Xác định vách nào đổ bóng
        shadow_intensity = np.clip(np.dot(norm_perp, light_vec), -1.0, 1.0)
        
        # Tọa độ đáy rãnh chữ V (nằm đúng chính giữa rãnh)
        # Màu tối ở đáy rãnh: Là bóng tối sâu của cốt gốm (độ tối 70-80% so với màu xương gốm)
        dark_shadow_c = (biscuit_color * np.clip(0.20 + 0.15 * (1.0 - cos_th), 0.15, 0.40)).astype(np.uint8)
        
        # Vẽ khe bóng tối siêu mảnh (1-1.5px) ở đáy rãnh
        cv2.line(canvas, p1, p2, tuple(int(c) for c in dark_shadow_c), thickness=1, lineType=cv2.LINE_AA)
        
        # -------------------------------------------------------------
        # BƯỚC 4: GỜ MEN VỠ BẮT SÁNG MEN THỦY TINH (1PX HIGHLIGHT)
        # Mép men bên hứng sáng có gờ phản xạ sắc lẹm
        # -------------------------------------------------------------
        hl_dir = 1.0 if shadow_intensity > 0 else -1.0
        hl_x = int(p1[0] + norm_perp[0] * hl_dir * 1.5)
        hl_y = int(p1[1] + norm_perp[1] * hl_dir * 1.5)
        if 0 <= hl_x < geo.w and 0 <= hl_y < geo.h and geo.mask[hl_y, hl_x] > 0:
            orig_hl = canvas[hl_y, hl_x].astype(np.float32)
            # Ánh sáng men thủy tinh phản xạ trắng chói
            bright_c = np.clip(orig_hl + (40.0 * cos_th), 0, 255).astype(np.uint8)
            canvas[hl_y, hl_x] = bright_c

    arr = np.array(all_box_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[V2] Đang nạp ảnh và khởi tạo mô hình 3D: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(1234)

    # 1. Cấy Vết Xước To cọ xát V2 (Mắt người thấy rõ chùm vệt cào xước ma sát)
    canvas_scuff = clean_canvas.copy()
    print("[V2 - TEST 1] Cấy Vết Cọ Xát diện rộng (thấy rõ chùm xước ma sát)...")
    canvas_scuff, bbox_scuff = apply_surface_scuff_v2(
        geo, canvas_scuff,
        center_theta=-0.15, center_y=int(geo.h * 0.42),
        width_mm=22.0, length_mm=95.0, angle_deg=28.0
    )

    # 2. Cấy Vết Xước Sâu V2 (Có xước phụ, lộ chất liệu xương gốm, đáy là bóng tối)
    canvas_gouge = clean_canvas.copy()
    print("[V2 - TEST 2] Cấy Vết Xước Sâu rãnh bóng tối & lộ chất liệu gốm...")
    canvas_gouge, bbox_gouge = apply_deep_gouge_v2(
        geo, canvas_gouge,
        start_theta=0.10, start_y=int(geo.h * 0.30),
        length_mm=85.0, angle_deg=50.0, gouge_core_width=2.0
    )

    # 3. Kết hợp cả 2 vết xước trên 1 bình
    canvas_both = clean_canvas.copy()
    print("[V2 - TEST 3] Kết hợp cả 2 dạng xước trên cùng 1 bình hoàn chỉnh...")
    canvas_both, _ = apply_surface_scuff_v2(geo, canvas_both, center_theta=-0.15, center_y=int(geo.h * 0.42), width_mm=22.0, length_mm=95.0, angle_deg=28.0)
    canvas_both, _ = apply_deep_gouge_v2(geo, canvas_both, start_theta=0.10, start_y=int(geo.h * 0.30), length_mm=85.0, angle_deg=50.0, gouge_core_width=2.0)

    exp_dir = "training/experiments"
    os.makedirs(exp_dir, exist_ok=True)

    cv2.imwrite(os.path.join(exp_dir, "v2_scuff_only.png"), canvas_scuff)
    cv2.imwrite(os.path.join(exp_dir, "v2_gouge_only.png"), canvas_gouge)
    cv2.imwrite(os.path.join(exp_dir, "v2_both_scratches.png"), canvas_both)

    # Cắt crop zoom cận cảnh để kiểm tra mắt người
    # Crop 1: Zoom cận cảnh Vết cọ xát ma sát
    y_s_min, y_s_max = int(geo.h * 0.30), int(geo.h * 0.55)
    x_s_min, x_s_max = int(geo.w * 0.12), int(geo.w * 0.68)
    crop_scuff_clean = clean_canvas[y_s_min:y_s_max, x_s_min:x_s_max]
    crop_scuff_damaged = canvas_scuff[y_s_min:y_s_max, x_s_min:x_s_max]
    cv2.putText(crop_scuff_clean, "Binh Chuan Goc", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(crop_scuff_damaged, "Co Xat Ma Sat (Mat nguoi thay ro)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    crop_scuff_comp = np.hstack([crop_scuff_clean, crop_scuff_damaged])
    cv2.imwrite(os.path.join(exp_dir, "v2_crop_comparison_scuff.png"), crop_scuff_comp)

    # Crop 2: Zoom cận cảnh Vết xước sâu (xung quanh xước, lộ xương gốm, đáy bóng tối)
    y_g_min, y_g_max = int(geo.h * 0.25), int(geo.h * 0.48)
    x_g_min, x_g_max = int(geo.w * 0.38), int(geo.w * 0.88)
    crop_gouge_clean = clean_canvas[y_g_min:y_g_max, x_g_min:x_g_max]
    crop_gouge_damaged = canvas_gouge[y_g_min:y_g_max, x_g_min:x_g_max]
    cv2.putText(crop_gouge_clean, "Binh Chuan Goc", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(crop_gouge_damaged, "Xuoc Sau: Lo Chat Lieu & Bong Toi", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    crop_gouge_comp = np.hstack([crop_gouge_clean, crop_gouge_damaged])
    cv2.imwrite(os.path.join(exp_dir, "v2_crop_comparison_gouge.png"), crop_gouge_comp)

    # Dải ngang 3 bình
    scale = 650.0 / geo.h
    nw, nh = int(geo.w * scale), 650
    p1 = cv2.resize(clean_canvas, (nw, nh))
    p2 = cv2.resize(canvas_scuff, (nw, nh))
    p3 = cv2.resize(canvas_gouge, (nw, nh))
    cv2.putText(p1, "1. Binh Chuan Goc", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(p2, "2. Co Xat Ma Sat V2", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(p3, "3. Xuoc Sau V2", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    strip = np.hstack([p1, p2, p3])
    cv2.imwrite(os.path.join(exp_dir, "v2_comparison_scratches_strip.png"), strip)

    print("[DONE] Đã xuất xong bộ ảnh V2 chân thực!")

if __name__ == "__main__":
    main()
