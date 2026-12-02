"""
Phiên bản V6: Vết Rạn Tóc Men Sứ Chuẩn Vật Lý Thủy Tinh (Glass Fracture Optical Model)
Khắc phục triệt để lỗi "nhìn vẫn hơi giả":
1. BỎ HOÀN TOÀN quầng mờ Gaussian 7x7 (nguyên nhân gây ra vệt đen đục như vẽ chì / vệt sâu róm rộng 10px).
2. TẠO CẶP TƯƠNG PHẢN KHÚC XẠ QUANG HỌC (Optical Relief Pair: Highlight + Shadow):
   - Mép đón sáng: Vệt khúc xạ men thủy tinh bắt sáng (+15..+25 RGB, rộng ~1px).
   - Đáy khe rãnh: Sợi chỉ tối mảnh nhẹ (-25..-40 RGB, rộng ~1px).
   -> Tổng bề rộng vết nứt chỉ 1.5 - 2.5 pixel, đúng chuẩn nứt men trong kính/thủy tinh!
3. QUỸ ĐẠO TINH THỂ GIÒN (Crystalline Facet Cleavage):
   - Không uốn lượn hình sin mềm mại kiểu sâu đo.
   - Từng đoạn đứt gãy ngắn (3 - 6px) gập góc nhọn sắc nét như tia sét / vết nứt kính cường lực.
   - BỎ 2 đường nứt song song vô lý (chỉ 1 đường nứt chính + 1 nhánh cụt ngắn 10px rẽ góc 45 độ rồi vuốt nhọn biến mất).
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
        
        row_indices = np.where(self.mask.any(axis=1))[0]
        vase_h_px = row_indices[-1] - row_indices[0] if len(row_indices) > 0 else self.h
        self.px_per_mm = float(vase_h_px) / 350.0 # ~2.62 px/mm
        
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


def generate_glass_cleavage_path(geo: Vase3DGeometry, start_th: float, start_y: float,
                                 length_mm: float = 38.0, base_angle_deg: float = 48.0):
    """
    Mô phỏng đường đứt gãy thủy tinh (Glass Cleavage):
    - Các đoạn thẳng ngắn 3-6px (facets) gập góc nhọn.
    - Duy nhất 1 nhánh chính uốn nhẹ theo lực căng mặt cong.
    - 1 nhánh con ngắn (micro-spur) chừng 10-14mm rẽ hẳn sang hướng khác rồi vuốt nhọn kết thúc.
    """
    # 1. Nhánh chính
    main_pts = []
    c_th = start_th
    c_y = float(start_y)
    cur_ang = base_angle_deg
    total_l_px = length_mm * geo.px_per_mm
    rem_l_px = total_l_px
    
    # Lưu điểm rẽ nhánh
    fork_point = None
    
    while rem_l_px > 0:
        facet_len = np.random.uniform(3.5, 6.5) # Độ dài mỗi đoạn gãy tinh thể
        rem_l_px -= facet_len
        
        iy = int(np.clip(c_y, 0, geo.h - 1))
        r = geo.radius[iy]
        if r <= 10 or abs(c_th) >= np.pi / 2.1:
            break
            
        # Gập góc tinh thể (kinks)
        jitter = np.random.choice([-18, -12, -6, 0, 6, 12, 18]) + np.random.uniform(-3, 3)
        cur_ang += jitter
        # Hồi quy nhẹ về góc cơ sở để không bị xoắn vòng
        cur_ang = cur_ang * 0.85 + base_angle_deg * 0.15
        
        rad = np.radians(cur_ang)
        d_th = (facet_len * np.sin(rad)) / r
        c_th += d_th
        c_y += facet_len * np.cos(rad)
        
        xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
        if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
            if geo.mask[int(yc), int(xc)] > 0:
                prog = 1.0 - (rem_l_px / max(1.0, total_l_px))
                main_pts.append((float(xc), float(yc), float(cos_th), float(prog), True))
                
                # Lưu vị trí 45% quãng đường để tạo 1 nhánh con ngắn
                if fork_point is None and 0.40 < prog < 0.50:
                    fork_point = (c_th, c_y, cur_ang + np.random.choice([-42, 45]))
                    
    # 2. Nhánh con ngắn (micro-spur)
    spur_pts = []
    if fork_point is not None:
        s_th, s_y, s_ang = fork_point
        spur_rem_l = np.random.uniform(8.0, 14.0) * geo.px_per_mm
        tot_spur_l = spur_rem_l
        
        while spur_rem_l > 0:
            facet_len = np.random.uniform(3.0, 5.5)
            spur_rem_l -= facet_len
            iy = int(np.clip(s_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(s_th) >= np.pi / 2.1:
                break
                
            s_ang += np.random.uniform(-10, 10)
            rad = np.radians(s_ang)
            s_th += (facet_len * np.sin(rad)) / r
            s_y += facet_len * np.cos(rad)
            
            xc, yc, cos_th = geo.surface_to_camera(s_th, s_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    prog = 1.0 - (spur_rem_l / max(1.0, tot_spur_l))
                    spur_pts.append((float(xc), float(yc), float(cos_th), float(prog), False))

    segments = []
    if len(main_pts) > 3:
        segments.append(main_pts)
    if len(spur_pts) > 3:
        segments.append(spur_pts)
    return segments


def apply_optical_hairline_v6(geo: Vase3DGeometry, canvas: np.ndarray,
                              start_theta: float = 0.22, start_y: int = 330,
                              length_mm: float = 40.0, angle_deg: float = 52.0):
    """
    Thuật toán V6: Mô hình Cặp Khúc Xạ Thủy Tinh (Optical Relief Pair)
    - Chiều rộng tổng: CHỈ 1.5 - 2.5 PIXEL (chuẩn nứt sợi tóc).
    - Mép đón sáng: Tăng sáng nhẹ (+16..+24 RGB) do phản xạ toàn phần trong men.
    - Mép rãnh tối: Giảm sáng nhẹ (-24..-38 RGB) do khe hở che khuất ánh sáng.
    - Tuyệt đối không dùng blur to bản gây vệt mờ đục!
    """
    segments = generate_glass_cleavage_path(geo, start_theta, float(start_y), length_mm, angle_deg)
    if not segments:
        return canvas, None
        
    out = canvas.copy().astype(np.float32)
    all_pts = []
    
    # Chiếu ánh sáng: Giả định nguồn sáng chính từ bên trái trên chiếu xuống
    # (hướng ánh sáng ~ (-0.6, -0.8))
    light_dir = np.array([-0.6, -0.8], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    
    for pts in segments:
        for i in range(len(pts) - 1):
            p1 = np.array([pts[i][0], pts[i][1]], dtype=np.float32)
            p2 = np.array([pts[i+1][0], pts[i+1][1]], dtype=np.float32)
            cos_th = pts[i][2]
            prog = pts[i][3]
            is_main = pts[i][4]
            
            all_pts.append((int(p1[0]), int(p1[1])))
            all_pts.append((int(p2[0]), int(p2[1])))
            
            # Fade 2 đầu theo hình parabol:
            fade = np.sin(prog * np.pi)
            if not is_main:
                fade *= (1.0 - prog) # Nhánh con vuốt nhọn triệt để
                
            seg_vec = p2 - p1
            seg_len = np.linalg.norm(seg_vec)
            if seg_len < 0.5:
                continue
                
            tangent = seg_vec / seg_len
            normal = np.array([-tangent[1], tangent[0]], dtype=np.float32) # Pháp tuyến vuông góc
            
            # Xác định sườn nào đón sáng (dot product với light_dir)
            if np.dot(normal, light_dir) < 0:
                normal = -normal # normal hướng về nguồn sáng
                
            # Duyệt từng bước vi mô 0.5 pixel dọc theo đoạn nứt
            n_micro = max(2, int(seg_len / 0.5))
            for step_i in range(n_micro):
                alpha_step = step_i / float(n_micro)
                center_pt = p1 + tangent * (seg_len * alpha_step)
                
                # Điểm trên sườn đón sáng (Highlight glint: cách tâm 0.6 pixel)
                hl_pt = center_pt + normal * 0.65
                # Điểm trên sườn khuất sáng (Shadow slit: cách tâm 0.5 pixel về phía ngược lại)
                sh_pt = center_pt - normal * 0.55
                
                # Cường độ: Rất nhẹ và tinh tế
                # Highlight: +18..+24 RGB
                hl_strength = float(22.0 * fade * max(0.3, cos_th))
                # Shadow: -28..-38 RGB (chỉ giảm khoảng 15% độ sáng men trắng, không bao giờ đen!)
                sh_factor = float(1.0 - (0.16 * fade * max(0.4, cos_th)))
                
                # Vẽ Highlight (Bắt sáng men thủy tinh) bằng phép cộng bilinear sub-pixel
                hx, hy = int(round(hl_pt[0])), int(round(hl_pt[1]))
                if 0 <= hx < geo.w and 0 <= hy < geo.h and geo.mask[hy, hx] > 0:
                    out[hy, hx] = np.clip(out[hy, hx] + hl_strength, 0, 255)
                    
                # Vẽ Shadow (Rãnh nứt vi mô) bằng phép nhân giảm sáng nhẹ
                sx, sy = int(round(sh_pt[0])), int(round(sh_pt[1]))
                if 0 <= sx < geo.w and 0 <= sy < geo.h and geo.mask[sy, sx] > 0:
                    out[sy, sx] = np.clip(out[sy, sx] * sh_factor, 0, 255)

    # Khớp độ mịn hạt ống kính máy ảnh (Chỉ mờ siêu nhẹ 0.45px để hòa vào texture gốc)
    diff_mask = (np.abs(out - canvas.astype(np.float32)).sum(axis=-1) > 1.0).astype(np.uint8)
    diff_dilated = cv2.dilate(diff_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    
    # Chỉ làm mềm nhẹ 3x3 ở đúng vùng có vết nứt
    blurred_zone = cv2.GaussianBlur(out, (3, 3), 0.45)
    out[diff_dilated > 0] = blurred_zone[diff_dilated > 0]

    arr = np.array(all_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    bbox = (int(bx), int(by), int(bx2 - bx), int(by2 - by))
    
    return out.astype(np.uint8), bbox


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[V6 OPTICAL] Nạp bình B10: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(42)

    print("[V6 OPTICAL] Đang cấy vết rạn tóc men V6 (Mô hình Cặp Khúc Xạ Thủy Tinh: Highlight + Shadow, rộng 1.5px)...")
    canvas_v6, bbox = apply_optical_hairline_v6(
        geo, clean_canvas,
        start_theta=0.20,
        start_y=int(geo.h * 0.35),
        length_mm=38.0,
        angle_deg=50.0
    )

    exp_dir = "training/experiments/verify_v6"
    os.makedirs(exp_dir, exist_ok=True)

    bx, by, bw, bh = bbox
    print(f"[V6 OPTICAL] Bounding box vết rạn: x={bx}, y={by}, w={bw}, h={bh}")
    
    pad = 25
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)

    crop_clean = clean_canvas[y1:y2, x1:x2].copy()
    crop_v6 = canvas_v6[y1:y2, x1:x2].copy()

    # Nạp bản V5 cũ để so sánh trực tiếp
    v5_overall = cv2.imread("training/experiments/verify_v5/vase_v5_overall.png")
    crop_v5_old = v5_overall[y1:y2, x1:x2].copy() if v5_overall is not None else crop_clean.copy()

    # Tạo bảng đối chiếu:
    # 1. Bản V5 (Vết đen đục rộng 10px, bị chê giả)
    # 2. Bản Mới V6 (Tỉ lệ 1:1 - Cặp khúc xạ quang học men thủy tinh chỉ 1.5px)
    # 3. Phóng đại 3X của V6 (Soi rõ viền bắt sáng + khe rãnh vi mô trong suốt)

    cv2.putText(crop_v5_old, "Ban V5 (Vet duc 10px - Fake)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(crop_v6, "Ban Mới V6 (Thuy tinh 1.5px)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 0), 1, cv2.LINE_AA)

    comp_1x = np.hstack([crop_v5_old, crop_v6])
    
    h_c, w_c = crop_v6.shape[:2]
    crop_3x = cv2.resize(crop_v6, (w_c * 3, h_c * 3), interpolation=cv2.INTER_CUBIC)
    cv2.putText(crop_3x, "Phong Dai 3X: Cap Khuc Xa (Vien Sang + Khe Nhe) Rong 1.5px", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

    comp_1x_res = cv2.resize(comp_1x, (crop_3x.shape[1], int(crop_3x.shape[1] * comp_1x.shape[0] / comp_1x.shape[1])))
    final_panel = np.vstack([comp_1x_res, crop_3x])

    crop_path = os.path.join(exp_dir, "crop_v6_glass_hairline.png")
    cv2.imwrite(crop_path, final_panel)
    cv2.imwrite(os.path.join(exp_dir, "vase_v6_overall.png"), canvas_v6)
    print(f"[DONE] Đã xuất xong ảnh kiểm chứng V6 tại: {crop_path}")

if __name__ == "__main__":
    main()
