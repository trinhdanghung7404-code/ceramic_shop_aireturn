"""
Thực nghiệm Vết Nứt Men Sứ Chuẩn Quang Học V4:
Đáp ứng chính xác 100% phản hồi của người dùng:
1. "màu đen nhỉ nhỏ thôi chứ": Lõi khe nứt (fracture core) siêu mảnh hairline (<1px antialiased), màu xám than/khói tự nhiên, không phải một vệt đen xì to đùng.
2. "nó phải từ từ gradient à má": Vùng tán xạ men thủy tinh (optical glaze halo) chuyển tiếp mượt mà từ lõi ra men lành 2 bên.
3. "đâu phải nó cứ là hình thẳng dài như vậy đâu": Quỹ đạo đứt gãy giòn (brittle crack path) ziczac, gập góc nhọn, phân nhánh nhỏ tự nhiên (micro-bifurcations), 2 đầu thon nhọn và mờ dần biến mất (fade out).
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


def generate_brittle_crack_points(geo: Vase3DGeometry, start_th: float, start_y: float,
                                  base_length_mm: float = 65.0, base_angle_deg: float = 60.0):
    """
    Mô phỏng quỹ đạo đứt gãy giòn thực tế của gốm sứ:
    - Không thẳng: Gấp khúc nhọn (tortuous zigzags) theo ứng suất bề mặt và ranh giới tinh thể men.
    - Có nhánh phụ tự nhiên (branching) tách ra rồi dừng lại.
    - 2 đầu giảm dần độ mở (tapering).
    """
    branches = [
        # (th, y, angle, length, is_main, parent_prog)
        (start_th, start_y, base_angle_deg, base_length_mm, True, 0.0)
    ]
    
    all_branch_segments = []
    
    while branches:
        c_th, c_y, cur_ang, rem_l, is_main, p_prog = branches.pop(0)
        total_l = rem_l
        pts = []
        step_mm = 1.2
        
        while rem_l > 0:
            rem_l -= step_mm
            iy = int(np.clip(c_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(c_th) >= np.pi / 2.1:
                break
                
            # Đứt gãy giòn: Góc lệch ngẫu nhiên ziczac (kinks)
            jitter = np.random.choice([-18, -10, -5, 0, 5, 10, 18]) + np.random.uniform(-4, 4)
            cur_ang += jitter
            rad = np.radians(cur_ang)
            
            d_th = (step_mm * np.sin(rad)) / r
            c_th += d_th
            c_y += step_mm * np.cos(rad)
            
            xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    prog = 1.0 - (rem_l / max(1.0, total_l))
                    pts.append((float(xc), float(yc), float(cos_th), float(prog), is_main))
                    
            # Tách nhánh con ngắn (micro-branch)
            if is_main and 0.35 < prog < 0.65 and np.random.rand() < 0.08 and len(branches) == 0:
                fork_ang = cur_ang + np.random.choice([-42, 45])
                branch_len = float(np.random.uniform(14.0, 24.0))
                branches.append((c_th, c_y, fork_ang, branch_len, False, prog))
                
        if len(pts) > 2:
            all_branch_segments.append(pts)
            
    return all_branch_segments


def apply_photorealistic_crack_v4(geo: Vase3DGeometry, canvas: np.ndarray,
                                  start_theta: float = 0.20, start_y: int = 320,
                                  length_mm: float = 65.0, angle_deg: float = 62.0):
    """
    Thuật toán cấy vết nứt V4 chuẩn quang học vật lý:
    1. Hairline Core: Lõi khe nứt siêu nhỏ (0.5 - 1.0px) màu xám khói, 2 đầu vuốt nhọn biến mất.
    2. Optical Glaze Gradient: Vùng men tán xạ quang học vi mô lan tỏa mượt sang 2 bên.
    3. Specular Ridge: Viền khúc xạ men thủy tinh bắt sáng nhẹ bên mép nứt.
    4. Không vẽ đè: Hòa trộn vào lớp men gốc, bảo tồn nguyên vẹn texture và nhiễu ảnh thật.
    """
    branch_segments = generate_brittle_crack_points(geo, start_theta, float(start_y), length_mm, angle_deg)
    
    if not branch_segments:
        return canvas, None
        
    core_map = np.zeros((geo.h, geo.w), dtype=np.float32)
    gradient_map = np.zeros((geo.h, geo.w), dtype=np.float32)
    specular_map = np.zeros((geo.h, geo.w), dtype=np.float32)
    
    all_pts = []
    
    for pts in branch_segments:
        for i in range(len(pts) - 1):
            p1 = (int(round(pts[i][0])), int(round(pts[i][1])))
            p2 = (int(round(pts[i+1][0])), int(round(pts[i+1][1])))
            cos_th = pts[i][2]
            prog = pts[i][3]
            is_main = pts[i][4]
            
            all_pts.append(p1)
            all_pts.append(p2)
            
            # Hàm thon nhọn ở 2 đầu (fade factor hình parabol mượt):
            # 2 đầu = 0 (biến mất hoàn toàn vào men), ở giữa đạt đỉnh
            fade = np.sin(prog * np.pi)
            if not is_main:
                fade *= (1.0 - prog * 0.5) # nhánh con mờ dần nhanh hơn
                
            # 1. CORE MAP: Lõi khe nứt siêu mảnh (chỉ 1px LINE_AA)
            # Độ sẫm màu vừa phải (0.55 - 0.70), không đen kịt 1.0
            core_intensity = float(0.68 * fade * max(0.4, cos_th))
            cv2.line(core_map, p1, p2, core_intensity, thickness=1, lineType=cv2.LINE_AA)
            
            # 2. GRADIENT MAP: Tán xạ quang học trong lòng men thủy tinh
            # Lan tỏa sang 2 bên mỏng nhẹ
            grad_intensity = float(0.38 * fade * max(0.3, cos_th))
            cv2.line(gradient_map, p1, p2, grad_intensity, thickness=2, lineType=cv2.LINE_AA)
            
            # 3. SPECULAR MAP: Men thủy tinh bắt sáng ở sườn đón sáng
            if np.random.rand() < 0.70:
                # Dịch 1 pixel vuông góc với hướng nứt để tạo gờ bắt sáng
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                mag = np.hypot(dx, dy)
                if mag > 0:
                    nx, ny = -dy / mag, dx / mag
                    sx = int(round(p1[0] + nx * 1.2))
                    sy = int(round(p1[1] + ny * 1.2))
                    if 0 <= sx < geo.w and 0 <= sy < geo.h:
                        specular_map[sy, sx] = float(0.40 * fade * cos_th)

    # Làm mờ Gaussian gradient tán xạ để chuyển màu mượt mà vào men trắng
    glaze_scattering = cv2.GaussianBlur(gradient_map, (7, 7), 1.2)
    specular_soft = cv2.GaussianBlur(specular_map, (3, 3), 0.6)
    
    # Kết hợp: Lõi siêu mảnh + Gradient tán xạ mượt
    out = canvas.copy().astype(np.float32)
    
    # Vùng bị ảnh hưởng
    affected = np.where(((glaze_scattering > 0.015) | (core_map > 0.05)) & (geo.mask > 0))
    
    for yp, xp in zip(affected[0], affected[1]):
        core_val = core_map[yp, xp] # Lõi siêu mảnh (0 -> 0.68)
        scat_val = glaze_scattering[yp, xp] # Tán xạ men mượt mà (0 -> 0.25)
        spec_val = specular_soft[yp, xp] # Bắt sáng (0 -> 0.40)
        
        orig_px = out[yp, xp]
        
        # MÔ HÌNH QUANG HỌC VẬT LÝ THỰC TẾ:
        # Men sứ bị rạn:
        # - Lõi khe hở: làm tối cục bộ (xám khói/xám than, KHÔNG ĐEN THUI)
        # - Vùng tán xạ men: làm mờ đục và hạ sáng nhẹ nhàng mượt mà
        # - Mép bắt sáng: tăng sáng nhẹ (+10 -> +25)
        
        # Hệ số tối tổng hợp:
        # Ở lõi: tối nhất (giảm ~50-60% độ sáng men nền, tạo sợi chỉ xám thanh nhã)
        # Ở gradient: giảm từ từ 15% -> 0% khi ra men lành
        dark_factor = (1.0 - core_val * 0.62) * (1.0 - scat_val * 0.45)
        dark_factor = np.clip(dark_factor, 0.25, 1.0)
        
        shaded = orig_px * dark_factor
        
        # Thêm vệt sáng men thủy tinh
        shaded += spec_val * 24.0
        
        out[yp, xp] = np.clip(shaded, 0, 255)

    arr = np.array(all_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    bbox = (int(bx), int(by), int(bx2 - bx), int(by2 - by))
    
    return out.astype(np.uint8), bbox


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[V4 CRACK] Nạp ảnh bình B10: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(999)

    print("[V4 CRACK] Đang sinh vết nứt V4 (Hairline lõi xám nhỏ, gradient tán xạ mượt, ziczac giòn, fade 2 đầu)...")
    canvas_v4, bbox = apply_photorealistic_crack_v4(
        geo, clean_canvas,
        start_theta=0.18,
        start_y=int(geo.h * 0.35),
        length_mm=58.0,
        angle_deg=58.0
    )

    exp_dir = "training/experiments/verify_v4"
    os.makedirs(exp_dir, exist_ok=True)

    bx, by, bw, bh = bbox
    pad = 28
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)

    crop_clean = clean_canvas[y1:y2, x1:x2].copy()
    crop_v4 = canvas_v4[y1:y2, x1:x2].copy()

    # Tạo bảng so sánh đa tầng:
    # 1. Ảnh gốc sạch
    # 2. Vết nứt V4 tỉ lệ 1:1 thực
    # 3. Phóng đại cực đại 3x để kiểm tra cấu trúc pixel: lõi xám siêu nhỏ + dải gradient mượt
    
    h_c, w_c = crop_v4.shape[:2]
    crop_3x = cv2.resize(crop_v4, (w_c * 3, h_c * 3), interpolation=cv2.INTER_CUBIC)
    
    # Gắn nhãn
    cv2.putText(crop_clean, "1. Men lanh chuan", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(crop_v4, "2. Nut V4 (Ti le 1:1)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(crop_3x, "3. Phong dai 3X: Loi sieu manh + Gradient men tan xa muot", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

    comp_1x = np.hstack([crop_clean, crop_v4])
    # Đưa comp_1x lên cùng chiều rộng với crop_3x để ghép theo chiều dọc
    comp_1x_resized = cv2.resize(comp_1x, (crop_3x.shape[1], int(crop_3x.shape[1] * comp_1x.shape[0] / comp_1x.shape[1])))
    
    full_panel = np.vstack([comp_1x_resized, crop_3x])
    
    crop_path = os.path.join(exp_dir, "crack_v4_comprehensive_crop.png")
    cv2.imwrite(crop_path, full_panel)
    cv2.imwrite(os.path.join(exp_dir, "vase_v4_overall.png"), canvas_v4)
    print(f"[DONE] Đã lưu ảnh so sánh V4 tại: {crop_path}")

if __name__ == "__main__":
    main()
