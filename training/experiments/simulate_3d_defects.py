"""
Mô-đun thử nghiệm độc lập: Tái tạo Hình học 3D Mặt tròn xoay & Cấy Khuyết tật Đa kích thước
(Multi-scale 3D Curved Surface Defect Simulation for Ceramic Vases)
Không làm ảnh hưởng đến luồng code chính.
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

class Vase3DGeometry:
    """Tái tạo hình học 3D mặt cong tròn xoay từ ảnh tách nền _nb.png"""
    def __init__(self, rgba_img: np.ndarray):
        self.rgba = rgba_img
        self.h, self.w = rgba_img.shape[:2]
        self.bgr = rgba_img[:, :, :3]
        self.alpha = rgba_img[:, :, 3]
        
        # 1. Trích xuất mask thân bình (loại trừ móc treo đáy và nền ngoài)
        self.vase_mask = (self.alpha > 200).astype(np.uint8) * 255
        
        # Cắt bỏ 8% dưới cùng nếu dính móc kim loại
        hook_cutoff_y = int(self.h * 0.90)
        self.vase_mask[hook_cutoff_y:, :] = 0
        
        # Giữ thành phần liên thông lớn nhất
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(self.vase_mask)
        if num_labels > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            self.vase_mask = (labels == largest).astype(np.uint8) * 255
            
        # Làm mịn nhẹ biên để bán kính R(y) không bị răng cưa
        self.vase_mask = cv2.morphologyEx(self.vase_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        # 2. Tính trục tâm Xc(y) và bán kính R(y) cho từng dòng pixel y
        self.xc = np.full(self.h, np.nan, dtype=np.float32)
        self.radius = np.full(self.h, 0.0, dtype=np.float32)
        self.y_valid = []
        
        for y in range(self.h):
            row = np.where(self.vase_mask[y] > 0)[0]
            if len(row) > 10:
                x_left = float(row[0])
                x_right = float(row[-1])
                r = (x_right - x_left) / 2.0
                c = (x_left + x_right) / 2.0
                if r > 5.0:
                    self.xc[y] = c
                    self.radius[y] = r
                    self.y_valid.append(y)
                    
        # Làm mượt R(y) theo chiều dọc để tránh gợn sóng hình học
        if len(self.y_valid) > 20:
            valid_y = np.array(self.y_valid)
            valid_r = self.radius[valid_y]
            # 1D Gaussian / moving average filter
            kernel = np.ones(15) / 15.0
            smooth_r = np.convolve(valid_r, kernel, mode='same')
            self.radius[valid_y] = smooth_r
            
        # 3. Tạo Depth Map Z và Normal Map N
        self.depth_map = np.zeros((self.h, self.w), dtype=np.float32)
        self.normal_map = np.zeros((self.h, self.w, 3), dtype=np.float32)  # (Nx, Ny, Nz)
        self.theta_map = np.full((self.h, self.w), np.nan, dtype=np.float32)
        
        for y in self.y_valid:
            r = self.radius[y]
            c = self.xc[y]
            # Đạo hàm dR/dy (độ dốc thành bình)
            if y > 0 and y < self.h - 1 and not np.isnan(self.radius[y-1]) and not np.isnan(self.radius[y+1]):
                dr_dy = (self.radius[y+1] - self.radius[y-1]) / 2.0
            else:
                dr_dy = 0.0
                
            x_min = max(0, int(c - r))
            x_max = min(self.w, int(c + r) + 1)
            for x in range(x_min, x_max):
                dx = x - c
                if abs(dx) <= r:
                    sin_theta = np.clip(dx / r, -1.0, 1.0)
                    theta = np.arcsin(sin_theta)
                    cos_theta = np.sqrt(max(0.0, 1.0 - sin_theta**2))
                    z = r * cos_theta
                    
                    self.depth_map[y, x] = z
                    self.theta_map[y, x] = theta
                    
                    # Normal vector (Nx, Ny, Nz) chuẩn hóa
                    nx = sin_theta
                    ny = -dr_dy / max(r, 10.0) # độ dốc thẳng đứng
                    nz = cos_theta
                    norm = np.sqrt(nx**2 + ny**2 + nz**2)
                    if norm > 1e-6:
                        self.normal_map[y, x] = [nx / norm, ny / norm, nz / norm]

    def surface_to_camera(self, theta: float, y: float):
        """Chuyển tọa độ bề mặt (theta, y) sang tọa độ phẳng camera (x_cam, y_cam) kèm hệ số co ngắn foreshortening"""
        iy = int(np.clip(y, 0, self.h - 1))
        r = self.radius[iy]
        c = self.xc[iy]
        if np.isnan(c) or r <= 0:
            return None, None, 0.0
            
        x_cam = c + r * np.sin(theta)
        cos_theta = np.cos(theta)
        return x_cam, y, max(0.0, cos_theta)


def generate_multiscale_curved_defects(geo: Vase3DGeometry, seed: int = 42):
    """
    Sinh các loại khuyết tật đa kích thước (To & Nhỏ đan xen)
    Uốn lượn và co ngắn tự nhiên theo hình học 3D của bình.
    """
    np.random.seed(seed)
    out_bgr = geo.bgr.copy()
    out_alpha = geo.alpha.copy()
    
    # Tạo canvas neutral gray để render xem trước
    canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    mask_bool = geo.vase_mask > 0
    canvas[mask_bool] = out_bgr[mask_bool]
    
    # Ánh sáng giả lập (Key Light từ trên trái rọi vào)
    light_dir = np.array([-0.3, -0.5, 0.82], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    defect_log = []

    # -------------------------------------------------------------
    # 1. VẾT RẠN NỨT VI MÔ (Micro Hairline Crack - LỖI NHỎ)
    # Đặc điểm: Mảnh như sợi chỉ (1-1.5px), dài 35-70px, có viền bắt sáng men
    # -------------------------------------------------------------
    def draw_curved_hairline_crack(start_theta, start_y, length=50, angle_deg=25):
        curr_theta = start_theta
        curr_y = start_y
        pts_cam = []
        
        step_len = 2.0
        rad = np.radians(angle_deg)
        
        for _ in range(int(length / step_len)):
            # Random walk mô phỏng ứng suất nứt vỡ tự nhiên
            d_theta_surf = (step_len * np.sin(rad) + np.random.uniform(-0.8, 0.8))
            d_y = step_len * np.cos(rad) + np.random.uniform(-0.5, 0.5)
            
            iy = int(np.clip(curr_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r > 10:
                curr_theta += d_theta_surf / r # đổi chiều dài cung sang radian
            curr_y += d_y
            
            # Kiểm tra xem có bị khuất ra sau lưng bình không (|theta| > pi/2)
            if abs(curr_theta) >= np.pi / 2.05:
                break
                
            xc, yc, cos_th = geo.surface_to_camera(curr_theta, curr_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.vase_mask[int(yc), int(xc)] > 0:
                    pts_cam.append((int(xc), int(yc), cos_th))

        if len(pts_cam) < 5:
            return
            
        for i in range(len(pts_cam) - 1):
            p1 = (pts_cam[i][0], pts_cam[i][1])
            p2 = (pts_cam[i+1][0], pts_cam[i+1][1])
            cos_th = pts_cam[i][2]
            
            # Lõi nứt tối màu (độ sâu ăn vào men)
            core_color = (25, 25, 30)
            cv2.line(canvas, p1, p2, core_color, thickness=1, lineType=cv2.LINE_AA)
            
            # Viền phản xạ ánh sáng của mép men vỡ thủy tinh (Highlight dọc sườn)
            hl_x = p1[0] + 1
            hl_y = p1[1]
            if 0 <= hl_x < geo.w and geo.vase_mask[hl_y, hl_x] > 0:
                orig_c = canvas[hl_y, hl_x].astype(np.float32)
                hl_c = np.clip(orig_c + 35 * cos_th, 0, 255).astype(np.uint8)
                canvas[hl_y, hl_x] = hl_c

    # -------------------------------------------------------------
    # 2. VẾT NỨT VỠ KẾT CẤU LỚN (Structural Fracture Crack - LỖI TO)
    # Đặc điểm: Rộng 3-5px, có 2-3 nhánh con rẽ nhánh, mẻ dăm nhỏ ở thành rãnh
    # -------------------------------------------------------------
    def draw_curved_macro_crack(start_theta, start_y, length=120, main_angle=60):
        branches = [(start_theta, start_y, main_angle, length, 3.5)]
        
        while branches:
            curr_th, curr_y, angle, rem_len, thick = branches.pop(0)
            rad = np.radians(angle)
            pts = []
            
            while rem_len > 0:
                step = np.random.uniform(2.5, 4.5)
                rem_len -= step
                
                # Bẻ lái tự nhiên
                rad += np.radians(np.random.uniform(-18, 18))
                iy = int(np.clip(curr_y, 0, geo.h - 1))
                r = geo.radius[iy]
                if r <= 10 or abs(curr_th) >= np.pi / 2.05:
                    break
                    
                d_th = (step * np.sin(rad)) / r
                curr_th += d_th
                curr_y += step * np.cos(rad)
                
                xc, yc, cos_th = geo.surface_to_camera(curr_th, curr_y)
                if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                    if geo.vase_mask[int(yc), int(xc)] > 0:
                        pts.append((int(xc), int(yc), cos_th, thick))
                        
                # Rẽ nhánh ngẫu nhiên nếu còn dài
                if rem_len > 35 and np.random.rand() < 0.08 and len(branches) < 3:
                    branch_ang = angle + np.random.choice([-45, 45])
                    branches.append((curr_th, curr_y, branch_ang, rem_len * 0.55, max(1.5, thick * 0.6)))
                    
            if len(pts) > 2:
                for i in range(len(pts) - 1):
                    p1 = (pts[i][0], pts[i][1])
                    p2 = (pts[i+1][0], pts[i+1][1])
                    cos_th = pts[i][2]
                    # Bề rộng rãnh nứt tự động co hẹp lại khi ra gần rìa cong (cos_theta)
                    app_thick = max(1, int(pts[i][3] * max(cos_th, 0.35)))
                    
                    # Rãnh nứt lõm (màu bùn gốm / đen sẫm)
                    fissure_color = (18, 20, 24)
                    cv2.line(canvas, p1, p2, fissure_color, thickness=app_thick, lineType=cv2.LINE_AA)
                    
                    # Viền sứt mẻ dăm nhỏ dọc hai bên
                    if np.random.rand() < 0.25:
                        spall_r = int(np.random.uniform(1, 3))
                        cv2.circle(canvas, p1, spall_r, (160, 150, 140), -1)

    # -------------------------------------------------------------
    # 3. VẾT SỨT MẺ NHỎ (Micro Chip / Pinhole - LỖI NHỎ)
    # Đặc điểm: Đường kính 8-16px, đa giác sắc góc
    # -------------------------------------------------------------
    def draw_curved_micro_chip(center_theta, center_y, radius_mm=8):
        xc, yc, cos_th = geo.surface_to_camera(center_theta, center_y)
        if xc is None or not (0 <= xc < geo.w and 0 <= yc < geo.h):
            return
        if geo.vase_mask[int(yc), int(xc)] == 0:
            return
            
        # Hình bầu dục tự nhiên bị ép dẹp theo trục hoành (cos_theta)
        rx = max(2, int(radius_mm * max(cos_th, 0.25)))
        ry = int(radius_mm)
        
        # Tạo đa giác góc cạnh mô phỏng vết vỡ gốm
        num_pts = np.random.randint(5, 9)
        angles = np.linspace(0, 2*np.pi, num_pts, endpoint=False)
        poly = []
        for a in angles:
            jitter_r = np.random.uniform(0.7, 1.25)
            px = int(xc + rx * np.cos(a) * jitter_r)
            py = int(yc + ry * np.sin(a) * jitter_r)
            poly.append([px, py])
        poly = np.array(poly, dtype=np.int32)
        
        # Xương gốm mờ ráp bên dưới lớp men (màu ngà/xám đất)
        biscuit_color = (np.random.randint(180, 210), np.random.randint(175, 200), np.random.randint(165, 190))
        cv2.fillPoly(canvas, [poly], biscuit_color)
        # Viền sắc mép vỡ
        cv2.polylines(canvas, [poly], isClosed=True, color=(50, 45, 40), thickness=1, lineType=cv2.LINE_AA)

    # -------------------------------------------------------------
    # 4. VẾT SỨT MẺ LỚN HÌNH VỎ SÒ (Conchoidal Impact Crater - LỖI TO)
    # Đặc điểm: 35-70px, có gờ bậc thang đồng tâm của vết vỡ thủy tinh/men sứ
    # -------------------------------------------------------------
    def draw_curved_macro_chip(center_theta, center_y, base_r=38):
        xc, yc, cos_th = geo.surface_to_camera(center_theta, center_y)
        if xc is None or not (0 <= xc < geo.w and 0 <= yc < geo.h):
            return
        if geo.vase_mask[int(yc), int(xc)] == 0:
            return
            
        rx = max(6, int(base_r * max(cos_th, 0.22))) # Co dẹp rõ rệt nếu ở sườn cong!
        ry = int(base_r)
        
        # Đa giác mép vỡ chính
        num_pts = 14
        angles = np.linspace(0, 2*np.pi, num_pts, endpoint=False)
        outer_poly = []
        for a in angles:
            j = np.random.uniform(0.75, 1.3)
            outer_poly.append([int(xc + rx * np.cos(a) * j), int(yc + ry * np.sin(a) * j)])
        outer_poly = np.array(outer_poly, dtype=np.int32)
        
        # Vẽ lớp xương gốm lộ ra
        body_color = (195, 185, 175)
        chip_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
        cv2.fillPoly(chip_mask, [outer_poly], 255)
        chip_mask = cv2.bitwise_and(chip_mask, geo.vase_mask)
        
        # Tạo vân bậc thang conchoidal bên trong vết mẻ
        inside = chip_mask > 0
        if np.any(inside):
            # Tạo texture nhám sần
            noise = np.random.randint(-15, 15, (geo.h, geo.w, 3)).astype(np.int16)
            clay_surface = np.clip(np.array(body_color, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Đổ bóng hốc va đập theo vector ánh sáng
            normal_val = geo.normal_map[int(yc), int(xc)]
            shade_factor = np.clip(np.dot(normal_val, light_dir), 0.3, 1.0)
            clay_surface = (clay_surface.astype(np.float32) * shade_factor).astype(np.uint8)
            
            canvas[inside] = clay_surface[inside]
            
            # Vẽ các đường gờ vỡ hình vỏ sò đồng tâm
            for factor in [0.7, 0.45, 0.25]:
                step_poly = (np.array(outer_poly - [xc, yc]) * factor + [xc, yc]).astype(np.int32)
                cv2.polylines(canvas, [step_poly], isClosed=False, color=(80, 75, 70), thickness=1, lineType=cv2.LINE_AA)
                
            # Viền ngoài sắc nhọn có bóng đổ
            cv2.polylines(canvas, [outer_poly], isClosed=True, color=(35, 30, 28), thickness=2, lineType=cv2.LINE_AA)

    # -------------------------------------------------------------
    # 5. VẾT Ố MEN NHỎ (Micro Stain Dot - LỖI NHỎ)
    # Đặc điểm: Chấm ố vàng/nâu trà 6-12px, tâm sẫm mờ dần ra rìa
    # -------------------------------------------------------------
    def draw_curved_micro_stain(center_theta, center_y, radius=8):
        xc, yc, cos_th = geo.surface_to_camera(center_theta, center_y)
        if xc is None or not (0 <= xc < geo.w and 0 <= yc < geo.h):
            return
        if geo.vase_mask[int(yc), int(xc)] == 0:
            return
            
        rx = max(2, int(radius * max(cos_th, 0.3)))
        ry = int(radius)
        
        y_min, y_max = max(0, yc - ry*2), min(geo.h, yc + ry*2)
        x_min, x_max = max(0, int(xc - rx*2)), min(geo.w, int(xc + rx*2))
        
        tea_color = np.array([25, 65, 120], dtype=np.float32) # BGR màu nước chè / ố sắt gốm
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                if geo.vase_mask[y, x] > 0:
                    dist_norm = ((x - xc) / max(rx, 1))**2 + ((y - yc) / max(ry, 1))**2
                    if dist_norm <= 1.0:
                        alpha = (1.0 - dist_norm)**1.5 * 0.65
                        orig = canvas[y, x].astype(np.float32)
                        canvas[y, x] = np.clip(orig * (1 - alpha) + tea_color * alpha, 0, 255).astype(np.uint8)

    # -------------------------------------------------------------
    # 6. VẾT Ố LOANG HỮU CƠ LỚN (Macro Seepage Stain - LỖI TO)
    # Đặc điểm: 50-95px, loang lổ không đều, chảy dọc theo đường sinh thân bình
    # -------------------------------------------------------------
    def draw_curved_macro_stain(center_theta, center_y, radius_y=55):
        xc, yc, cos_th = geo.surface_to_camera(center_theta, center_y)
        if xc is None or not (0 <= xc < geo.w and 0 <= yc < geo.h):
            return
            
        radius_x = int(radius_y * 0.75 * max(cos_th, 0.28))
        
        # Tạo đốm loang lổ hữu cơ bằng Perlin-like thresholded noise
        y_min, y_max = max(0, int(yc - radius_y)), min(geo.h, int(yc + radius_y * 1.3))
        x_min, x_max = max(0, int(xc - radius_x * 1.2)), min(geo.w, int(xc + radius_x * 1.2))
        
        stain_layer = np.zeros((y_max - y_min, x_max - x_min), dtype=np.float32)
        sy, sx = stain_layer.shape
        if sy < 5 or sx < 5:
            return
            
        # Gradient elip
        grid_y, grid_x = np.ogrid[:sy, :sx]
        cy, cx = radius_y, int(radius_x * 1.2)
        norm_dist = ((grid_x - cx) / max(radius_x, 1))**2 + ((grid_y - cy) / max(radius_y, 1))**2
        mask_ellipse = np.clip(1.0 - norm_dist, 0.0, 1.0)
        
        # Thêm biến dạng loang lổ không đều
        rand_noise = cv2.resize(np.random.rand(8, 8).astype(np.float32), (sx, sy), interpolation=cv2.INTER_CUBIC)
        organic_mask = mask_ellipse * (0.6 + 0.4 * rand_noise)
        
        stain_bgr = np.array([30, 80, 145], dtype=np.float32) # Màu ố vàng gỉ đất nung
        
        for iy in range(sy):
            gy = y_min + iy
            for ix in range(sx):
                gx = x_min + ix
                if geo.vase_mask[gy, gx] > 0:
                    val = organic_mask[iy, ix]
                    if val > 0.15:
                        op = (val - 0.15) * 0.55
                        orig = canvas[gy, gx].astype(np.float32)
                        canvas[gy, gx] = np.clip(orig * (1 - op) + stain_bgr * op, 0, 255).astype(np.uint8)

    # ----------------------------------------------------------------------
    # BỐ TRÍ CÁC LỖI TO NHỎ ĐAN XEN TRÊN THÂN BÌNH 3D (Bố cục tự nhiên)
    # Đan xen: Lỗi ở giữa bình (mặt nhìn trực diện) và lỗi ở sườn cong (thấy rõ 3D)
    # ----------------------------------------------------------------------
    print("[SIM] 1. Cấy vết nứt cấu trúc lớn (Macro Crack) ở sườn cong phải...")
    # Sườn cong phải: theta = +48 độ (0.84 rad), y = 35% chiều cao thân bình
    y_macro_crack = int(geo.h * 0.38)
    draw_curved_macro_crack(start_theta=0.82, start_y=y_macro_crack, length=160, main_angle=75)
    defect_log.append("Macro Crack (Lỗi lớn) tại sườn cong phải theta=+48 độ")

    print("[SIM] 2. Cấy vết rạn nứt vi mô (Micro Hairline Crack) ở ngực bình giữa...")
    # Ngực bình giữa: theta = -0.15 rad (-8 độ), y = 28% chiều cao
    y_micro_crack = int(geo.h * 0.28)
    draw_curved_hairline_crack(start_theta=-0.15, start_y=y_micro_crack, length=55, angle_deg=35)
    defect_log.append("Micro Hairline Crack (Lỗi nhỏ) tại chính diện theta=-8 độ")

    print("[SIM] 3. Cấy vết sứt mẻ vỏ sò lớn (Macro Conchoidal Chip) ở gờ vai cong trái...")
    # Vai cong trái: theta = -1.15 rad (-66 độ), y = 22% chiều cao
    y_macro_chip = int(geo.h * 0.22)
    draw_curved_macro_chip(center_theta=-1.12, center_y=y_macro_chip, base_r=32)
    defect_log.append("Macro Chip (Lỗi lớn vỏ sò) sát mép cong trái theta=-66 độ")

    print("[SIM] 4. Cấy vết sứt mẻ dăm nhỏ (Micro Chip) rải rác gần chân đế...")
    y_micro_chip = int(geo.h * 0.76)
    draw_curved_micro_chip(center_theta=0.35, center_y=y_micro_chip, radius_mm=9)
    draw_curved_micro_chip(center_theta=-0.45, center_y=y_micro_chip + 15, radius_mm=7)
    defect_log.append("Micro Chips (2 Lỗi nhỏ) tại vùng chân đế")

    print("[SIM] 5. Cấy vết ố loang hữu cơ lớn (Macro Stain) ở vùng bụng bình...")
    y_macro_stain = int(geo.h * 0.58)
    draw_curved_macro_stain(center_theta=-0.55, center_y=y_macro_stain, radius_y=45)
    defect_log.append("Macro Seepage Stain (Lỗi lớn) loang lổ sườn trái bụng bình")

    print("[SIM] 6. Cấy chấm ố men li ti (Micro Stain dots) rải rác đan xen...")
    y_micro_stain = int(geo.h * 0.45)
    draw_curved_micro_stain(center_theta=0.15, center_y=y_micro_stain, radius=8)
    draw_curved_micro_stain(center_theta=0.22, center_y=y_micro_stain + 22, radius=6)
    defect_log.append("Micro Stains (2 Chấm ố nhỏ) đan xen chính diện")

    return canvas, defect_log


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    if not os.path.exists(nb_path):
        # Thử tìm file tương tự
        for root, _, files in os.walk("data/ghost_overlays"):
            for f in files:
                if f.endswith("_nb.png"):
                    nb_path = os.path.join(root, f)
                    break
            if os.path.exists(nb_path):
                break
                
    print(f"[LOAD] Nạp ảnh chuẩn tách nền từ: {nb_path}")
    rgba = cv2.imread(nb_path, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.shape[2] != 4:
        raise ValueError("Ảnh không hợp lệ hoặc thiếu kênh Alpha!")

    # 1. Khởi tạo hình học 3D
    print("[GEO] Đang tái tạo bề mặt tròn xoay 3D (Surface of Revolution)...")
    geo = Vase3DGeometry(rgba)
    print(f"[GEO] Chiều cao: {geo.h}px, Chiều rộng: {geo.w}px | Số dòng pixel hợp lệ: {len(geo.y_valid)}")

    # 2. Sinh ảnh trực quan hóa hình học 3D (Depth Map & Normal Map)
    norm_vis = ((geo.normal_map + 1.0) * 0.5 * 255).astype(np.uint8)
    norm_vis[geo.vase_mask == 0] = 0
    
    depth_valid = geo.depth_map[geo.vase_mask > 0]
    max_d = np.max(depth_valid) if len(depth_valid) > 0 else 1.0
    depth_vis = (geo.depth_map / max_d * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
    depth_vis[geo.vase_mask == 0] = 0

    exp_dir = "training/experiments"
    os.makedirs(exp_dir, exist_ok=True)
    
    cv2.imwrite(os.path.join(exp_dir, "01_depth_map_3d.png"), depth_vis)
    cv2.imwrite(os.path.join(exp_dir, "02_normal_map_3d.png"), cv2.cvtColor(norm_vis, cv2.COLOR_RGB2BGR))
    print("[GEO] Đã xuất bản đồ độ sâu & vector pháp tuyến 3D!")

    # 3. Sinh ảnh lỗi đa kích thước uốn lượn 3D
    print("\n[GEN] Đang cấy khuyết tật 3D đa kích thước (To & Nhỏ đan xen)...")
    defect_img, log_items = generate_multiscale_curved_defects(geo, seed=101)
    
    out_defect_path = os.path.join(exp_dir, f"{target_vase}_curved_defects_multiscale.png")
    cv2.imwrite(out_defect_path, defect_img)
    print(f"[DONE] Đã lưu ảnh kết quả hoàn chỉnh tại: {out_defect_path}")

    # 4. Tạo ảnh so sánh trực quan (Side-by-side: Bình gốc vs Bản đồ 3D vs Bình bị lỗi 3D)
    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.vase_mask > 0] = geo.bgr[geo.vase_mask > 0]
    
    # Ghép 3 ảnh thành 1 dải ngang so sánh
    preview_scale = 600.0 / geo.h
    new_w = int(geo.w * preview_scale)
    new_h = 600
    
    img1 = cv2.resize(clean_canvas, (new_w, new_h))
    img2 = cv2.resize(cv2.cvtColor(norm_vis, cv2.COLOR_RGB2BGR), (new_w, new_h))
    img3 = cv2.resize(defect_img, (new_w, new_h))
    
    # Thêm tiêu đề
    cv2.putText(img1, "1. Binh Chuan (Clean)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(img2, "2. Mat Cong 3D (Normals)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(img3, "3. Loi 3D Uon Cong Da Kich Thuoc", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    comparison_strip = np.hstack([img1, img2, img3])
    comp_path = os.path.join(exp_dir, "03_comparison_clean_vs_3d_vs_defects.png")
    cv2.imwrite(comp_path, comparison_strip)
    print(f"[DONE] Đã xuất ảnh so sánh trực quan: {comp_path}")

    print("\n--- TỔNG KẾT CÁC LỖI ĐÃ TẠO ---")
    for item in log_items:
        print(f" + {item}")

if __name__ == "__main__":
    main()
