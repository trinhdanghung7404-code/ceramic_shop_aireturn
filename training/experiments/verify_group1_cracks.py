"""
Kiểm định Đợt 1: Nhóm CRACK (4 dạng nứt vỡ & rạch kết cấu) trên bình B10:
1. A1 - Macro Structural Crack: Nứt kết cấu lớn phân nhánh (rãnh hẹp 1.5-2px, mép men vỡ, bóng tối vật lý, gờ sáng óng ánh).
2. A2 - Hairline Glaze Crack: Rạn tóc men vi mô siêu mảnh (1.0px, óng ánh khúc xạ men).
3. A3 - Star Impact Crater: Va đập hình sao (hốc dập nát trung tâm + nan hoa nứt 3D tỏa tròn).
4. B3 - Deep Gouge: Xước sâu rạch men (cắt đứt cành cây làm trầy sáng nét vẽ, có vấp ngắt quãng).
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath("."))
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


# =====================================================================
# HÀM 1: [A1] NỨT KẾT CẤU LỚN PHÂN NHÁNH (MACRO STRUCTURAL CRACK)
# - Khắc phục hoàn toàn lỗi nét vẽ bút dạ dày cộp.
# - Rãnh nứt hẹp (1.5 - 2px), lòng rãnh tối sâu do bóng đổ vật lý.
# - Dọc hai mép rãnh có men vỡ vụn li ti (micro-chipping).
# - Gờ men thủy tinh hứng sáng có viền bắt sáng óng ánh 1px.
# =====================================================================
def apply_macro_crack(geo: Vase3DGeometry, canvas: np.ndarray,
                      start_theta: float, start_y: int,
                      length_mm: float = 140.0, main_angle_deg: float = 65.0):
    branches = [(start_theta, float(start_y), main_angle_deg, float(length_mm), 2.0)]
    all_pts = []
    
    while branches:
        curr_th, curr_y, angle, rem_l, cur_thick = branches.pop(0)
        rad = np.radians(angle)
        branch_pts = []
        step = 2.0
        
        while rem_l > 0:
            rem_l -= step
            iy = int(np.clip(curr_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(curr_th) >= np.pi / 2.05:
                break
                
            # Góc ngoằn ngoèo tự nhiên của đứt gãy giòn (brittle fracture)
            d_th = (step * np.sin(rad) + np.random.uniform(-0.35, 0.35)) / r
            curr_th += d_th
            curr_y += step * np.cos(rad) + np.random.uniform(-0.30, 0.30)
            rad += np.radians(np.random.uniform(-6, 6))
            
            xc, yc, cos_th = geo.surface_to_camera(curr_th, curr_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    branch_pts.append((int(xc), int(yc), cos_th, cur_thick))
                    all_pts.append((int(xc), int(yc)))
                    
            # Tách nhánh con chữ Y (bifurcation) khi ứng suất lớn
            if rem_l > 40 and np.random.rand() < 0.08 and len(branches) < 2:
                b_ang = angle + np.random.choice([-42, 42])
                branches.append((curr_th, curr_y, b_ang, rem_l * 0.55, max(1.2, cur_thick * 0.7)))
                
        if len(branch_pts) > 2:
            for i in range(len(branch_pts) - 1):
                p1 = (branch_pts[i][0], branch_pts[i][1])
                p2 = (branch_pts[i+1][0], branch_pts[i+1][1])
                cos_th = branch_pts[i][2]
                w_px = max(1, int(branch_pts[i][3] * max(cos_th, 0.35)))
                
                # 1. Đáy rãnh nứt tối sâu (Shadow fissure):
                # Gradient bóng đổ của hốc nứt, màu nâu xám sẫm của bóng tối
                orig_bg = canvas[p1[1], p1[0]].astype(np.float32)
                fissure_color = np.clip(orig_bg * 0.22, 18, 55).astype(np.uint8)
                cv2.line(canvas, p1, p2, tuple(int(c) for c in fissure_color), thickness=w_px, lineType=cv2.LINE_AA)
                
                # 2. Vụn men vỡ li ti (micro-chipping) dọc mép nứt
                if np.random.rand() < 0.30:
                    chip_pt = (p1[0] + np.random.choice([-1, 1]), p1[1] + np.random.choice([-1, 1]))
                    if 0 <= chip_pt[0] < geo.w and 0 <= chip_pt[1] < geo.h and geo.mask[chip_pt[1], chip_pt[0]] > 0:
                        canvas[chip_pt[1], chip_pt[0]] = (185, 180, 175) # cốt gốm nhám ngà
                        
                # 3. Gờ men vỡ bắt sáng óng ánh (Specular catchlight 1px) ở mép đón sáng
                hl_x, hl_y = p1[0] + 1, p1[1] - 1
                if 0 <= hl_x < geo.w and 0 <= hl_y < geo.h and geo.mask[hl_y, hl_x] > 0:
                    orig_hl = canvas[hl_y, hl_x].astype(np.float32)
                    hl_color = np.clip(orig_hl + (42.0 * cos_th), 0, 255).astype(np.uint8)
                    canvas[hl_y, hl_x] = hl_color

    if len(all_pts) > 4:
        arr = np.array(all_pts)
        bx, by = np.min(arr, axis=0)
        bx2, by2 = np.max(arr, axis=0)
        return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))
    return canvas, None


# =====================================================================
# HÀM 2: [A2] VẾT RẠN TÓC MEN VI MÔ (HAIRLINE GLAZE CRAZING)
# - Siêu mảnh (1.0px), uốn cong nhẹ nhàng theo ứng suất nhiệt mặt bình.
# - Không có rãnh sâu, chỉ là đứt gãy lớp men thủy tinh ngoài cùng.
# - Khúc xạ ánh sáng men óng ánh, nét vẽ hoa văn bên dưới vẫn nhìn thấy.
# =====================================================================
def apply_hairline_crazing(geo: Vase3DGeometry, canvas: np.ndarray,
                           start_theta: float, start_y: int,
                           length_mm: float = 70.0, angle_deg: float = 32.0):
    curr_th = start_theta
    curr_y = float(start_y)
    rad = np.radians(angle_deg)
    
    pts = []
    step = 1.8
    rem_len = float(length_mm)
    
    while rem_len > 0:
        rem_len -= step
        iy = int(np.clip(curr_y, 0, geo.h - 1))
        r = geo.radius[iy]
        if r <= 10 or abs(curr_th) >= np.pi / 2.05:
            break
            
        d_th = (step * np.sin(rad) + np.random.uniform(-0.25, 0.25)) / r
        curr_th += d_th
        curr_y += step * np.cos(rad) + np.random.uniform(-0.20, 0.20)
        rad += np.radians(np.random.uniform(-4, 4))
        
        xc, yc, cos_th = geo.surface_to_camera(curr_th, curr_y)
        if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
            if geo.mask[int(yc), int(xc)] > 0:
                pts.append((int(xc), int(yc), cos_th))
                
    if len(pts) < 4:
        return canvas, None
        
    all_pts = []
    for i in range(len(pts) - 1):
        p1 = (pts[i][0], pts[i][1])
        p2 = (pts[i+1][0], pts[i+1][1])
        cos_th = pts[i][2]
        all_pts.extend([p1, p2])
        
        # Nét rạn tóc siêu thanh mảnh (1px), không bôi đen kịt
        orig_bg = canvas[p1[1], p1[0]].astype(np.float32)
        # Chỉ làm sẫm nhẹ 50% tạo khe rạn quang học
        crazing_color = np.clip(orig_bg * 0.48, 45, 120).astype(np.uint8)
        cv2.line(canvas, p1, p2, tuple(int(c) for c in crazing_color), thickness=1, lineType=cv2.LINE_AA)
        
        # Viền bắt sáng khúc xạ thủy tinh óng ánh bên cạnh
        hl_x, hl_y = p1[0] + 1, p1[1]
        if 0 <= hl_x < geo.w and 0 <= hl_y < geo.h and geo.mask[hl_y, hl_x] > 0:
            orig_hl = canvas[hl_y, hl_x].astype(np.float32)
            hl_c = np.clip(orig_hl + (32.0 * cos_th), 0, 255).astype(np.uint8)
            canvas[hl_y, hl_x] = hl_c

    arr = np.array(all_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))


# =====================================================================
# HÀM 3: [A3] VẾT VA ĐẬP HÌNH SAO (STAR IMPACT CRATER)
# - Trung tâm là hốc mẻ dập nát (biscuit lộ ra, rãnh nghiền nát).
# - Từ tâm tỏa ra 4-5 tia nứt nan hoa 3D uốn lượn theo thành bình cong.
# =====================================================================
def apply_star_impact(geo: Vase3DGeometry, canvas: np.ndarray,
                      center_theta: float, center_y: int, impact_radius: int = 10):
    xc_mid, yc_mid, cos_mid = geo.surface_to_camera(center_theta, center_y)
    if xc_mid is None or geo.mask[int(yc_mid), int(xc_mid)] == 0:
        return canvas, None
        
    cx, cy = int(xc_mid), int(yc_mid)
    
    # 1. Hốc dập nát trung tâm (Impact Pit)
    num_pts = 10
    angles = np.linspace(0, 2*np.pi, num_pts, endpoint=False)
    poly = []
    rx = max(3, int(impact_radius * max(cos_mid, 0.35)))
    ry = int(impact_radius)
    for a in angles:
        j = np.random.uniform(0.7, 1.3)
        poly.append([int(cx + rx * np.cos(a) * j), int(cy + ry * np.sin(a) * j)])
    poly = np.array(poly, dtype=np.int32)
    
    pit_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.fillPoly(pit_mask, [poly], 255)
    pit_mask = cv2.bitwise_and(pit_mask, geo.mask)
    
    # Đổ cốt đất nung ngà nhám và bóng hốc sâu
    y_coords, x_coords = np.where(pit_mask > 0)
    biscuit_c = np.array([190, 182, 172], dtype=np.float32)
    for yp, xp in zip(y_coords, x_coords):
        # Tâm dập nát tối sâu hơn
        dist = np.hypot(xp - cx, yp - cy) / max(impact_radius, 1)
        shade = np.clip(0.40 + 0.50 * dist, 0.35, 1.0)
        canvas[yp, xp] = np.clip(biscuit_c * shade + np.random.normal(0, 3, 3), 0, 255).astype(np.uint8)
        
    # Viền mép men vỡ bắt sáng
    cnts, _ = cv2.findContours(pit_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.polylines(canvas, cnts, isClosed=True, color=(240, 240, 245), thickness=1, lineType=cv2.LINE_AA)
    
    # 2. Các tia nứt nan hoa tỏa tròn ra xung quanh (Radial rays)
    ray_angles = [25, 95, 170, 240, 315]
    all_box_pts = [[cx, cy]]
    
    for ray_ang in ray_angles:
        rad = np.radians(ray_ang)
        r_len = np.random.uniform(25.0, 50.0)
        ray_pts = []
        curr_th, curr_y = center_theta, float(center_y)
        step = 1.8
        
        while r_len > 0:
            r_len -= step
            iy = int(np.clip(curr_y, 0, geo.h - 1))
            r_v = geo.radius[iy]
            if r_v <= 10 or abs(curr_th) >= np.pi / 2.05:
                break
            d_th = (step * np.sin(rad) + np.random.uniform(-0.25, 0.25)) / r_v
            curr_th += d_th
            curr_y += step * np.cos(rad) + np.random.uniform(-0.20, 0.20)
            
            x_c, y_c, cos_th = geo.surface_to_camera(curr_th, curr_y)
            if x_c is not None and 0 <= x_c < geo.w and 0 <= y_c < geo.h:
                if geo.mask[int(y_c), int(x_c)] > 0:
                    ray_pts.append((int(x_c), int(y_c), cos_th))
                    all_box_pts.append([int(x_c), int(y_c)])
                    
        if len(ray_pts) > 2:
            for k in range(len(ray_pts) - 1):
                p1, p2 = ray_pts[k][:2], ray_pts[k+1][:2]
                orig_bg = canvas[p1[1], p1[0]].astype(np.float32)
                fissure_c = np.clip(orig_bg * 0.32, 25, 75).astype(np.uint8)
                cv2.line(canvas, p1, p2, tuple(int(c) for c in fissure_c), thickness=1, lineType=cv2.LINE_AA)
                # Viền sáng 1px
                hl_x, hl_y = p1[0] + 1, p1[1] - 1
                if 0 <= hl_x < geo.w and 0 <= hl_y < geo.h and geo.mask[hl_y, hl_x] > 0:
                    canvas[hl_y, hl_x] = np.clip(canvas[hl_y, hl_x].astype(np.float32) + 35.0, 0, 255).astype(np.uint8)

    arr = np.array(all_box_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))


# =====================================================================
# HÀM 4: [B3] XƯỚC SÂU RẠCH MEN (DEEP GOUGE - ĐÃ DUYỆT Ở BƯỚC TRƯỚC)
# =====================================================================
from training.experiments.real_scratch_branch import apply_real_glaze_scratch


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[GROUP 1 VERIFY] Nạp ảnh bình B10: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(2026)
    exp_dir = "training/experiments/verify_group1"
    os.makedirs(exp_dir, exist_ok=True)

    # 1. Kiểm thử A1: Nứt kết cấu lớn phân nhánh (sườn phải)
    canvas_a1 = clean_canvas.copy()
    print("[1/4] Tạo A1 - Nứt kết cấu lớn phân nhánh...")
    canvas_a1, bbox_a1 = apply_macro_crack(geo, canvas_a1, start_theta=0.35, start_y=int(geo.h * 0.35), length_mm=130.0, main_angle_deg=65.0)

    # 2. Kiểm thử A2: Rạn tóc men vi mô siêu mảnh (ngực bình)
    canvas_a2 = clean_canvas.copy()
    print("[2/4] Tạo A2 - Rạn tóc men vi mô 1px...")
    canvas_a2, bbox_a2 = apply_hairline_crazing(geo, canvas_a2, start_theta=-0.22, start_y=int(geo.h * 0.28), length_mm=65.0, angle_deg=35.0)

    # 3. Kiểm thử A3: Va đập hình sao (bụng trái)
    canvas_a3 = clean_canvas.copy()
    print("[3/4] Tạo A3 - Va đập hình sao...")
    canvas_a3, bbox_a3 = apply_star_impact(geo, canvas_a3, center_theta=-0.40, center_y=int(geo.h * 0.55), impact_radius=11)

    # 4. Kiểm thử B3: Xước sâu rạch cành cây (đã duyệt)
    canvas_b3 = clean_canvas.copy()
    print("[4/4] Tạo B3 - Xước sâu rạch cành cây...")
    canvas_b3, bbox_b3 = apply_real_glaze_scratch(geo, canvas_b3, start_theta=-0.08, start_y=int(geo.h * 0.33), length_mm=75.0, angle_deg=46.0)

    # =================================================================
    # XUẤT 4 ẢNH CROP CẬN CẢNH SO SÁNH (TRƯỚC vs SAU) ĐỂ THẨM ĐỊNH
    # =================================================================
    def make_crop_comp(clean, damaged, bbox, title):
        bx, by, bw, bh = bbox
        pad = 30
        y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
        x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
        c_clean = clean[y1:y2, x1:x2].copy()
        c_dam = damaged[y1:y2, x1:x2].copy()
        cv2.putText(c_clean, "Truoc (Chuan)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(c_dam, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        return np.hstack([c_clean, c_dam])

    crop_a1 = make_crop_comp(clean_canvas, canvas_a1, bbox_a1, "A1: Nut lon phan nhanh")
    crop_a2 = make_crop_comp(clean_canvas, canvas_a2, bbox_a2, "A2: Ran toc vi mo 1px")
    crop_a3 = make_crop_comp(clean_canvas, canvas_a3, bbox_a3, "A3: Va dap hinh sao")
    crop_b3 = make_crop_comp(clean_canvas, canvas_b3, bbox_b3, "B3: Xuoc sau rach cay")

    cv2.imwrite(os.path.join(exp_dir, "crop_A1_macro_crack.png"), crop_a1)
    cv2.imwrite(os.path.join(exp_dir, "crop_A2_hairline_crazing.png"), crop_a2)
    cv2.imwrite(os.path.join(exp_dir, "crop_A3_star_impact.png"), crop_a3)
    cv2.imwrite(os.path.join(exp_dir, "crop_B3_deep_gouge.png"), crop_b3)

    # Toàn cảnh bình gồm cả 4 dạng nứt
    canvas_all = clean_canvas.copy()
    canvas_all, _ = apply_macro_crack(geo, canvas_all, start_theta=0.35, start_y=int(geo.h * 0.35), length_mm=130.0, main_angle_deg=65.0)
    canvas_all, _ = apply_hairline_crazing(geo, canvas_all, start_theta=-0.22, start_y=int(geo.h * 0.28), length_mm=65.0, angle_deg=35.0)
    canvas_all, _ = apply_star_impact(geo, canvas_all, center_theta=-0.40, center_y=int(geo.h * 0.55), impact_radius=11)
    canvas_all, _ = apply_real_glaze_scratch(geo, canvas_all, start_theta=-0.08, start_y=int(geo.h * 0.33), length_mm=75.0, angle_deg=46.0)
    cv2.imwrite(os.path.join(exp_dir, "all_group1_cracks.png"), canvas_all)

    print("[DONE] Đã xuất xong 4 ảnh crop cận cảnh của Nhóm 1 (CRACK)!")

if __name__ == "__main__":
    main()
