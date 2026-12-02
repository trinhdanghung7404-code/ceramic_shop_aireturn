"""
Kiểm nghiệm các dạng khuyết tật còn lại của NHÓM 1 (CRACK / NỨT VỠ KẾT CẤU):
1. [A1] Vết nứt kết cấu lớn (Macro Crack):
   - Xẻ từ vành miệng bình ăn sâu xuống cổ và thân bình.
   - Rãnh toác rộng (2.5 - 4.5px), cắt đứt hoàn toàn hoa văn vẽ tay, lộ cốt rãnh tối sẫm.
   - Có 2-3 nhánh rễ cây tự nhiên, dọc sườn có vụn dăm men li ti.
2. [A3] Vết nứt mạng nhện hình sao do va đập điểm (Star Impact Crack):
   - Tâm va đập dập vỡ men lộ cốt gốm (đường kính 8-12mm).
   - 4-5 tia nứt nan hoa tỏa tròn ra xung quanh, uốn lượn và co dẹp theo mặt cong 3D.
"""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath("."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

class Vase3DSurfaceModel:
    def __init__(self, rgba_path: str):
        self.rgba = cv2.imread(rgba_path, cv2.IMREAD_UNCHANGED)
        if self.rgba is None or self.rgba.shape[2] != 4:
            raise ValueError(f"Không thể mở ảnh: {rgba_path}")
            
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
        self.top_y = row_indices[0] if len(row_indices) > 0 else 0
        self.bottom_y = row_indices[-1] if len(row_indices) > 0 else self.h
        vase_h_px = self.bottom_y - self.top_y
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
            k = np.ones(15) / 15.0
            self.radius[valid_y] = np.convolve(self.radius[valid_y], k, mode='same')
            self.xc[valid_y] = np.convolve(self.xc[valid_y], k, mode='same')

    def surface_to_camera(self, theta: float, y: float):
        iy = int(np.clip(y, 0, self.h - 1))
        r = self.radius[iy]
        c = self.xc[iy]
        if np.isnan(c) or r <= 5.0:
            return None, None, 0.0
        if abs(theta) >= np.pi / 2.02:
            return None, None, 0.0
        x_cam = c + r * np.sin(theta)
        cos_th = np.cos(theta)
        return x_cam, y, max(0.0, float(cos_th))


def apply_macro_crack_from_rim(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                               start_theta: float = -0.15,
                               length_mm: float = 85.0, base_angle_deg: float = 78.0):
    """
    [A1] VẾT NỨT KẾT CẤU LỚN XẺ TỪ VÀNH MIỆNG (Macro Rim Crack):
    - Khởi đầu ngay tại mép miệng bình (top_y) do va đập miệng.
    - Xẻ sâu xuống cổ và vai bình, cắt đứt hoàn toàn nét vẽ men hoa văn.
    - Rãnh nứt toác rộng (2.5 - 4.5px ở miệng, hẹp dần xuống 1.5px ở thân).
    - Có 2 nhánh phụ rễ cây tách ra ở đoạn giữa.
    - Đáy rãnh tối sẫm do hốc lún sâu, sườn đón sáng có viền men thủy tinh bắt sáng chói 1px.
    """
    out = canvas.copy().astype(np.float32)
    start_y = geo.top_y + 4 # Bắt đầu ngay mép miệng bình
    
    branches = [
        # (theta, y, cur_angle, remaining_len_mm, total_len_mm, base_thick, is_main)
        (start_theta, float(start_y), base_angle_deg, length_mm, length_mm, 3.8, True)
    ]
    
    all_cam_pts = []
    branch_draw_data = []
    
    while branches:
        c_th, c_y, cur_ang, rem_l, tot_l, cur_thick, is_main = branches.pop(0)
        pts = []
        step_mm = 1.0
        
        while rem_l > 0:
            rem_l -= step_mm
            iy = int(np.clip(c_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(c_th) >= np.pi / 2.05:
                break
                
            # ĐỨT GÃY GIÒN: Gập góc nhọn tự nhiên
            cur_ang += np.random.choice([-15, -8, 0, 8, 15]) + np.random.uniform(-4, 4)
            cur_ang = cur_ang * 0.85 + base_angle_deg * 0.15
            rad = np.radians(cur_ang)
            
            step_px = step_mm * geo.px_per_mm
            d_th = (step_px * np.sin(rad)) / r
            c_th += d_th
            c_y += step_px * np.cos(rad)
            
            prog = 1.0 - (rem_l / max(0.1, tot_l))
            xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    # Độ rộng rãnh hẹp dần từ miệng xuống: miệng 3.8px -> đáy 1.5px
                    w_prog = cur_thick * (1.0 - prog * 0.6)
                    pts.append((float(xc), float(yc), float(cos_th), float(prog), float(w_prog), is_main))
                    all_cam_pts.append((int(xc), int(yc)))
                    
            # Tách 2 nhánh phụ rễ cây
            if is_main and (0.35 < prog < 0.45 or 0.60 < prog < 0.70) and np.random.rand() < 0.12 and len(branches) < 2:
                fork_ang = cur_ang + np.random.choice([-48, 52])
                b_len = float(np.random.uniform(16.0, 28.0))
                branches.append((c_th, c_y, fork_ang, b_len, b_len, max(1.5, cur_thick * 0.6), False))
                
        if len(pts) > 3:
            branch_draw_data.append(pts)

    if not branch_draw_data:
        return canvas, None

    # Vẽ rãnh nứt toác lớn có hốc lún vật lý
    for pts in branch_draw_data:
        for i in range(len(pts) - 1):
            p1 = (int(round(pts[i][0])), int(round(pts[i][1])))
            p2 = (int(round(pts[i+1][0])), int(round(pts[i+1][1])))
            cos_th = pts[i][2]
            prog = pts[i][3]
            w_px = max(1, int(round(pts[i][4] * max(cos_th, 0.4))))
            is_main = pts[i][5]
            
            # Đáy rãnh nứt tối sẫm do đổ bóng hốc sâu (Ambient Occlusion)
            # Màu bùn gốm / rãnh nứt sâu (RGB 28, 30, 32)
            cv2.line(out, p1, p2, (28.0, 30.0, 32.0), thickness=w_px, lineType=cv2.LINE_AA)
            
            # Viền đón sáng men thủy tinh sắc lẹm bên sườn hướng sáng
            hl_p1 = (p1[0] + 1, p1[1] - 1)
            hl_p2 = (p2[0] + 1, p2[1] - 1)
            if 0 <= hl_p1[0] < geo.w and 0 <= hl_p1[1] < geo.h and geo.mask[hl_p1[1], hl_p1[0]] > 0:
                cv2.line(out, hl_p1, hl_p2, (255.0, 255.0, 250.0), thickness=1, lineType=cv2.LINE_AA)
                
            # Mẻ dăm vi mô dọc mép rãnh (micro-spalling của nứt vỡ lớn)
            if np.random.rand() < 0.22:
                spall_x = p1[0] + np.random.choice([-1, 1, 2])
                spall_y = p1[1] + np.random.choice([-1, 1])
                if 0 <= spall_x < geo.w and 0 <= spall_y < geo.h and geo.mask[spall_y, spall_x] > 0:
                    cv2.circle(out, (spall_x, spall_y), radius=np.random.randint(1, 3), color=(185.0, 192.0, 195.0), thickness=-1)

    arr = np.array(all_cam_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    bbox = (int(bx), int(by), int(bx2 - bx), int(by2 - by))
    
    return np.clip(out, 0, 255).astype(np.uint8), bbox


def apply_star_impact_crack(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                            center_theta: float = 0.08, center_y: int = 330,
                            crater_r_mm: float = 5.0, ray_len_mm: float = 35.0):
    """
    [A3] VẾT NỨT MẠNG NHỆN HÌNH SAO DO VA ĐẬP ĐIỂM (Star Impact Fracture):
    - Tâm va đập: Vùng dập vỡ men hình oval nhỏ (đường kính ~8-10mm), men bị nghiền vụn lộ cốt gốm ngà ráp.
    - 4 đến 5 tia nứt nan hoa tỏa tròn ra xung quanh, gập góc ziczac, uốn lượn và co dẹp theo mặt cong 3D.
    - Bắt sáng khúc xạ men thủy tinh tỏa tròn theo các nan hoa.
    """
    xc, yc, cos_th = geo.surface_to_camera(center_theta, center_y)
    if xc is None or geo.mask[int(yc), int(xc)] == 0:
        return canvas, None
        
    out = canvas.copy().astype(np.float32)
    all_cam_pts = [(int(xc), int(yc))]
    
    # 1. TÂM VA ĐẬP (Crater): Men bị nghiền nát lộ cốt gốm
    r_px = crater_r_mm * geo.px_per_mm
    rx = max(3.0, r_px * cos_th)
    ry = r_px
    
    # Đa giác dập nát men không đều
    num_pts = 10
    angles = np.linspace(0, 2 * np.pi, num_pts, endpoint=False)
    poly = []
    np.random.seed(456)
    for a in angles:
        j = np.random.uniform(0.7, 1.3)
        px = int(round(xc + rx * np.cos(a) * j))
        py = int(round(yc + ry * np.sin(a) * j))
        poly.append([px, py])
        all_cam_pts.append((px, py))
    poly_arr = np.array(poly, dtype=np.int32)
    
    # Vẽ lõi dập vỡ
    crater_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.fillPoly(crater_mask, [poly_arr], 255)
    crater_mask = cv2.bitwise_and(crater_mask, geo.mask)
    
    # Màu cốt gốm dập vỡ thô nhám
    biscuit_c = np.array([182.0, 188.0, 195.0])
    locs = np.where(crater_mask > 0)
    for yp, xp in zip(locs[0], locs[1]):
        dist = np.hypot((xp - xc) / max(1.0, rx), (yp - yc) / max(1.0, ry))
        # Hốc tâm tối sẫm do gốm bị nghiền sâu
        dark_factor = 1.0 - 0.45 * (1.0 - min(1.0, dist))
        noise = np.random.uniform(-5, 5)
        out[yp, xp] = np.clip(biscuit_c * dark_factor + noise, 0, 255)
        
    cv2.polylines(out, [poly_arr], isClosed=True, color=(35.0, 35.0, 38.0), thickness=1, lineType=cv2.LINE_AA)
    
    # 2. CÁC TIA NỨT NAN HOA TỎA TRÒN (4-5 tia)
    ray_angles = [25.0, 95.0, 165.0, 240.0, 315.0]
    for r_ang in ray_angles:
        curr_th = center_theta
        curr_y = float(center_y)
        rem_l = float(np.random.uniform(ray_len_mm * 0.7, ray_len_mm * 1.2))
        tot_l = rem_l
        c_ang = r_ang + np.random.uniform(-10, 10)
        
        pts = []
        step_mm = 0.8
        while rem_l > 0:
            rem_l -= step_mm
            iy = int(np.clip(curr_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(curr_th) >= np.pi / 2.05:
                break
                
            c_ang += np.random.choice([-15, -8, 0, 8, 15]) + np.random.uniform(-3, 3)
            rad = np.radians(c_ang)
            
            step_px = step_mm * geo.px_per_mm
            d_th = (step_px * np.sin(rad)) / r
            curr_th += d_th
            curr_y += step_px * np.cos(rad)
            
            x_c, y_c, cos_t = geo.surface_to_camera(curr_th, curr_y)
            if x_c is not None and 0 <= x_c < geo.w and 0 <= y_c < geo.h:
                if geo.mask[int(y_c), int(x_c)] > 0:
                    prog = 1.0 - (rem_l / max(0.1, tot_l))
                    pts.append((int(round(x_c)), int(round(y_c)), cos_t, prog))
                    all_cam_pts.append((int(round(x_c)), int(round(y_c))))
                    
        # Vẽ tia nan hoa
        if len(pts) > 2:
            for k in range(len(pts) - 1):
                p1 = (pts[k][0], pts[k][1])
                p2 = (pts[k+1][0], pts[k+1][1])
                c_t = pts[k][2]
                prog = pts[k][3]
                fade = 1.0 - prog # Tia nứt nhọn dần ra xa
                
                # Rãnh nứt vi mô
                cv2.line(out, p1, p2, (38.0, 40.0, 42.0), thickness=1, lineType=cv2.LINE_AA)
                # Viền bắt sáng phản xạ men thủy tinh
                if np.random.rand() < 0.65:
                    hl_p1 = (p1[0] + 1, p1[1])
                    hl_p2 = (p2[0] + 1, p2[1])
                    if 0 <= hl_p1[0] < geo.w and 0 <= hl_p1[1] < geo.h and geo.mask[hl_p1[1], hl_p1[0]] > 0:
                        cv2.line(out, hl_p1, hl_p2, (250.0, 250.0, 245.0), thickness=1, lineType=cv2.LINE_AA)

    arr = np.array(all_cam_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    bbox = (int(bx), int(by), int(bx2 - bx), int(by2 - by))
    
    return np.clip(out, 0, 255).astype(np.uint8), bbox


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[GROUP 1 REMAINING] Đang nạp bình {target_vase}...")
    geo = Vase3DSurfaceModel(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(888)

    # 1. Cấy [A1] Nứt kết cấu lớn xẻ từ miệng bình ăn sâu xuống cổ và thân
    print("[GROUP 1] Đang cấy [A1] Vết nứt lớn xẻ từ miệng bình ăn sâu xuống thân...")
    canvas_a1, bbox_a1 = apply_macro_crack_from_rim(
        geo, clean_canvas,
        start_theta=-0.15,
        length_mm=85.0,
        base_angle_deg=18.0  # Hướng xẻ dọc từ vành miệng ăn sâu xuống cổ/thân
    )

    # 2. Cấy [A3] Vết nứt mạng nhện hình sao va đập điểm
    print("[GROUP 1] Đang cấy [A3] Vết nứt hình sao do va đập điểm...")
    canvas_a3, bbox_a3 = apply_star_impact_crack(
        geo, clean_canvas,
        center_theta=0.12,
        center_y=int(geo.h * 0.42),
        crater_r_mm=4.5,
        ray_len_mm=36.0
    )

    # 3. Kết hợp cả Nhóm 1 lên 1 bình (A1 nứt miệng + A2 rạn men thân + A3 va đập sao)
    print("[GROUP 1] Đang tạo ảnh tổng hợp toàn bộ Nhóm 1 (A1 + A2 + A3)...")
    from training.experiments.photorealistic_crack_3d_conforming import apply_true_3d_conforming_crack
    canvas_all, _ = apply_true_3d_conforming_crack(geo, canvas_a1, start_theta=0.18, start_y=int(geo.h * 0.35), length_mm=48.0)
    canvas_all, _ = apply_star_impact_crack(geo, canvas_all, center_theta=-0.25, center_y=int(geo.h * 0.50), crater_r_mm=4.0, ray_len_mm=30.0)

    exp_dir = "training/experiments/verify_group1_complete"
    os.makedirs(exp_dir, exist_ok=True)

    cv2.imwrite(os.path.join(exp_dir, "vase_all_group1_cracks.png"), canvas_all)

    # Cắt crop cực cận cảnh A1 (Nứt miệng)
    bx, by, bw, bh = bbox_a1
    pad = 25
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
    crop_clean_a1 = clean_canvas[y1:y2, x1:x2].copy()
    crop_a1 = canvas_a1[y1:y2, x1:x2].copy()
    comp_a1 = np.hstack([crop_clean_a1, crop_a1])
    cv2.putText(comp_a1, "Mieng Binh Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comp_a1, "[A1] Nut Toac Tu Vanh Mieng Xuong", (crop_clean_a1.shape[1] + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(exp_dir, "crop_A1_macro_rim_crack.png"), comp_a1)

    # Cắt crop cực cận cảnh A3 (Nứt sao va đập)
    bx, by, bw, bh = bbox_a3
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
    crop_clean_a3 = clean_canvas[y1:y2, x1:x2].copy()
    crop_a3 = canvas_a3[y1:y2, x1:x2].copy()
    comp_a3 = np.hstack([crop_clean_a3, crop_a3])
    cv2.putText(comp_a3, "Than Binh Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comp_a3, "[A3] Nut Mang Nhen Hinh Sao", (crop_clean_a3.shape[1] + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(exp_dir, "crop_A3_star_impact.png"), comp_a3)

    print("[DONE] Đã xuất xong toàn bộ ảnh kiểm định Nhóm 1!")

if __name__ == "__main__":
    main()
