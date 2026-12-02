"""
Thử nghiệm Nhóm 3: Ố BẨN & VẾT BÁM (STAIN & RESIDUE) - Chuẩn quang học men gốm 100%:
Thử nghiệm các dải màu sắc và hình thái chất bẩn thực tế:
1. [Màu 1 - Nâu cánh gián / Ố trà, cà phê]: Loang lổ tự nhiên, viền loang hữu cơ (Organic Fluid Stain).
2. [Màu 2 - Mực xanh dương / Bút dạ kiểm kho]: Nét cọ bán trong suốt vẽ đè lên men và hoa văn (Marker Blue).
3. [Màu 3 - Mực đỏ / Bút dạ đánh dấu lỗi]: Nét gạch/khoanh màu đỏ bán trong suốt (Marker Red).
4. [Màu 4 - Vệt bẩn xám đen / Cọ quẹt dầu mỡ bìa carton]: Vệt quẹt mờ ngón tay / bụi bẩn (Grime / Smudge).
"""

import os
import sys
import cv2
import numpy as np

BASE_DIR = "C:/Users/Admin/Documents/Module4_AIReturn"
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)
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
        self.px_per_mm = float(vase_h_px) / 350.0
        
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
            pad_w = 7
            self.radius[valid_y] = np.convolve(np.pad(self.radius[valid_y], pad_w, mode='edge'), k, mode='valid')
            self.xc[valid_y] = np.convolve(np.pad(self.xc[valid_y], pad_w, mode='edge'), k, mode='valid')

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


def apply_tea_coffee_stain(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                           center_theta: float = 0.12, center_y_ratio: float = 0.55,
                           size_mm: float = 22.0):
    """
    [Màu 1]: Ố NÂU CÁNH GIÁN (Trà / Cà phê) - Hiệu ứng Coffee-ring:
    - Nước trà loang bám trên mặt men bóng.
    - Màu nâu vàng/nâu cánh gián [35, 75, 125], viền ngoài đọng cặn đậm hơn lòng trong.
    - Bán trong suốt, vẫn nhìn thấy mờ hoa văn bên dưới lớp ố.
    """
    out = canvas.copy().astype(np.float32)
    cy = int(geo.h * center_y_ratio)
    xc, yc, cos_th = geo.surface_to_camera(center_theta, cy)
    if xc is None:
        return canvas, None, None
        
    rx_px = int(size_mm * 0.5 * geo.px_per_mm * cos_th)
    ry_px = int(size_mm * 0.45 * geo.px_per_mm)
    
    # 1. Tạo mặt nạ giọt loang hữu cơ (Organic blob)
    blob = np.zeros((geo.h, geo.w), dtype=np.float32)
    n_pts = 16
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    pts = []
    for a in angles:
        r_noise = 1.0 + np.random.uniform(-0.25, 0.25)
        px = int(xc + rx_px * np.cos(a) * r_noise)
        py = int(yc + ry_px * np.sin(a) * r_noise)
        pts.append([px, py])
    poly_arr = np.array(pts, dtype=np.int32)
    cv2.fillPoly(blob, [poly_arr], 1.0)
    blob = cv2.GaussianBlur(blob, (15, 15), 0)
    blob[geo.mask == 0] = 0.0
    
    # 2. Coffee-ring effect: viền ngoài đậm hơn lòng trong
    eroded = cv2.erode(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ring = np.clip(blob - eroded * 0.65, 0.0, 1.0)
    
    # Độ đậm tổng thể
    alpha_blend = np.clip(ring * 0.72 + blob * 0.25, 0.0, 0.85)
    
    # Màu nâu cánh gián BGR: [35, 75, 130] (nâu vàng hổ phách)
    tea_color = np.array([35.0, 75.0, 130.0], dtype=np.float32)
    
    for c in range(3):
        out[:, :, c] = out[:, :, c] * (1.0 - alpha_blend) + tea_color[c] * alpha_blend
        
    defect_mask = (alpha_blend > 0.12).astype(np.uint8) * 255
    defect_mask[geo.mask == 0] = 0
    
    arr_pts = np.where(defect_mask > 0)
    if len(arr_pts[0]) > 0:
        bx = int(arr_pts[1].min() - 4)
        by = int(arr_pts[0].min() - 4)
        bw = int(arr_pts[1].max() - arr_pts[1].min() + 8)
        bh = int(arr_pts[0].max() - arr_pts[0].min() + 8)
        bbox = [max(0, bx), max(0, by), bw, bh]
    else:
        bbox = [int(xc - rx_px), int(yc - ry_px), int(rx_px * 2), int(ry_px * 2)]
        
    return np.clip(out, 0, 255).astype(np.uint8), defect_mask, bbox


def apply_marker_stroke(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                        color_type: str = "blue",
                        center_theta: float = -0.15, center_y_ratio: float = 0.38):
    """
    [Màu 2 & 3]: VẾT BÚT LÔNG DẦU (Marker Pen Marks) - Xanh dương hoặc Đỏ:
    - Nét bút vẽ nguệch ngoạc / khoanh tròn đánh dấu kiểm hàng.
    - Màu mực dầu bán trong suốt (semi-transparent), đè lên hoa văn nhưng không xóa mất hoa văn.
    - Có độ đậm nhạt theo hành trình nét bút (tì ngòi bút).
    """
    out = canvas.copy().astype(np.float32)
    cy = int(geo.h * center_y_ratio)
    xc, yc, cos_th = geo.surface_to_camera(center_theta, cy)
    if xc is None:
        return canvas, None, None
        
    if color_type == "blue":
        ink_color = np.array([170.0, 60.0, 25.0], dtype=np.float32) # Xanh dương đậm mực bút dạ
        max_alpha = 0.80
    elif color_type == "red":
        ink_color = np.array([25.0, 30.0, 205.0], dtype=np.float32) # Đỏ tươi bút lông
        max_alpha = 0.82
    else: # black
        ink_color = np.array([30.0, 32.0, 35.0], dtype=np.float32)
        max_alpha = 0.85
        
    # Tạo đường cong nét bút kiểm kho (hình vòng cung hoặc dấu gạch kiểm tra)
    path_mask = np.zeros((geo.h, geo.w), dtype=np.float32)
    
    # Tạo chuỗi điểm nét bút
    pts = []
    n_steps = 25
    r_px = int(14.0 * geo.px_per_mm)
    start_ang = float(np.random.uniform(-np.pi, 0))
    for t in range(n_steps):
        frac = t / float(n_steps)
        ang = start_ang + frac * 2.2 * np.pi
        rad = r_px * (0.8 + 0.3 * np.sin(frac * np.pi))
        px = int(xc + rad * np.cos(ang) * cos_th)
        py = int(yc + rad * np.sin(ang) * 0.75 + frac * 15.0)
        pts.append((px, py))
        
    # Vẽ nét bút dày 2.5 - 3.5mm
    pen_w_px = max(3, int(2.8 * geo.px_per_mm))
    for i in range(len(pts) - 1):
        p1, p2 = pts[i], pts[i+1]
        prog = i / float(len(pts) - 1)
        # Nét bút hơi thon dần về cuối
        w_cur = max(2, int(pen_w_px * (1.1 - 0.3 * prog)))
        cv2.line(path_mask, p1, p2, 1.0, thickness=w_cur, lineType=cv2.LINE_AA)
        
    path_mask = cv2.GaussianBlur(path_mask, (3, 3), 0)
    path_mask[geo.mask == 0] = 0.0
    
    alpha_blend = np.clip(path_mask * max_alpha, 0.0, 1.0)
    for c in range(3):
        out[:, :, c] = out[:, :, c] * (1.0 - alpha_blend) + ink_color[c] * alpha_blend
        
    defect_mask = (alpha_blend > 0.15).astype(np.uint8) * 255
    defect_mask[geo.mask == 0] = 0
    
    arr_pts = np.where(defect_mask > 0)
    if len(arr_pts[0]) > 0:
        bx = int(arr_pts[1].min() - 4)
        by = int(arr_pts[0].min() - 4)
        bw = int(arr_pts[1].max() - arr_pts[1].min() + 8)
        bh = int(arr_pts[0].max() - arr_pts[0].min() + 8)
        bbox = [max(0, bx), max(0, by), bw, bh]
    else:
        bbox = [int(xc - 20), int(yc - 20), 40, 40]
        
    return np.clip(out, 0, 255).astype(np.uint8), defect_mask, bbox


def apply_grime_smudge(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                       center_theta: float = -0.05, center_y_ratio: float = 0.68,
                       size_mm: float = 26.0):
    """
    [Màu 4]: VỆT QUẸT BẨN / BỤI DẦU (Grime Smudge):
    - Khách chạm tay dơ, dầu mỡ hoặc cọ xát với bụi bẩn thùng carton.
    - Màu xám đen đục [65, 70, 75], có sọc ma sát vuốt ngang (directional streaks).
    - Độ đục mờ vừa phải.
    """
    out = canvas.copy().astype(np.float32)
    cy = int(geo.h * center_y_ratio)
    xc, yc, cos_th = geo.surface_to_camera(center_theta, cy)
    if xc is None:
        return canvas, None, None
        
    rx_px = int(size_mm * 0.5 * geo.px_per_mm * cos_th)
    ry_px = int(size_mm * 0.35 * geo.px_per_mm)
    
    smudge = np.zeros((geo.h, geo.w), dtype=np.float32)
    cv2.ellipse(smudge, (int(xc), int(yc)), (rx_px, ry_px), 15, 0, 360, 1.0, -1)
    
    # Tạo sọc ma sát (streaks) theo hướng vuốt ngang
    noise = np.random.uniform(0.5, 1.0, (geo.h, geo.w)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (1, 15), 0) # Làm mờ theo phương dọc để tạo sọc ngang
    smudge = smudge * noise
    smudge = cv2.GaussianBlur(smudge, (11, 7), 0)
    smudge[geo.mask == 0] = 0.0
    
    alpha_blend = np.clip(smudge * 0.60, 0.0, 0.70)
    grime_color = np.array([55.0, 60.0, 65.0], dtype=np.float32) # Xám đen cặn bẩn
    
    for c in range(3):
        out[:, :, c] = out[:, :, c] * (1.0 - alpha_blend) + grime_color[c] * alpha_blend
        
    defect_mask = (alpha_blend > 0.12).astype(np.uint8) * 255
    defect_mask[geo.mask == 0] = 0
    
    arr_pts = np.where(defect_mask > 0)
    if len(arr_pts[0]) > 0:
        bx = int(arr_pts[1].min() - 4)
        by = int(arr_pts[0].min() - 4)
        bw = int(arr_pts[1].max() - arr_pts[1].min() + 8)
        bh = int(arr_pts[0].max() - arr_pts[0].min() + 8)
        bbox = [max(0, bx), max(0, by), bw, bh]
    else:
        bbox = [int(xc - rx_px), int(yc - ry_px), int(rx_px * 2), int(ry_px * 2)]
        
    return np.clip(out, 0, 255).astype(np.uint8), defect_mask, bbox


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[GROUP 3 STAINS] Nạp bình {target_vase}...")
    geo = Vase3DSurfaceModel(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(333)

    # 1. Cấy Màu 1: Ố nâu cánh gián (Trà / Cà phê / Dầu mỡ)
    print("[1/4] Cấy Màu 1: Ố nâu cánh gián (Coffee-ring effect)...")
    c_tea, m_tea, bb_tea = apply_tea_coffee_stain(geo, clean_canvas, center_theta=0.10, center_y_ratio=0.52, size_mm=22.0)

    # 2. Cấy Màu 2: Mực xanh dương (Bút dạ kiểm kho)
    print("[2/4] Cấy Màu 2: Mực bút dạ xanh dương (Marker Blue)...")
    c_blue, m_blue, bb_blue = apply_marker_stroke(geo, clean_canvas, color_type="blue", center_theta=-0.14, center_y_ratio=0.38)

    # 3. Cấy Màu 3: Mực đỏ tươi (Bút lông đánh dấu lỗi)
    print("[3/4] Cấy Màu 3: Mực bút lông đỏ (Marker Red)...")
    c_red, m_red, bb_red = apply_marker_stroke(geo, clean_canvas, color_type="red", center_theta=0.16, center_y_ratio=0.42)

    # 4. Cấy Màu 4: Vệt quẹt xám đen (Bụi bẩn carton / Dầu máy)
    print("[4/4] Cấy Màu 4: Vệt quẹt xám đen (Grime Smudge)...")
    c_grime, m_grime, bb_grime = apply_grime_smudge(geo, clean_canvas, center_theta=-0.08, center_y_ratio=0.68, size_mm=26.0)

    brain_dir = "C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32"
    os.makedirs(brain_dir, exist_ok=True)

    # Cấy cả 4 vết màu lên bình toàn cảnh
    c_all = clean_canvas.copy()
    c_all, _, _ = apply_tea_coffee_stain(geo, c_all, center_theta=0.10, center_y_ratio=0.52, size_mm=22.0)
    c_all, _, _ = apply_marker_stroke(geo, c_all, color_type="blue", center_theta=-0.14, center_y_ratio=0.38)
    c_all, _, _ = apply_marker_stroke(geo, c_all, color_type="red", center_theta=0.16, center_y_ratio=0.42)
    c_all, _, _ = apply_grime_smudge(geo, c_all, center_theta=-0.08, center_y_ratio=0.68, size_mm=26.0)
    cv2.imwrite(os.path.join(brain_dir, "vase_all_group3_stains.png"), c_all)

    # Tạo bảng đối chiếu 4 ô màu
    def make_panel(clean, def_img, bbox, title, pad_x=55, pad_y=45):
        bx, by, bw, bh = bbox
        y1, y2 = max(0, by - pad_y), min(clean.shape[0], by + bh + pad_y)
        x1, x2 = max(0, bx - pad_x), min(clean.shape[1], bx + bw + pad_x)
        p_clean = clean[y1:y2, x1:x2].copy()
        p_def = def_img[y1:y2, x1:x2].copy()
        comp = np.hstack([p_clean, p_def])
        comp = cv2.resize(comp, (comp.shape[1]*2, comp.shape[0]*2), interpolation=cv2.INTER_LANCZOS4)
        banner = np.zeros((32, comp.shape[1], 3), dtype=np.uint8)
        cv2.putText(banner, f"GOC (LEFT) vs {title} (RIGHT)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([banner, comp])

    p1 = make_panel(clean_canvas, c_tea, bb_tea, "MAU 1: O NAU CANH GIAN (TRA / CA PHE / DAU MO)")
    p2 = make_panel(clean_canvas, c_blue, bb_blue, "MAU 2: MUC XANH DUONG (BUT DA KIEM KHO)")
    p3 = make_panel(clean_canvas, c_red, bb_red, "MAU 3: MUC DO TUOI (BUT LONG DANH DAU)")
    p4 = make_panel(clean_canvas, c_grime, bb_grime, "MAU 4: VET QUET XAM DEN (BUI BAN CARTON / DAU MAY)")

    max_w = max(p1.shape[1], p2.shape[1], p3.shape[1], p4.shape[1])
    def pad_w(p, target_w):
        if p.shape[1] < target_w:
            pad_right = np.full((p.shape[0], target_w - p.shape[1], 3), 30, dtype=np.uint8)
            return np.hstack([p, pad_right])
        return p

    p1 = pad_w(p1, max_w)
    p2 = pad_w(p2, max_w)
    p3 = pad_w(p3, max_w)
    p4 = pad_w(p4, max_w)

    div = np.full((8, max_w, 3), 50, dtype=np.uint8)
    board = np.vstack([p1, div, p2, div, p3, div, p4])

    board_path = os.path.join(brain_dir, "group3_stains_4_colors_board.png")
    cv2.imwrite(board_path, board)
    print(f"[DONE] Đã lưu bảng thử nghiệm 4 màu Nhóm 3 tại: {board_path}")

    # Ghép toàn cảnh với bảng so sánh
    target_h = board.shape[0]
    target_w = int(c_all.shape[1] * target_h / c_all.shape[0])
    vase_scaled = cv2.resize(c_all, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    cv2.rectangle(vase_scaled, (0, 0), (target_w, 32), (20, 20, 20), -1)
    cv2.putText(vase_scaled, "TOAN CANH BINH B10 (NHOM 3: O BAN / LEM MAU)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

    unified = np.hstack([vase_scaled, np.full((target_h, 8, 3), 45, dtype=np.uint8), board])
    unified_path = os.path.join(brain_dir, "group3_stains_unified_board.png")
    cv2.imwrite(unified_path, unified)
    print(f"[DONE] Đã lưu bảng toàn cảnh Nhóm 3 tại: {unified_path}")


if __name__ == "__main__":
    main()
