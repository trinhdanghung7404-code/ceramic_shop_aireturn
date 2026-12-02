"""
Chuẩn hóa hoàn thiện Nhóm 2: SỨT MẺ (CHIP) - Chuẩn cơ học vật lý 100%:
1. LOẠI BỎ HOÀN TOÀN:
   - Dạng 1A (Mẻ vát gờ trước gây khó nhìn).
   - Dạng B3 (Cào cấn bị trùng lặp thị giác với B2 và dễ gây nhiễu đặc trưng với Crack).
2. CHỐT 2 DẠNG SỨT MẺ CHUẨN MỰC:
   - [Dạng 1]: Mẻ góc mép viền lộ độ dày thành gốm (Edge Corner Notch with 3D Wall Thickness):
     + Áp dụng tại Mép vành miệng (Rim) hoặc Mép chân đế (Base Foot).
     + Cắn khuyết đường bao silhouette bên sườn, thể hiện rõ mặt cắt ngang thành gốm dày 3.2mm.
   - [Dạng 2]: Tróc mảng men mặt cong thân bình (Body Surface Spall):
     + Bong mảng men 0.4mm trên thân cong, bóc bay hoa văn lộ xương gốm mờ ráp, uốn 3D theo góc nhìn.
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


def apply_edge_corner_chip(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                           loc: str = "rim_left",
                           notch_r_mm: float = 6.5, wall_thick_mm: float = 3.2):
    """
    [DẠNG 1]: MẺ GÓC MÉP VIỀN BIÊN (EDGE CORNER CHIP WITH 3D WALL THICKNESS):
    - Khuyết góc bo ngoài vành miệng hoặc mép chân đế.
    - Cắt khuyết đường bao silhouette ra ngoài không gian.
    - Thể hiện rõ MẶT CẮT THÀNH GỐM dày 3.2mm (xương gốm ngà mờ ráp, có bóng đổ thành trong).
    """
    out = canvas.copy().astype(np.float32)
    defect_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    
    px_per_mm = geo.px_per_mm
    r_px = int(notch_r_mm * px_per_mm)
    thick_px = int(wall_thick_mm * px_per_mm)
    
    if loc == "rim_left":
        corner_y = geo.top_y + 19
        corner_x = int(geo.xc[corner_y] - geo.radius[corner_y] + 2)
        outward_dir = np.array([-1.0, -0.3])
    elif loc == "rim_right":
        corner_y = geo.top_y + 19
        corner_x = int(geo.xc[corner_y] + geo.radius[corner_y] - 2)
        outward_dir = np.array([1.0, -0.3])
    else: # foot_left
        corner_y = geo.bottom_y - 25
        corner_x = int(geo.xc[corner_y] - geo.radius[corner_y] + 3)
        outward_dir = np.array([-1.0, 0.4])
        
    outward_dir /= np.linalg.norm(outward_dir)
    
    # 1. Tạo hình học vết mẻ bất quy tắc (Jagged conchoidal bite)
    n_pts = 16
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    pts = []
    for a in angles:
        r_noise = 1.0 + np.random.uniform(-0.16, 0.16)
        px = int(corner_x + r_px * np.cos(a) * r_noise)
        py = int(corner_y + r_px * np.sin(a) * r_noise)
        pts.append([px, py])
        
    notch_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.fillPoly(notch_mask, [np.array(pts, dtype=np.int32)], 255)
    
    # 2. Vùng khuyết vỡ văng hẳn ra ngoài không gian (cắt contour silhouette)
    void_center_x = int(corner_x + outward_dir[0] * (thick_px * 0.7))
    void_center_y = int(corner_y + outward_dir[1] * (thick_px * 0.7))
    void_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.circle(void_mask, (void_center_x, void_center_y), int(r_px * 0.85), 255, -1)
    
    outer_void = (void_mask > 0) & (geo.mask > 0)
    out[outer_void] = [128.0, 128.0, 128.0] # Trả về nền xám ngoài
    defect_mask[outer_void] = 255
    
    # 3. Mặt cắt gãy xương gốm 3D (Fracture Facet showing ceramic wall thickness)
    facet_mask = (notch_mask > 0) & (geo.mask > 0) & (~outer_void)
    
    light_dir = np.array([-0.6, -0.8], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    
    for py, px in zip(*np.where(facet_mask)):
        dx = (px - corner_x) / max(1.0, r_px)
        dy = (py - corner_y) / max(1.0, r_px)
        dist = np.sqrt(dx*dx + dy*dy)
        
        # Vân sóng vỡ vỏ sò trên mặt cắt
        ripple = np.sin(dist * 16.0) * 5.5
        roughness = np.random.uniform(-3.5, 3.5)
        
        # Màu xương gốm đất nung ngà mờ
        b_val = np.clip(210.0 + ripple + roughness, 185, 235)
        g_val = np.clip(216.0 + ripple + roughness, 190, 240)
        r_val = np.clip(220.0 + ripple + roughness, 195, 245)
        
        # Đổ bóng 3D mặt cắt thành gốm
        pt_vec = np.array([dx, dy], dtype=np.float32)
        dot_l = np.dot(pt_vec, light_dir)
        shadow_fac = max(0.65, 0.88 + dot_l * 0.25)
        b_val *= shadow_fac
        g_val *= shadow_fac
        r_val *= shadow_fac
        
        out[py, px] = [b_val, g_val, r_val]
        defect_mask[py, px] = 255
        
    # 4. Viền men dập tán xạ trắng dọc theo mép men lành
    dilated = cv2.dilate(notch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fringe = (dilated > 0) & (notch_mask == 0) & (geo.mask > 0)
    out[fringe] = np.clip(out[fringe] * 0.4 + np.array([245.0, 248.0, 252.0]) * 0.6, 0, 255)
    defect_mask[fringe] = 255
    
    arr_pts = np.where(defect_mask > 0)
    if len(arr_pts[0]) > 0:
        bx = int(arr_pts[1].min() - 4)
        by = int(arr_pts[0].min() - 4)
        bw = int(arr_pts[1].max() - arr_pts[1].min() + 8)
        bh = int(arr_pts[0].max() - arr_pts[0].min() + 8)
        bbox = [max(0, bx), max(0, by), bw, bh]
    else:
        bbox = [corner_x - r_px, corner_y - r_px, r_px * 2, r_px * 2]
        
    return np.clip(out, 0, 255).astype(np.uint8), defect_mask, bbox


def apply_surface_spall(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                        center_theta: float = 0.14, center_y_ratio: float = 0.40,
                        spall_w_mm: float = 16.0, spall_h_mm: float = 12.0):
    """
    [DẠNG 2]: TRÓC VẢY MEN MẶT CONG THÂN BÌNH:
    - Bong mảng men ngoài 0.4mm để lộ xương gốm đất nung mờ ráp (matte biscuit body).
    - Mất lớp men bóng và hoa văn ở vùng tróc.
    - Uốn cong 3D theo góc nhìn (foreshortening), có bóng đổ thành hốc men và viền men kính bắt sáng.
    """
    out = canvas.copy()
    defect_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    
    cy = int(geo.h * center_y_ratio)
    xc, yc, cos_th = geo.surface_to_camera(center_theta, cy)
    if xc is None or cos_th < 0.2:
        return canvas, defect_mask, None
        
    rx_px = int(spall_w_mm * 0.5 * geo.px_per_mm * cos_th)
    ry_px = int(spall_h_mm * 0.5 * geo.px_per_mm)
    
    spall_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    n_verts = 14
    angles = np.linspace(0, 2 * np.pi, n_verts, endpoint=False)
    pts = []
    for a in angles:
        r_noise = 1.0 + np.random.uniform(-0.24, 0.24)
        px = int(xc + rx_px * np.cos(a) * r_noise)
        py = int(yc + ry_px * np.sin(a) * r_noise)
        pts.append([px, py])
    cv2.fillPoly(spall_mask, [np.array(pts, dtype=np.int32)], 255)
    spall_mask = cv2.bitwise_and(spall_mask, geo.mask)
    
    y_coords, x_coords = np.where(spall_mask > 0)
    if len(y_coords) == 0:
        return canvas, defect_mask, None
        
    for py, px in zip(y_coords, x_coords):
        dx = (px - xc) / max(1.0, rx_px)
        dy = (py - yc) / max(1.0, ry_px)
        dist = np.sqrt(dx*dx + dy*dy)
        
        ripple = np.sin(dist * 14.0 + dx * 3.0) * 5.5
        roughness = np.random.uniform(-4.0, 4.0)
        
        b_val = np.clip(210.0 + ripple + roughness, 195, 230)
        g_val = np.clip(216.0 + ripple + roughness, 200, 235)
        r_val = np.clip(220.0 + ripple + roughness, 205, 240)
        
        out[py, px] = [int(b_val), int(g_val), int(r_val)]
        defect_mask[py, px] = 255
        
    # Loại bỏ hoàn toàn viền đen bóng đổ giả tạo:
    # Men gốm chỉ dày ~0.3mm nên mép vỡ không thể tạo bóng đen đậm như vẽ viền.
    # Thay bằng viền bột men trắng tán xạ vi mô 1px ở mép ngoài
    eroded = cv2.erode(spall_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    rim = (spall_mask > 0) & (eroded == 0)
    out[rim] = np.clip(out[rim].astype(np.float32) * 0.6 + np.array([245.0, 248.0, 252.0]) * 0.4, 0, 255).astype(np.uint8)
    defect_mask[rim] = 255

    bx = int(xc - rx_px * 1.25)
    by = int(yc - ry_px * 1.25)
    bw = int(rx_px * 2.5)
    bh = int(ry_px * 2.5)
    bbox = [max(0, bx), max(0, by), bw, bh]
    return out, defect_mask, bbox


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[FINAL GROUP 2] Nạp bình {target_vase}...")
    geo = Vase3DSurfaceModel(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(999)

    # 1. Cấy Dạng 1: Mẻ góc vành miệng trái (Rim Edge Notch)
    print("[1/3] Cấy Dạng 1: Mẻ góc vành miệng trái (Có độ dày thành 3D)...")
    c_rim, m_rim, bb_rim = apply_edge_corner_chip(geo, clean_canvas, loc="rim_left", notch_r_mm=6.5, wall_thick_mm=3.2)

    # 2. Cấy Dạng 1 (Biến thể chân đế): Mẻ gờ chân đế trái (Base Foot Notch)
    print("[2/3] Cấy Dạng 1 (Biến thể): Mẻ gờ chân đế (Có độ dày thành 3D)...")
    c_foot, m_foot, bb_foot = apply_edge_corner_chip(geo, clean_canvas, loc="foot_left", notch_r_mm=7.0, wall_thick_mm=3.5)

    # 3. Cấy Dạng 2: Tróc vảy men thân cong (Body Surface Spall)
    print("[3/3] Cấy Dạng 2: Tróc vảy men thân cong (Bóc hoa văn, uốn 3D)...")
    c_spall, m_spall, bb_spall = apply_surface_spall(geo, clean_canvas, center_theta=0.15, center_y_ratio=0.40, spall_w_mm=16.0, spall_h_mm=12.0)

    brain_dir = "C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32"
    os.makedirs(brain_dir, exist_ok=True)

    # Cấy cả 3 biến thể lên 1 bình toàn cảnh
    c_all = clean_canvas.copy()
    c_all, _, _ = apply_edge_corner_chip(geo, c_all, loc="rim_left", notch_r_mm=6.5, wall_thick_mm=3.2)
    c_all, _, _ = apply_edge_corner_chip(geo, c_all, loc="foot_left", notch_r_mm=7.0, wall_thick_mm=3.5)
    c_all, _, _ = apply_surface_spall(geo, c_all, center_theta=0.15, center_y_ratio=0.40, spall_w_mm=16.0, spall_h_mm=12.0)
    cv2.imwrite(os.path.join(brain_dir, "vase_all_group2_final.png"), c_all)

    # Tạo bảng đối chiếu chất lượng cao (2x Lanczos)
    def make_panel(clean, def_img, bbox, title, pad_x=55, pad_y=45):
        bx, by, bw, bh = bbox
        y1, y2 = max(0, by - pad_y), min(clean.shape[0], by + bh + pad_y)
        x1, x2 = max(0, bx - pad_x), min(clean.shape[1], bx + bw + pad_x)
        p_clean = clean[y1:y2, x1:x2].copy()
        p_def = def_img[y1:y2, x1:x2].copy()
        comp = np.hstack([p_clean, p_def])
        comp = cv2.resize(comp, (comp.shape[1]*2, comp.shape[0]*2), interpolation=cv2.INTER_LANCZOS4)
        banner = np.zeros((32, comp.shape[1], 3), dtype=np.uint8)
        cv2.putText(banner, f"GOC (LEFT) vs {title} (RIGHT)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([banner, comp])

    p1 = make_panel(clean_canvas, c_rim, bb_rim, "DANG 1: ME GOC VANH MIENG (3D WALL THICKNESS)", pad_x=50, pad_y=40)
    p2 = make_panel(clean_canvas, c_foot, bb_foot, "DANG 1 (BIEN THE): ME GO CHAN DE (FOOT NOTCH)", pad_x=50, pad_y=40)
    p3 = make_panel(clean_canvas, c_spall, bb_spall, "DANG 2: TROC VAY MEN THAN CONG (3D SURFACE SPALL)", pad_x=55, pad_y=45)

    max_w = max(p1.shape[1], p2.shape[1], p3.shape[1])
    def pad_w(p, target_w):
        if p.shape[1] < target_w:
            pad_right = np.full((p.shape[0], target_w - p.shape[1], 3), 30, dtype=np.uint8)
            return np.hstack([p, pad_right])
        return p

    p1 = pad_w(p1, max_w)
    p2 = pad_w(p2, max_w)
    p3 = pad_w(p3, max_w)

    div = np.full((8, max_w, 3), 50, dtype=np.uint8)
    board = np.vstack([p1, div, p2, div, p3])

    board_path = os.path.join(brain_dir, "final_group2_chips_board.png")
    cv2.imwrite(board_path, board)
    print(f"[DONE] Đã lưu bảng chuẩn hóa Nhóm 2 tại: {board_path}")


if __name__ == "__main__":
    main()
