"""
Thử nghiệm và kiểm chứng Nhóm 2: SỨT MẺ & TRẦY SÂU (CHIP & GOUGE) - Chuẩn vật lý gốm sứ 100%:
1. [B1] Sứt mẻ vành miệng (Rim Notch):
   - Mẻ vỡ vỏ sò (conchoidal fracture) ăn khuyết đường bao silhouette của miệng bình.
   - Lõi vỡ bóc lớp men màu, để lộ xương gốm đất nung mờ (matte biscuit porcelain), có vân sóng vỡ và gờ bóng đổ 3D.
2. [B2] Tróc vảy men mặt cong (Surface Spall / Flake):
   - Bong tách mảng men ngoài 0.4mm để lộ xương gốm mờ ráp bên dưới hoa văn vẽ tay.
   - Uốn theo độ cong 3D (foreshortening), có bóng đổ thành hốc men và viền men kính bắt sáng.
3. [B3] Cào cấn sứt sâu lộ xương (Deep Glaze Gouge):
   - Rãnh cào cơ học do vật cứng nhọn tì miết xé men ăn sâu vào xương gốm.
   - Đáy rãnh lộ màu xương gốm, có vân cày ma sát, bóng đổ thành rãnh và bột men trắng dập nát hai bên vai.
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
                
        # Làm mịn với padding biên edge để bảo toàn chính xác tâm và bán kính tại vành miệng/đế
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


def apply_rim_notch(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                    start_theta: float = -0.15,
                    notch_w_mm: float = 14.0, notch_depth_mm: float = 7.0):
    """
    [B1] SỨT MẺ VÀNH MIỆNG / GỜ ĐẾ:
    - Vết vỡ vỏ sò cắn lõm vào mép vành.
    - Cắt khuyết đường bao silhouette của miệng bình.
    - Đáy vết mẻ lộ xương gốm mờ (matte biscuit body) có vân sóng vỡ và gờ bóng đổ 3D.
    """
    out = canvas.copy()
    defect_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    
    center_y = geo.top_y + 4
    xc, yc, cos_th = geo.surface_to_camera(start_theta, center_y)
    if xc is None:
        return canvas, defect_mask, None
        
    rx_px = int(notch_w_mm * 0.5 * geo.px_per_mm)
    ry_px = int(notch_depth_mm * geo.px_per_mm)
    
    # 1. Tạo hình học vết mẻ dạng vỏ sò không đều (conchoidal notch)
    notch_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    n_pts = 18
    angles = np.linspace(0.05 * np.pi, 0.95 * np.pi, n_pts)
    poly_pts = []
    
    for a in angles:
        r_var = 1.0 + np.random.uniform(-0.15, 0.15)
        px = int(xc + rx_px * np.cos(a) * r_var)
        py = int(yc + ry_px * np.sin(a) * r_var)
        poly_pts.append([px, py])
        
    # Nối khép góc lên trên để bao trọn mép vành
    poly_pts.append([int(xc - rx_px * 1.15), int(yc - 15)])
    poly_pts.append([int(xc + rx_px * 1.15), int(yc - 15)])
    cv2.fillPoly(notch_mask, [np.array(poly_pts, dtype=np.int32)], 255)
    
    inner_notch = (notch_mask > 0) & (geo.mask > 0)
    y_coords, x_coords = np.where(inner_notch)
    if len(y_coords) == 0:
        return canvas, defect_mask, None

    # Phần mép vành trên cùng bị mẻ khuyết hoàn toàn thành không gian nền ngoài
    cut_threshold_y = yc + ry_px * 0.35
    outer_cut = (notch_mask > 0) & (geo.mask > 0) & (np.arange(geo.h)[:, None] < cut_threshold_y)
    
    # 2. Tạo chất liệu xương gốm mờ (matte biscuit body) trong lòng vết mẻ
    for py, px in zip(y_coords, x_coords):
        dx = (px - xc) / max(1.0, rx_px)
        dy = (py - yc) / max(1.0, ry_px)
        dist = np.sqrt(dx*dx + dy*dy)
        
        # Vân sóng vỡ vỏ sò (conchoidal ripple ridges)
        ripple = np.sin(dist * 16.0) * 7.0
        # Nhiễu hạt thô ráp xương gốm đất nung
        roughness = np.random.uniform(-4.0, 4.0)
        
        # Màu xương gốm ngà mờ (matte ivory biscuit)
        b_val = np.clip(210.0 + ripple + roughness, 185, 235)
        g_val = np.clip(216.0 + ripple + roughness, 190, 240)
        r_val = np.clip(220.0 + ripple + roughness, 195, 245)
        
        # Đổ bóng 3D ở mép trong vết mẻ (thành men cao che khuất)
        if dy > 0.65 or dist > 0.8:
            shadow_fac = max(0.60, 1.0 - (dist - 0.6) * 0.9)
            b_val *= shadow_fac
            g_val *= shadow_fac
            r_val *= shadow_fac
            
        out[py, px] = [int(b_val), int(g_val), int(r_val)]
        defect_mask[py, px] = 255
        
    # 3. Viền men dập tán xạ trắng xung quanh mép mẻ (Crushed glaze fringe)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated_notch = cv2.dilate(notch_mask, edge_kernel)
    fringe = (dilated_notch > 0) & (notch_mask == 0) & (geo.mask > 0)
    out[fringe] = np.clip(out[fringe].astype(np.float32) * 0.35 + np.array([245.0, 248.0, 252.0]) * 0.65, 0, 255).astype(np.uint8)
    defect_mask[fringe] = 255

    # 4. Cắt khuyết viền ngoài (Silhouette notch ăn thủng vào nền ngoài xám 128)
    out[outer_cut] = [128, 128, 128]
    defect_mask[outer_cut] = 255

    bx = int(xc - rx_px * 1.25)
    by = int(max(0, yc - 10))
    bw = int(rx_px * 2.5)
    bh = int(ry_px * 1.5)
    bbox = [max(0, bx), max(0, by), bw, bh]
    
    return out, defect_mask, bbox


def apply_surface_spall(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                        center_theta: float = 0.14, center_y_ratio: float = 0.40,
                        spall_w_mm: float = 16.0, spall_h_mm: float = 12.0):
    """
    [B2] TRÓC VẢY MEN MẶT CONG THÂN BÌNH:
    - Bong mảng men ngoài 0.4mm để lộ xương gốm đất nung mờ ráp (matte biscuit body).
    - Mất lớp men bóng và hoa văn ở vùng tróc.
    - Uốn cong 3D theo góc nhìn, có bóng đổ thành hốc men và gờ phản quang mép kính men.
    """
    out = canvas.copy()
    defect_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    
    cy = int(geo.h * center_y_ratio)
    xc, yc, cos_th = geo.surface_to_camera(center_theta, cy)
    if xc is None or cos_th < 0.2:
        return canvas, defect_mask, None
        
    # Co ngắn 3D theo góc nhìn (Foreshortening)
    rx_px = int(spall_w_mm * 0.5 * geo.px_per_mm * cos_th)
    ry_px = int(spall_h_mm * 0.5 * geo.px_per_mm)
    
    # 1. Tạo đa giác vảy mẻ bất quy tắc
    spall_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    n_verts = 14
    angles = np.linspace(0, 2 * np.pi, n_verts, endpoint=False)
    pts = []
    for a in angles:
        r_noise = 1.0 + np.random.uniform(-0.25, 0.25)
        px = int(xc + rx_px * np.cos(a) * r_noise)
        py = int(yc + ry_px * np.sin(a) * r_noise)
        pts.append([px, py])
    cv2.fillPoly(spall_mask, [np.array(pts, dtype=np.int32)], 255)
    spall_mask = cv2.bitwise_and(spall_mask, geo.mask)
    
    y_coords, x_coords = np.where(spall_mask > 0)
    if len(y_coords) == 0:
        return canvas, defect_mask, None
        
    # 2. Lõi xương gốm đất nung mờ ráp (Matte biscuit body)
    for py, px in zip(y_coords, x_coords):
        dx = (px - xc) / max(1.0, rx_px)
        dy = (py - yc) / max(1.0, ry_px)
        dist = np.sqrt(dx*dx + dy*dy)
        
        # Vân vỡ vảy vỏ sò
        ripple = np.sin(dist * 14.0 + dx * 3.0) * 6.0
        roughness = np.random.uniform(-4.0, 4.0)
        
        # Màu xương gốm ngà mờ
        b_val = np.clip(208.0 + ripple + roughness, 180, 235)
        g_val = np.clip(214.0 + ripple + roughness, 185, 240)
        r_val = np.clip(218.0 + ripple + roughness, 190, 245)
        
        out[py, px] = [int(b_val), int(g_val), int(r_val)]
        defect_mask[py, px] = 255
        
    # 3. Bóng đổ thành hốc men đón sáng (Light từ hướng trên-trái [-0.6, -0.8])
    eroded_1 = cv2.erode(spall_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    inner_wall = (spall_mask > 0) & (eroded_1 == 0)
    
    for py, px in zip(*np.where(inner_wall)):
        dx = px - xc
        dy = py - yc
        if dy < 0 or dx < 0:
            out[py, px] = (out[py, px].astype(np.float32) * 0.65).astype(np.uint8)
            
    # 4. Gờ men thủy tinh bắt sáng và viền dập men trắng ở mép đối diện
    eroded_2 = cv2.dilate(spall_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    outer_lip = (eroded_2 > 0) & (spall_mask == 0) & (geo.mask > 0)
    
    for py, px in zip(*np.where(outer_lip)):
        dx = px - xc
        dy = py - yc
        if dy > 0 or dx > 0:
            # Gờ đón sáng của men kính
            out[py, px] = np.clip(out[py, px].astype(np.float32) * 0.3 + np.array([248.0, 252.0, 255.0]) * 0.7, 0, 255).astype(np.uint8)
        else:
            # Viền bột men trắng mỏng
            out[py, px] = np.clip(out[py, px].astype(np.float32) * 0.5 + np.array([240.0, 244.0, 248.0]) * 0.5, 0, 255).astype(np.uint8)
        defect_mask[py, px] = 255

    bx = int(xc - rx_px * 1.25)
    by = int(yc - ry_px * 1.25)
    bw = int(rx_px * 2.5)
    bh = int(ry_px * 2.5)
    bbox = [max(0, bx), max(0, by), bw, bh]
    return out, defect_mask, bbox


def apply_deep_gouge(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                     start_theta: float = -0.10, start_y_ratio: float = 0.52,
                     gouge_len_mm: float = 32.0, base_angle_deg: float = 52.0):
    """
    [B3] CÀO CẤN SỨT SÂU LỘ XƯƠNG GỐM (Deep Glaze Gouge):
    - Rãnh cào cơ học do vật cứng nhọn tì miết xé bay lớp men.
    - Đáy rãnh lộ xương gốm mờ ráp và vân rãnh cày cơ học.
    - Hai bên thành rãnh có gờ bột men dập trắng và bóng đổ chiều sâu.
    """
    out = canvas.copy().astype(np.float32)
    defect_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    
    start_y = int(geo.h * start_y_ratio)
    xc0, yc0, cos0 = geo.surface_to_camera(start_theta, start_y)
    if xc0 is None:
        return canvas, defect_mask, None
        
    c_th = start_theta
    c_y = float(start_y)
    cur_ang = base_angle_deg
    step_mm = 0.8
    rem_l = gouge_len_mm
    
    pts = []
    all_cam_pts = []
    
    while rem_l > 0:
        prog = 1.0 - (rem_l / gouge_len_mm)
        rem_l -= step_mm
        iy = int(np.clip(c_y, 0, geo.h - 1))
        r = geo.radius[iy]
        if r <= 10 or abs(c_th) >= np.pi / 2.05:
            break
            
        cur_ang += np.random.choice([-8, -4, 0, 4, 8]) + np.random.uniform(-2, 2)
        cur_ang = cur_ang * 0.88 + base_angle_deg * 0.12
        rad = np.radians(cur_ang)
        
        step_px = step_mm * geo.px_per_mm
        c_th += (step_px * np.sin(rad)) / r
        c_y += step_px * np.cos(rad)
        
        xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
        if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
            if geo.mask[int(yc), int(xc)] > 0:
                # Độ rộng rãnh cào
                w_mm = 1.5 + np.sin(prog * np.pi) * 1.3
                w_px = max(2, int(round(w_mm * geo.px_per_mm * max(cos_th, 0.4))))
                pts.append((float(xc), float(yc), float(cos_th), float(prog), w_px))
                all_cam_pts.append((int(xc), int(yc)))

    if len(pts) < 4:
        return canvas, defect_mask, None
        
    light_dir = np.array([-0.6, -0.8], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    
    # 1. Vẽ rãnh đáy lộ xương gốm mờ ráp (biscuit core)
    for i in range(len(pts) - 1):
        p1 = np.array([pts[i][0], pts[i][1]])
        p2 = np.array([pts[i+1][0], pts[i+1][1]])
        w_px = pts[i][4]
        
        p1_i = (int(round(p1[0])), int(round(p1[1])))
        p2_i = (int(round(p2[0])), int(round(p2[1])))
        
        # Đáy rãnh lộ màu xương gốm ngà mờ
        cv2.line(out, p1_i, p2_i, (210.0, 216.0, 222.0), thickness=w_px, lineType=cv2.LINE_AA)
        cv2.line(defect_mask, p1_i, p2_i, 255, thickness=w_px + 2, lineType=cv2.LINE_AA)
        
        # Tạo hiệu ứng vân cày xước cơ học trong lòng rãnh
        seg_vec = p2 - p1
        seg_len = np.linalg.norm(seg_vec)
        if seg_len > 0.2:
            tangent = seg_vec / seg_len
            normal = np.array([-tangent[1], tangent[0]])
            if np.dot(normal, light_dir) < 0:
                normal = -normal
                
            # Bóng đổ thành rãnh phía khuất sáng
            sh_p1 = (int(round(p1[0] - normal[0] * (w_px * 0.4))), int(round(p1[1] - normal[1] * (w_px * 0.4))))
            sh_p2 = (int(round(p2[0] - normal[0] * (w_px * 0.4))), int(round(p2[1] - normal[1] * (w_px * 0.4))))
            cv2.line(out, sh_p1, sh_p2, (95.0, 100.0, 105.0), thickness=1, lineType=cv2.LINE_AA)
            
            # Gờ bột men thủy tinh dập trắng hai bên sườn cào
            hl_p1 = (int(round(p1[0] + normal[0] * (w_px * 0.6 + 0.8))), int(round(p1[1] + normal[1] * (w_px * 0.6 + 0.8))))
            hl_p2 = (int(round(p2[0] + normal[0] * (w_px * 0.6 + 0.8))), int(round(p2[1] + normal[1] * (w_px * 0.6 + 0.8))))
            if 0 <= hl_p1[0] < geo.w and 0 <= hl_p1[1] < geo.h and geo.mask[hl_p1[1], hl_p1[0]] > 0:
                cv2.line(out, hl_p1, hl_p2, (248.0, 252.0, 255.0), thickness=1, lineType=cv2.LINE_AA)
                defect_mask[hl_p1[1], hl_p1[0]] = 255

    arr = np.array(all_cam_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    bbox = [int(bx - 5), int(by - 5), int(bx2 - bx + 10), int(by2 - by + 10)]
    return np.clip(out, 0, 255).astype(np.uint8), defect_mask, bbox


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[GROUP 2 CHIPS] Nạp bình mẫu {target_vase}...")
    geo = Vase3DSurfaceModel(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(42)

    # 1. Cấy B1: Sứt mẻ vành miệng (Rim Notch)
    print("[1/3] Cấy B1: Sứt mẻ vành miệng (Khuyết viền silhouette, lộ xương gốm mờ)...")
    canvas_b1, mask_b1, bbox_b1 = apply_rim_notch(geo, clean_canvas, start_theta=-0.14, notch_w_mm=13.0, notch_depth_mm=6.5)

    # 2. Cấy B2: Tróc vảy men thân bình (Surface Spall)
    print("[2/3] Cấy B2: Tróc vảy men mặt cong (Uốn 3D, bóc lớp men lộ xương mờ)...")
    canvas_b2, mask_b2, bbox_b2 = apply_surface_spall(geo, clean_canvas, center_theta=0.15, center_y_ratio=0.40, spall_w_mm=16.0, spall_h_mm=12.0)

    # 3. Cấy B3: Cào cấn sứt sâu (Deep Gouge)
    print("[3/3] Cấy B3: Cào cấn sứt sâu lộ xương (Rãnh ma sát cơ học, bột men trắng hai vai)...")
    canvas_b3, mask_b3, bbox_b3 = apply_deep_gouge(geo, clean_canvas, start_theta=-0.12, start_y_ratio=0.54, gouge_len_mm=32.0, base_angle_deg=50.0)

    # Cấy cả 3 lỗi lên 1 bình duy nhất để xem toàn cảnh
    print("[ALL] Tạo bình chứa cả 3 lỗi sứt mẻ...")
    canvas_all = clean_canvas.copy()
    canvas_all, _, _ = apply_rim_notch(geo, canvas_all, start_theta=-0.14, notch_w_mm=13.0, notch_depth_mm=6.5)
    canvas_all, _, _ = apply_surface_spall(geo, canvas_all, center_theta=0.15, center_y_ratio=0.40, spall_w_mm=16.0, spall_h_mm=12.0)
    canvas_all, _, _ = apply_deep_gouge(geo, canvas_all, start_theta=-0.12, start_y_ratio=0.54, gouge_len_mm=32.0, base_angle_deg=50.0)

    brain_dir = "C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32"
    os.makedirs(brain_dir, exist_ok=True)

    # Lưu bình toàn cảnh
    cv2.imwrite(os.path.join(brain_dir, "vase_all_group2_chips.png"), canvas_all)

    # Crop cận cảnh B1
    pad = 25
    bx, by, bw, bh = bbox_b1
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
    crop_clean_1 = clean_canvas[y1:y2, x1:x2].copy()
    crop_b1 = canvas_b1[y1:y2, x1:x2].copy()
    comp_b1 = np.hstack([crop_clean_1, crop_b1])
    cv2.putText(comp_b1, "Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comp_b1, "B1. Me Vanh Mieng (Khuyet Silhouette)", (crop_clean_1.shape[1] + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(brain_dir, "crop_b1_rim_notch.png"), comp_b1)

    # Crop cận cảnh B2
    bx, by, bw, bh = bbox_b2
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
    crop_clean_2 = clean_canvas[y1:y2, x1:x2].copy()
    crop_b2 = canvas_b2[y1:y2, x1:x2].copy()
    comp_b2 = np.hstack([crop_clean_2, crop_b2])
    cv2.putText(comp_b2, "Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comp_b2, "B2. Troc Vay Men Than Cong (3D Spall)", (crop_clean_2.shape[1] + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(brain_dir, "crop_b2_surface_spall.png"), comp_b2)

    # Crop cận cảnh B3
    bx, by, bw, bh = bbox_b3
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
    crop_clean_3 = clean_canvas[y1:y2, x1:x2].copy()
    crop_b3 = canvas_b3[y1:y2, x1:x2].copy()
    comp_b3 = np.hstack([crop_clean_3, crop_b3])
    cv2.putText(comp_b3, "Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comp_b3, "B3. Cao Can Sut Sau (Deep Gouge)", (crop_clean_3.shape[1] + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(brain_dir, "crop_b3_deep_gouge.png"), comp_b3)

    # Ghép bảng tổng hợp đối chiếu
    target_w = 760
    p1 = cv2.resize(comp_b1, (target_w, int(comp_b1.shape[0] * target_w / comp_b1.shape[1])))
    p2 = cv2.resize(comp_b2, (target_w, int(comp_b2.shape[0] * target_w / comp_b2.shape[1])))
    p3 = cv2.resize(comp_b3, (target_w, int(comp_b3.shape[0] * target_w / comp_b3.shape[1])))

    divider = np.full((6, target_w, 3), 45, dtype=np.uint8)
    board = np.vstack([p1, divider, p2, divider, p3])

    board_path = os.path.join(brain_dir, "chips_3_types_board.png")
    cv2.imwrite(board_path, board)
    print(f"[DONE] Đã lưu bảng tổng hợp Nhóm 2 tại: {board_path}")


if __name__ == "__main__":
    main()
