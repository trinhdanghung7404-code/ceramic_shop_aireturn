"""
Cập nhật đầy đủ tọa độ Ground-Truth cho toàn bộ 11 khuyết tật (bao gồm cả vết nứt lớn/nét bút dạ và các vết loang)
và xuất ảnh chú thích hoàn chỉnh.
"""

import os
import sys
import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

class PhotorealisticVase3D:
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

    def surface_to_xy(self, theta: float, y: float):
        iy = int(np.clip(y, 0, self.h - 1))
        r = self.radius[iy]
        c = self.xc[iy]
        if np.isnan(c) or r <= 0:
            return None, None, 0.0
        x = c + r * np.sin(theta)
        cos_th = np.cos(theta)
        return x, y, max(0.0, float(cos_th))


def apply_edge_chip(geo: PhotorealisticVase3D, canvas: np.ndarray, alpha_out: np.ndarray,
                     center_y: int, chip_radius: int = 20, on_left: bool = True):
    iy = int(np.clip(center_y, 0, geo.h - 1))
    edge_x = geo.x_left[iy] if on_left else geo.x_right[iy]
    if np.isnan(edge_x):
        return canvas, alpha_out, None
        
    dir_inward = 1.0 if on_left else -1.0
    cx = edge_x + dir_inward * (chip_radius * 0.45)
    cy = float(center_y)
    
    num_pts = 16
    angles = np.linspace(0, 2*np.pi, num_pts, endpoint=False)
    pts = []
    for a in angles:
        noise_r = chip_radius * np.random.uniform(0.75, 1.25)
        px = cx + 0.75 * noise_r * np.cos(a)
        py = cy + 1.15 * noise_r * np.sin(a)
        pts.append([int(px), int(py)])
    poly = np.array(pts, dtype=np.int32)
    
    chip_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.fillPoly(chip_mask, [poly], 255)
    chip_on_vase = cv2.bitwise_and(chip_mask, geo.mask)
    
    if np.sum(chip_on_vase > 0) < 10:
        return canvas, alpha_out, None
        
    alpha_out[chip_mask > 0] = np.where(chip_on_vase[chip_mask > 0] > 0, 255, 0)
    
    local_area = canvas[max(0, int(cy - chip_radius*1.5)):min(geo.h, int(cy + chip_radius*1.5)),
                        max(0, int(cx - chip_radius*1.5)):min(geo.w, int(cx + chip_radius*1.5))]
    mean_color = np.median(local_area[local_area > 0].reshape(-1, 3), axis=0) if np.any(local_area > 0) else np.array([230, 230, 230])
    biscuit_base = np.clip(mean_color * 0.88 - np.array([10, 8, 5]), 160, 235).astype(np.float32)
    noise_grain = np.random.normal(0, 4.0, (geo.h, geo.w, 3)).astype(np.float32)
    biscuit_tex = np.clip(biscuit_base + noise_grain, 0, 255).astype(np.uint8)
    
    dist_map = cv2.distanceTransform(chip_on_vase, cv2.DIST_L2, 3)
    max_d = np.max(dist_map) if np.max(dist_map) > 0 else 1.0
    depth_factor = np.clip(dist_map / max_d, 0.0, 1.0)
    
    y_coords, x_coords = np.where(chip_on_vase > 0)
    for y_p, x_p in zip(y_coords, x_coords):
        c_tex = biscuit_tex[y_p, x_p].astype(np.float32)
        norm_y = (y_p - cy) / max(chip_radius, 1)
        if norm_y < -0.1:
            c_tex *= (0.75 + 0.25 * (1.0 + norm_y))
        else:
            c_tex *= (0.92 + 0.08 * norm_y)
        canvas[y_p, x_p] = np.clip(c_tex, 0, 255).astype(np.uint8)
        
    contours, _ = cv2.findContours(chip_on_vase, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    highlight_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.drawContours(highlight_mask, contours, -1, 255, 1)
    for y_p, x_p in zip(*np.where(highlight_mask > 0)):
        if (y_p - cy) > 0 and geo.mask[y_p, x_p] > 0 and chip_on_vase[y_p, x_p] == 0:
            orig = canvas[y_p, x_p].astype(np.float32)
            canvas[y_p, x_p] = np.clip(orig + 32.0, 0, 255).astype(np.uint8)
            
    bx, by, bw, bh = cv2.boundingRect(chip_on_vase)
    return canvas, alpha_out, (bx, by, bw, bh)


def apply_surface_glaze_spall(geo: PhotorealisticVase3D, canvas: np.ndarray,
                              theta: float, center_y: int, radius_mm: int = 16):
    xc, yc, cos_th = geo.surface_to_xy(theta, center_y)
    if xc is None or not (0 <= xc < geo.w and 0 <= yc < geo.h):
        return canvas, None
    if geo.mask[int(yc), int(xc)] == 0:
        return canvas, None
        
    rx = max(4, int(radius_mm * max(cos_th, 0.3)))
    ry = int(radius_mm)
    
    num_pts = 12
    angles = np.linspace(0, 2*np.pi, num_pts, endpoint=False)
    pts = []
    for a in angles:
        j = np.random.uniform(0.7, 1.3)
        pts.append([int(xc + rx * np.cos(a) * j), int(yc + ry * np.sin(a) * j)])
    poly = np.array(pts, dtype=np.int32)
    
    spall_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.fillPoly(spall_mask, [poly], 255)
    spall_mask = cv2.bitwise_and(spall_mask, geo.mask)
    
    if np.sum(spall_mask > 0) < 10:
        return canvas, None
        
    local_area = canvas[max(0, int(yc - ry*1.5)):min(geo.h, int(yc + ry*1.5)),
                        max(0, int(xc - rx*1.5)):min(geo.w, int(xc + rx*1.5))]
    mean_color = np.median(local_area[local_area > 0].reshape(-1, 3), axis=0) if np.any(local_area > 0) else np.array([230, 230, 230])
    biscuit_base = np.clip(mean_color * 0.90 - np.array([12, 10, 6]), 165, 230).astype(np.float32)
    noise = np.random.normal(0, 3.5, (geo.h, geo.w, 3)).astype(np.float32)
    biscuit_tex = np.clip(biscuit_base + noise, 0, 255).astype(np.uint8)
    
    y_coords, x_coords = np.where(spall_mask > 0)
    for y_p, x_p in zip(y_coords, x_coords):
        c_tex = biscuit_tex[y_p, x_p].astype(np.float32)
        norm_y = (y_p - yc) / max(ry, 1)
        if norm_y < -0.1:
            c_tex *= (0.78 + 0.22 * (1.0 + norm_y))
        else:
            c_tex *= (0.95 + 0.05 * norm_y)
        canvas[y_p, x_p] = np.clip(c_tex, 0, 255).astype(np.uint8)
        
    cnts, _ = cv2.findContours(spall_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rim_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.drawContours(rim_mask, cnts, -1, 255, 1)
    for y_p, x_p in zip(*np.where(rim_mask > 0)):
        if (y_p - yc) > 0 and geo.mask[y_p, x_p] > 0 and spall_mask[y_p, x_p] == 0:
            orig = canvas[y_p, x_p].astype(np.float32)
            canvas[y_p, x_p] = np.clip(orig + 30.0, 0, 255).astype(np.uint8)
            
    bx, by, bw, bh = cv2.boundingRect(spall_mask)
    return canvas, (bx, by, bw, bh)


def apply_curved_crack(geo: PhotorealisticVase3D, canvas: np.ndarray,
                       start_theta: float, start_y: int, length: int = 150,
                       angle_deg: float = 40.0, thick: float = 2.2, num_branches: int = 2):
    branches = [(start_theta, float(start_y), angle_deg, float(length), thick)]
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
                
            d_th = (step * np.sin(rad) + np.random.uniform(-0.5, 0.5)) / r
            curr_th += d_th
            curr_y += step * np.cos(rad) + np.random.uniform(-0.4, 0.4)
            rad += np.radians(np.random.uniform(-8, 8))
            
            xc, yc, cos_th = geo.surface_to_xy(curr_th, curr_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    branch_pts.append((int(xc), int(yc), cos_th, cur_thick))
                    all_pts.append((int(xc), int(yc)))
                    
            if rem_l > 40 and np.random.rand() < 0.06 and num_branches > 0:
                num_branches -= 1
                b_ang = angle + np.random.choice([-40, 40])
                branches.append((curr_th, curr_y, b_ang, rem_l * 0.55, max(1.0, cur_thick * 0.65)))
                
        if len(branch_pts) > 2:
            for i in range(len(branch_pts) - 1):
                p1 = (branch_pts[i][0], branch_pts[i][1])
                p2 = (branch_pts[i+1][0], branch_pts[i+1][1])
                cos_th = branch_pts[i][2]
                w_px = max(1, int(branch_pts[i][3] * max(cos_th, 0.35)))
                
                bg_c = canvas[p1[1], p1[0]].astype(np.float32)
                fissure_c = (bg_c * 0.20).astype(np.uint8)
                cv2.line(canvas, p1, p2, tuple(int(x) for x in fissure_c), thickness=w_px, lineType=cv2.LINE_AA)
                
                if np.random.rand() < 0.65:
                    hx, hy = p1[0] + 1, p1[1]
                    if 0 <= hx < geo.w and geo.mask[hy, hx] > 0:
                        orig = canvas[hy, hx].astype(np.float32)
                        canvas[hy, hx] = np.clip(orig + 25.0 * cos_th, 0, 255).astype(np.uint8)

    if len(all_pts) > 4:
        all_pts_arr = np.array(all_pts)
        min_x, min_y = np.min(all_pts_arr, axis=0)
        max_x, max_y = np.max(all_pts_arr, axis=0)
        bbox = (int(min_x), int(min_y), int(max_x - min_x), int(max_y - min_y))
    else:
        bbox = None
        
    return canvas, bbox


def apply_impact_star_fracture(geo: PhotorealisticVase3D, canvas: np.ndarray,
                               theta: float, center_y: int, impact_r: int = 12):
    canvas, bbox_spall = apply_surface_glaze_spall(geo, canvas, theta, center_y, radius_mm=impact_r)
    all_pts = []
    if bbox_spall:
        all_pts.append((bbox_spall[0], bbox_spall[1]))
        all_pts.append((bbox_spall[0] + bbox_spall[2], bbox_spall[1] + bbox_spall[3]))
        
    for ray_ang in [15, 80, 155, 230, 310]:
        canvas, r_box = apply_curved_crack(geo, canvas,
                                           start_theta=theta,
                                           start_y=center_y,
                                           length=np.random.randint(25, 55),
                                           angle_deg=ray_ang,
                                           thick=1.3,
                                           num_branches=0)
        if r_box:
            all_pts.append((r_box[0], r_box[1]))
            all_pts.append((r_box[0] + r_box[2], r_box[1] + r_box[3]))
            
    if len(all_pts) > 0:
        arr = np.array(all_pts)
        min_x, min_y = np.min(arr, axis=0)
        max_x, max_y = np.max(arr, axis=0)
        total_bbox = (int(min_x), int(min_y), int(max_x - min_x), int(max_y - min_y))
    else:
        total_bbox = None
        
    return canvas, total_bbox


def apply_seepage_stain(geo: PhotorealisticVase3D, canvas: np.ndarray,
                        theta: float, center_y: int, radius_y: int = 35):
    xc, yc, cos_th = geo.surface_to_xy(theta, center_y)
    if xc is None or not (0 <= xc < geo.w and 0 <= yc < geo.h):
        return canvas, None
    rx = int(radius_y * 0.7 * max(cos_th, 0.35))
    ry = int(radius_y)
    
    y_min, y_max = max(0, int(yc - ry)), min(geo.h, int(yc + ry*1.2))
    x_min, x_max = max(0, int(xc - rx*1.2)), min(geo.w, int(xc + rx*1.2))
    sy, sx = y_max - y_min, x_max - x_min
    if sy < 5 or sx < 5:
        return canvas, None
        
    gy, gx = np.ogrid[:sy, :sx]
    cx_rel, cy_rel = rx, ry
    dist_sq = ((gx - cx_rel) / max(rx, 1))**2 + ((gy - cy_rel) / max(ry, 1))**2
    mask = np.clip(1.0 - dist_sq, 0.0, 1.0)
    
    stain_tea = np.array([30, 85, 140], dtype=np.float32)
    modified = False
    for iy in range(sy):
        for ix in range(sx):
            g_y, g_x = y_min + iy, x_min + ix
            if geo.mask[g_y, g_x] > 0:
                val = mask[iy, ix]
                if val > 0.1:
                    modified = True
                    alpha = (val - 0.1) * 0.42
                    orig = canvas[g_y, g_x].astype(np.float32)
                    canvas[g_y, g_x] = np.clip(orig * (1 - alpha) + stain_tea * alpha, 0, 255).astype(np.uint8)
                    
    if modified:
        return canvas, (x_min, y_min, x_max - x_min, y_max - y_min)
    return canvas, None


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[RICH 3D DEFECTS] Nạp ảnh bình: {nb_path}")
    geo = PhotorealisticVase3D(nb_path)
    
    canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    alpha_out = geo.alpha.copy()
    canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]
    
    np.random.seed(777)
    annotations = []

    # 1. Bốn vết sứt mẻ đường viền
    y_sh_l = int(geo.h * 0.22)
    canvas, alpha_out, b1 = apply_edge_chip(geo, canvas, alpha_out, center_y=y_sh_l, chip_radius=22, on_left=True)
    if b1: annotations.append(("Chip: Me vai trai", b1[0], b1[1], b1[2], b1[3]))
    
    y_fl_r = int(geo.h * 0.42)
    canvas, alpha_out, b2 = apply_edge_chip(geo, canvas, alpha_out, center_y=y_fl_r, chip_radius=16, on_left=False)
    if b2: annotations.append(("Chip: Me suon phai", b2[0], b2[1], b2[2], b2[3]))
    
    y_rim = int(geo.h * 0.08)
    canvas, alpha_out, b3 = apply_edge_chip(geo, canvas, alpha_out, center_y=y_rim, chip_radius=12, on_left=True)
    if b3: annotations.append(("Chip: Me vanh mieng", b3[0], b3[1], b3[2], b3[3]))

    y_base = int(geo.h * 0.84)
    canvas, alpha_out, b4 = apply_edge_chip(geo, canvas, alpha_out, center_y=y_base, chip_radius=18, on_left=False)
    if b4: annotations.append(("Chip: Me de phai", b4[0], b4[1], b4[2], b4[3]))

    # 2. Hai vết bong tróc men trong lòng thân bình
    y_spall_1 = int(geo.h * 0.32)
    canvas, b5 = apply_surface_glaze_spall(geo, canvas, theta=-0.12, center_y=y_spall_1, radius_mm=17)
    if b5: annotations.append(("Chip: Bong men nguc binh", b5[0], b5[1], b5[2], b5[3]))

    y_spall_2 = int(geo.h * 0.65)
    canvas, b6 = apply_surface_glaze_spall(geo, canvas, theta=0.30, center_y=y_spall_2, radius_mm=11)
    if b6: annotations.append(("Chip: Bong men bung duoi", b6[0], b6[1], b6[2], b6[3]))

    # 3. Vết va đập hình sao
    y_impact = int(geo.h * 0.52)
    canvas, b7 = apply_impact_star_fracture(geo, canvas, theta=-0.38, center_y=y_impact, impact_r=13)
    if b7: annotations.append(("Impact: Va dap hinh sao", b7[0], b7[1], b7[2], b7[3]))

    # 4. VẾT NỨT LỚN / NÉT BÚT DẠ (TRƯỚC ĐÓ BỊ THIẾU ANNOTATION) -> NAY ĐÃ THÊM ĐẦY ĐỦ!
    canvas, b8 = apply_curved_crack(geo, canvas,
                                    start_theta=0.25,
                                    start_y=int(geo.h * 0.28),
                                    length=230,
                                    angle_deg=55.0,
                                    thick=2.8,
                                    num_branches=3)
    if b8: annotations.append(("Crack/Ink: Vet nut lon / But da", b8[0], b8[1], b8[2], b8[3]))

    canvas, b9 = apply_curved_crack(geo, canvas,
                                    start_theta=-0.45,
                                    start_y=int(geo.h * 0.68),
                                    length=160,
                                    angle_deg=-40.0,
                                    thick=2.0,
                                    num_branches=2)
    if b9: annotations.append(("Crack: Vet nut bung duoi", b9[0], b9[1], b9[2], b9[3]))

    # 5. Các vết rạn tóc vi mô
    canvas, b10 = apply_curved_crack(geo, canvas, start_theta=0.05, start_y=int(geo.h * 0.18), length=65, angle_deg=30.0, thick=1.1, num_branches=0)
    if b10: annotations.append(("Hairline: Ran men vi mo", b10[0], b10[1], b10[2], b10[3]))

    # 6. CÁC VẾT Ố NGẤM MEN (TRƯỚC ĐÓ BỊ THIẾU ANNOTATION) -> NAY ĐÃ THÊM ĐẦY ĐỦ!
    canvas, b11 = apply_seepage_stain(geo, canvas, theta=-0.42, center_y=int(geo.h * 0.70), radius_y=38)
    if b11: annotations.append(("Stain: Vet o ngam men duoi", b11[0], b11[1], b11[2], b11[3]))

    canvas, b12 = apply_seepage_stain(geo, canvas, theta=0.20, center_y=int(geo.h * 0.58), radius_y=28)
    if b12: annotations.append(("Stain: Vet o ngam men tren", b12[0], b12[1], b12[2], b12[3]))

    # Xuất ảnh
    exp_dir = "training/experiments"
    os.makedirs(exp_dir, exist_ok=True)
    
    out_img_path = os.path.join(exp_dir, "B10_rich_photorealistic_defects.png")
    cv2.imwrite(out_img_path, canvas)
    
    # Vẽ ảnh chú thích khoanh vùng ĐẦY ĐỦ 100% CÁC LỖI
    annotated = canvas.copy()
    for name, ax, ay, aw, ah in annotations:
        p1 = (max(0, int(ax - 5)), max(0, int(ay - 5)))
        p2 = (min(geo.w - 1, int(ax + aw + 5)), min(geo.h - 1, int(ay + ah + 5)))
        # Phân biệt màu sắc theo loại lỗi
        if "Crack" in name or "Ink" in name or "Hairline" in name:
            box_color = (0, 0, 255) # Đỏ cho Nứt / Bút dạ
        elif "Chip" in name or "Impact" in name:
            box_color = (0, 165, 255) # Cam cho Mẻ
        else:
            box_color = (0, 255, 255) # Vàng cho Ố bẩn
            
        cv2.rectangle(annotated, p1, p2, box_color, 2)
        cv2.putText(annotated, name, (p1[0], max(16, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        
    annotated_path = os.path.join(exp_dir, "B10_annotated_rich_defects.png")
    cv2.imwrite(annotated_path, annotated)
    print(f"[DONE] Đã lưu ảnh khoanh vùng ĐẦY ĐỦ 100% TẤT CẢ ({len(annotations)}) lỗi tại: {annotated_path}")

    for idx, (name, ax, ay, aw, ah) in enumerate(annotations, 1):
        print(f" {idx:2d}. [{name}] tại x={ax}, y={ay}, w={aw}, h={ah}")

if __name__ == "__main__":
    main()
