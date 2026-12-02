"""
Tái cấu trúc chuẩn nhóm NỨT (CRACK) - Khắc phục triệt để lỗi phản vật lý:
1. XÓA BỎ 100% CÁC CHẤM TRẮNG NGẪU NHIÊN BÊN TRONG LÒNG RÃNH ĐEN:
   - Rãnh nứt là khe hở cơ học có chiều sâu, trong lòng khe hở ánh sáng bị che khuất (Ambient Occlusion) nên đồng nhất tối sẫm, tuyệt đối KHÔNG có chấm trắng lơ lửng bên trong!
2. VIỀN MEN BẮT SÁNG NẰM HOÀN TOÀN Ở MÉP NGOÀI BỜ NỨT:
   - Nằm ở sườn men ngoài cùng, nơi góc mặt kính men đón sáng, không đè vào lòng rãnh.
3. VẾT XƯỚC MEN TRẮNG LÀ VỆT CÀO LIÊN TỤC TRÊN BỀ MẶT NGOÀI:
   - Là vệt trầy xước men ma sát (glaze scratch stroke) dài 8-12mm trên bề mặt men trước khi nứt toác, không phải chấm hạt pixel rời rạc.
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


def apply_macro_crack_rim_clean(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                                start_theta: float = -0.14,
                                length_mm: float = 85.0, base_angle_deg: float = 18.0):
    """
    [NỨT TO 1]: VẾT NỨT MIỆNG BÌNH (Chuẩn vật lý quang học 100%):
    1. Vệt cào xước men trắng ban đầu ở miệng: Là vệt cào ma sát liên tục (scratch stroke) dài 8-10mm trên mặt men ngoài.
    2. Rãnh nứt xẻ dọc: Lòng rãnh tối sẫm đồng nhất (không có chấm trắng bên trong!).
    3. Gờ men bắt sáng: Nằm hoàn toàn ở mép ngoài rãnh nứt.
    """
    out = canvas.copy().astype(np.float32)
    start_y = geo.top_y + 4
    
    xc0, yc0, cos0 = geo.surface_to_camera(start_theta, start_y)
    if xc0 is None:
        return canvas, None
        
    all_cam_pts = []
    
    # 1. VỆT CÀO MA SÁT MEN TRẮNG Ở VÀNH MIỆNG (Glaze Scratch Streak trên bề mặt ngoài)
    # Cào một vệt ngắn chừng 8mm theo góc xiên trước khi nứt toác
    sc_len_px = int(8.0 * geo.px_per_mm)
    sc_angle_rad = np.radians(base_angle_deg - 30)
    for st in range(sc_len_px):
        sx = int(xc0 + st * np.sin(sc_angle_rad) * cos0)
        sy = int(yc0 + st * np.cos(sc_angle_rad))
        if 0 <= sx < geo.w and 0 <= sy < geo.h and geo.mask[sy, sx] > 0:
            # Làm sáng đục màng men ngoài do tán xạ trầy xước
            out[sy, sx] = np.clip(out[sy, sx] * 0.4 + np.array([245.0, 248.0, 252.0]) * 0.6, 0, 255)
            all_cam_pts.append((sx, sy))

    # 2. RÃNH NỨT TOÁC XẺ DỌC
    branches = [
        (start_theta, float(start_y), base_angle_deg, length_mm, length_mm, 3.5, True)
    ]
    
    branch_draw_data = []
    while branches:
        c_th, c_y, cur_ang, rem_l, tot_l, cur_thick, is_main = branches.pop(0)
        pts = []
        step_mm = 1.0
        
        while rem_l > 0:
            prog = 1.0 - (rem_l / max(0.1, tot_l))
            rem_l -= step_mm
            iy = int(np.clip(c_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(c_th) >= np.pi / 2.05:
                break
                
            cur_ang += np.random.choice([-14, -7, 0, 7, 14]) + np.random.uniform(-3, 3)
            cur_ang = cur_ang * 0.86 + base_angle_deg * 0.14
            rad = np.radians(cur_ang)
            
            step_px = step_mm * geo.px_per_mm
            d_th = (step_px * np.sin(rad)) / r
            c_th += d_th
            c_y += step_px * np.cos(rad)
            
            xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    w_prog = cur_thick * (1.0 - prog * 0.55)
                    pts.append((float(xc), float(yc), float(cos_th), float(prog), float(w_prog)))
                    all_cam_pts.append((int(xc), int(yc)))
                    
            if is_main and (0.35 < prog < 0.45 or 0.60 < prog < 0.70) and np.random.rand() < 0.12 and len(branches) < 2:
                fork_ang = cur_ang + np.random.choice([-46, 50])
                branches.append((c_th, c_y, fork_ang, float(np.random.uniform(16.0, 26.0)), 26.0, max(1.5, cur_thick * 0.6), False))
                
        if len(pts) > 3:
            branch_draw_data.append(pts)

    if not branch_draw_data:
        return canvas, None

    # Hướng ánh sáng
    light_dir = np.array([-0.6, -0.8], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    # Vẽ rãnh nứt toác hoàn toàn sạch sẽ, không có bất kỳ chấm trắng nào bên trong lòng rãnh!
    for pts in branch_draw_data:
        for i in range(len(pts) - 1):
            p1 = np.array([pts[i][0], pts[i][1]])
            p2 = np.array([pts[i+1][0], pts[i+1][1]])
            cos_th = pts[i][2]
            w_px = max(1, int(round(pts[i][4] * max(cos_th, 0.4))))
            
            p1_i = (int(round(p1[0])), int(round(p1[1])))
            p2_i = (int(round(p2[0])), int(round(p2[1])))
            
            # 1. RÃNH TỐI HỐC SÂU LIÊN TỤC (Ambient Occlusion - màu khe nứt sâu)
            cv2.line(out, p1_i, p2_i, (28.0, 30.0, 32.0), thickness=w_px, lineType=cv2.LINE_AA)
            
            # 2. VIỀN MEN ĐÓN SÁNG NẰM HOÀN TOÀN Ở MÉP NGOÀI BỜ NỨT
            seg_vec = p2 - p1
            seg_len = np.linalg.norm(seg_vec)
            if seg_len > 0.2:
                tangent = seg_vec / seg_len
                normal = np.array([-tangent[1], tangent[0]])
                if np.dot(normal, light_dir) < 0:
                    normal = -normal
                    
                # Offset cách tâm rãnh một khoảng bằng nửa bề rộng + 0.8px để nằm ngoài mép rãnh tối
                outer_offset = max(1.5, (w_px / 2.0) + 0.8)
                hl_p1 = (int(round(p1[0] + normal[0] * outer_offset)), int(round(p1[1] + normal[1] * outer_offset)))
                hl_p2 = (int(round(p2[0] + normal[0] * outer_offset)), int(round(p2[1] + normal[1] * outer_offset)))
                
                if 0 <= hl_p1[0] < geo.w and 0 <= hl_p1[1] < geo.h and geo.mask[hl_p1[1], hl_p1[0]] > 0:
                    # Gờ bắt sáng mỏng 1px của men thủy tinh
                    cv2.line(out, hl_p1, hl_p2, (250.0, 252.0, 245.0), thickness=1, lineType=cv2.LINE_AA)

    arr = np.array(all_cam_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    bbox = (int(bx), int(by), int(bx2 - bx), int(by2 - by))
    return np.clip(out, 0, 255).astype(np.uint8), bbox


def apply_macro_crack_body_clean(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                                 start_theta: float = 0.15, start_y: int = 310,
                                 length_mm: float = 95.0, base_angle_deg: float = 52.0):
    """
    [NỨT TO 2]: VẾT NỨT TOÁC THÂN BÌNH (Chuẩn vật lý quang học 100%):
    1. Vệt cào xước men trắng ban đầu: Là vệt cào trầy rách men liên tục (scratch stroke) dài 12mm trên mặt ngoài.
    2. Rãnh nứt toác thân: Đáy rãnh tối sẫm đồng nhất, không có chấm trắng bên trong.
    3. Gờ men bắt sáng: Nằm ở mép ngoài bờ nứt đón sáng.
    """
    out = canvas.copy().astype(np.float32)
    xc0, yc0, cos0 = geo.surface_to_camera(start_theta, start_y)
    if xc0 is None:
        return canvas, None
        
    all_cam_pts = []
    
    # 1. VỆT CÀO MA SÁT MEN TRẮNG KHỞI ĐẦU (Glaze Scratch Streak liên tục)
    sc_len = int(12.0 * geo.px_per_mm)
    sc_rad = np.radians(base_angle_deg - 20)
    for st in range(sc_len):
        sx = int(xc0 + st * np.sin(sc_rad) * cos0)
        sy = int(yc0 + st * np.cos(sc_rad))
        if 0 <= sx < geo.w and 0 <= sy < geo.h and geo.mask[sy, sx] > 0:
            out[sy, sx] = np.clip(out[sy, sx] * 0.35 + np.array([245.0, 248.0, 252.0]) * 0.65, 0, 255)
            all_cam_pts.append((sx, sy))

    # 2. RÃNH NỨT TOÁC THÂN PHÂN NHÁNH LỚN
    branches = [
        (start_theta, float(start_y), base_angle_deg, length_mm, length_mm, 3.5, True)
    ]
    
    branch_draw_data = []
    while branches:
        c_th, c_y, cur_ang, rem_l, tot_l, cur_thick, is_main = branches.pop(0)
        pts = []
        step_mm = 1.0
        
        while rem_l > 0:
            prog = 1.0 - (rem_l / max(0.1, tot_l))
            rem_l -= step_mm
            iy = int(np.clip(c_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(c_th) >= np.pi / 2.05:
                break
                
            cur_ang += np.random.choice([-16, -8, 0, 8, 16]) + np.random.uniform(-4, 4)
            cur_ang = cur_ang * 0.88 + base_angle_deg * 0.12
            rad = np.radians(cur_ang)
            
            step_px = step_mm * geo.px_per_mm
            d_th = (step_px * np.sin(rad)) / r
            c_th += d_th
            c_y += step_px * np.cos(rad)
            
            xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    w_prog = cur_thick * (1.0 - prog * 0.5)
                    pts.append((float(xc), float(yc), float(cos_th), float(prog), float(w_prog)))
                    all_cam_pts.append((int(xc), int(yc)))
                    
            if is_main and (0.30 < prog < 0.40 or 0.60 < prog < 0.70) and np.random.rand() < 0.14 and len(branches) < 2:
                fork_ang = cur_ang + np.random.choice([-52, 48])
                branches.append((c_th, c_y, fork_ang, float(np.random.uniform(20.0, 35.0)), 35.0, max(1.5, cur_thick * 0.6), False))
                
        if len(pts) > 3:
            branch_draw_data.append(pts)

    if not branch_draw_data:
        return canvas, None

    light_dir = np.array([-0.6, -0.8], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    for pts in branch_draw_data:
        for i in range(len(pts) - 1):
            p1 = np.array([pts[i][0], pts[i][1]])
            p2 = np.array([pts[i+1][0], pts[i+1][1]])
            cos_th = pts[i][2]
            w_px = max(1, int(round(pts[i][4] * max(cos_th, 0.4))))
            
            p1_i = (int(round(p1[0])), int(round(p1[1])))
            p2_i = (int(round(p2[0])), int(round(p2[1])))
            
            # 1. Rãnh tối hốc sâu đồng nhất
            cv2.line(out, p1_i, p2_i, (28.0, 30.0, 32.0), thickness=w_px, lineType=cv2.LINE_AA)
            
            # 2. Viền đón sáng men thủy tinh nằm ngoài mép rãnh
            seg_vec = p2 - p1
            seg_len = np.linalg.norm(seg_vec)
            if seg_len > 0.2:
                tangent = seg_vec / seg_len
                normal = np.array([-tangent[1], tangent[0]])
                if np.dot(normal, light_dir) < 0:
                    normal = -normal
                    
                outer_offset = max(1.5, (w_px / 2.0) + 0.8)
                hl_p1 = (int(round(p1[0] + normal[0] * outer_offset)), int(round(p1[1] + normal[1] * outer_offset)))
                hl_p2 = (int(round(p2[0] + normal[0] * outer_offset)), int(round(p2[1] + normal[1] * outer_offset)))
                
                if 0 <= hl_p1[0] < geo.w and 0 <= hl_p1[1] < geo.h and geo.mask[hl_p1[1], hl_p1[0]] > 0:
                    cv2.line(out, hl_p1, hl_p2, (250.0, 252.0, 245.0), thickness=1, lineType=cv2.LINE_AA)

    arr = np.array(all_cam_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    bbox = (int(bx), int(by), int(bx2 - bx), int(by2 - by))
    return np.clip(out, 0, 255).astype(np.uint8), bbox


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[CLEAN CRACKS] Nạp bình {target_vase}...")
    geo = Vase3DSurfaceModel(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(777)

    # 1. Cấy Nứt To 1 (Xẻ miệng) sạch sẽ
    print("[1/2] Cấy Nứt To 1 (Xẻ Miệng) - Đáy tối sâu liên tục, không chấm trắng trong lòng...")
    canvas_to1, bbox_to1 = apply_macro_crack_rim_clean(
        geo, clean_canvas,
        start_theta=-0.14,
        length_mm=85.0,
        base_angle_deg=18.0
    )

    # 2. Cấy Nứt To 2 (Xẻ thân) sạch sẽ
    print("[2/2] Cấy Nứt To 2 (Xẻ Thân) - Đáy tối sâu liên tục, vệt cào xước ngoài bề mặt...")
    canvas_to2, bbox_to2 = apply_macro_crack_body_clean(
        geo, clean_canvas,
        start_theta=0.15,
        start_y=int(geo.h * 0.34),
        length_mm=95.0,
        base_angle_deg=52.0
    )

    exp_dir = "training/experiments/verify_crack_clean"
    os.makedirs(exp_dir, exist_ok=True)

    # Crop cận cảnh Nứt To 1 (Miệng)
    bx, by, bw, bh = bbox_to1
    pad = 25
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
    crop_clean_1 = clean_canvas[y1:y2, x1:x2].copy()
    crop_to1 = canvas_to1[y1:y2, x1:x2].copy()
    comp_to1 = np.hstack([crop_clean_1, crop_to1])
    cv2.putText(comp_to1, "Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comp_to1, "Nut To 1 (Sach Long Ranh, Khong Cham)", (crop_clean_1.shape[1] + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(exp_dir, "crop_clean_nut_to_1.png"), comp_to1)

    # Crop cận cảnh Nứt To 2 (Thân)
    bx, by, bw, bh = bbox_to2
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)
    crop_clean_2 = clean_canvas[y1:y2, x1:x2].copy()
    crop_to2 = canvas_to2[y1:y2, x1:x2].copy()
    comp_to2 = np.hstack([crop_clean_2, crop_to2])
    cv2.putText(comp_to2, "Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comp_to2, "Nut To 2 (Sach Long Ranh, Khong Cham)", (crop_clean_2.shape[1] + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(exp_dir, "crop_clean_nut_to_2.png"), comp_to2)

    # Ghép bảng tổng hợp đối chiếu
    img_small = cv2.imread("C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32/crop_3d_crack_conforming.png")
    p1_raw = img_small[:175, :]
    target_w = 720
    p1 = cv2.resize(p1_raw, (target_w, int(p1_raw.shape[0] * target_w / p1_raw.shape[1])))
    cv2.rectangle(p1, (0, 0), (target_w, 26), (25, 25, 25), -1)
    cv2.putText(p1, "1. [NUT NHO] Ran Toc Men Vi Mo 1.5px (Da Duyet)", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)

    p2 = cv2.resize(comp_to1, (target_w, int(comp_to1.shape[0] * target_w / comp_to1.shape[1])))
    cv2.rectangle(p2, (0, 0), (target_w, 26), (25, 25, 25), -1)
    cv2.putText(p2, "2. [NUT TO 1] Xe Mieng - Long Ranh Toi Sau Dong Nhat, Vien Sang Ngoai Me", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)

    p3 = cv2.resize(comp_to2, (target_w, int(comp_to2.shape[0] * target_w / comp_to2.shape[1])))
    cv2.rectangle(p3, (0, 0), (target_w, 26), (25, 25, 25), -1)
    cv2.putText(p3, "3. [NUT TO 2] Xe Than - Long Ranh Toi Sau Dong Nhat, Vet Cao Ngoai Mat Men", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 200, 255), 1, cv2.LINE_AA)

    divider = np.full((6, target_w, 3), 45, dtype=np.uint8)
    board = np.vstack([p1, divider, p2, divider, p3])

    board_path = "C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32/clean_3_cracks_board.png"
    cv2.imwrite(board_path, board)
    print(f"[DONE] Đã lưu bảng sạch hoàn toàn tại: {board_path}")

if __name__ == "__main__":
    main()
