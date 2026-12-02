"""
VẾT NỨT MEN SỨ ĂN THEO ĐỘ CONG 3D (3D Curved Conforming Crack)
Triển khai đúng yêu cầu của người dùng:
1. Quỹ đạo đứt gãy giòn (Brittle fracture) uốn lượn và co dẹp phối cảnh theo mặt cong 3D (cos_theta).
2. Đường nứt xẻ tự nhiên từ vành miệng ăn sâu xuống cổ/vai bình HOẶC uốn lượn quanh sườn bình.
3. Cặp khúc xạ men thủy tinh: Gờ bắt sáng men (+22) + khe rãnh rạn bóng đổ (-35), rộng chỉ 1.5 - 2.0px.
4. Hai đầu vuốt thon mờ dần hòa tan vào men ngà nguyên bản.
"""

import os
import sys
import cv2
import numpy as np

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
        vase_h_px = row_indices[-1] - row_indices[0] if len(row_indices) > 0 else self.h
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
            self.radius[valid_y] = np.convolve(self.radius[valid_y], k, mode='same')
            self.xc[valid_y] = np.convolve(self.xc[valid_y], k, mode='same')
            
        # Bản đồ pháp tuyến Normal Map
        self.normal_map = np.zeros((self.h, self.w, 3), dtype=np.float32)
        self.cos_map = np.zeros((self.h, self.w), dtype=np.float32)
        
        for y in range(self.h):
            r = self.radius[y]
            c = self.xc[y]
            if np.isnan(c) or r <= 5.0:
                continue
            dr_dy = 0.0
            if 0 < y < self.h - 1 and not np.isnan(self.radius[y-1]) and not np.isnan(self.radius[y+1]):
                dr_dy = (self.radius[y+1] - self.radius[y-1]) / 2.0
                
            xl = max(0, int(c - r))
            xr = min(self.w, int(c + r) + 1)
            for x in range(xl, xr):
                dx = x - c
                if abs(dx) < r and self.mask[y, x] > 0:
                    sin_th = np.clip(dx / r, -0.999, 0.999)
                    cos_th = np.sqrt(1.0 - sin_th**2)
                    self.cos_map[y, x] = cos_th
                    nx = sin_th
                    ny = -dr_dy / max(r, 10.0)
                    nz = cos_th
                    norm = np.hypot(np.hypot(nx, ny), nz)
                    self.normal_map[y, x] = [nx / norm, ny / norm, nz / norm]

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


def apply_true_3d_conforming_crack(geo: Vase3DSurfaceModel, canvas: np.ndarray,
                                   start_theta: float = 0.15, start_y: int = 300,
                                   length_mm: float = 55.0, base_angle_deg: float = 52.0):
    """
    VẾT NỨT MEN ĂN THEO ĐỘ CONG 3D (3D Surface Conforming Crack):
    - Đứt gãy giòn uốn lượn từ vùng thân giữa chạy vòng ra sườn cong.
    - Càng ra gần mép sườn bình (theta tăng), vết nứt TỰ ĐỘNG BỊ CO DẸP NGANG theo cos(theta).
    - Vết nứt có 1 nhánh chính + 1 nhánh con ngắn (micro-fork 12mm) rẽ góc 45 độ rồi vuốt nhọn biến mất.
    - Cặp quang học thủy tinh: Gờ bắt sáng men (+22) + rãnh tối vi mô (-35), rộng chỉ 1.5 - 2.0px.
    """
    # 1. Sinh các đoạn nứt trên hệ tọa độ mặt cong 3D (theta, y)
    branches = [
        # (theta, y, cur_angle, remaining_len_mm, total_len_mm, is_main)
        (start_theta, float(start_y), base_angle_deg, length_mm, length_mm, True)
    ]
    
    segments = []
    
    while branches:
        c_th, c_y, cur_ang, rem_l, tot_l, is_main = branches.pop(0)
        pts = []
        step_mm = 0.8
        
        while rem_l > 0:
            rem_l -= step_mm
            iy = int(np.clip(c_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(c_th) >= np.pi / 2.05:
                break
                
            # ĐỨT GÃY GIÒN: Gập góc tinh thể nhọn ziczac
            facet_jitter = np.random.choice([-16, -10, -5, 0, 5, 10, 16]) + np.random.uniform(-3, 3)
            cur_ang += facet_jitter
            # Hồi quy nhẹ về hướng ứng suất chính
            cur_ang = cur_ang * 0.88 + base_angle_deg * 0.12
            rad = np.radians(cur_ang)
            
            # Bước nhảy trên mặt cong 3D (tính theo milimet thực tế)
            step_px = step_mm * geo.px_per_mm
            d_th = (step_px * np.sin(rad)) / r
            c_th += d_th
            c_y += step_px * np.cos(rad)
            
            xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    prog = 1.0 - (rem_l / max(0.1, tot_l))
                    pts.append((float(xc), float(yc), float(cos_th), float(prog), is_main))
                    
            # Tách 1 nhánh con ngắn (micro-fork) ở khoảng 40% quãng đường
            if is_main and 0.35 < prog < 0.55 and np.random.rand() < 0.08 and len(branches) == 0:
                fork_ang = cur_ang + np.random.choice([-45, 48])
                branch_len = float(np.random.uniform(10.0, 16.0))
                branches.append((c_th, c_y, fork_ang, branch_len, branch_len, False))
                
        if len(pts) > 3:
            segments.append(pts)
            
    if not segments:
        return canvas, None

    out = canvas.copy().astype(np.float32)
    all_pts = []
    
    # Hướng ánh sáng phòng chụp (Key Light từ trên trái rọi vào)
    light_dir = np.array([-0.5, -0.8], dtype=np.float32)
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
            
            # Fade 2 đầu vết nứt (parabol mượt)
            fade = np.sin(prog * np.pi)
            if not is_main:
                fade *= (1.0 - prog) # Nhánh con vuốt nhọn nhanh
                
            seg_vec = p2 - p1
            seg_len = np.linalg.norm(seg_vec)
            if seg_len < 0.3:
                continue
                
            tangent = seg_vec / seg_len
            normal_2d = np.array([-tangent[1], tangent[0]], dtype=np.float32)
            
            # Hướng bình thường về phía nguồn sáng
            if np.dot(normal_2d, light_dir) < 0:
                normal_2d = -normal_2d
                
            # Duyệt từng bước vi mô 0.5 pixel dọc theo đoạn nứt
            n_micro = max(2, int(seg_len / 0.5))
            for step_i in range(n_micro):
                alpha = step_i / float(n_micro)
                mid_pt = p1 + tangent * (seg_len * alpha)
                
                # CO DẸP PHỐI CẢNH 3D: Khoảng cách giữa Highlight và Shadow bị ép dẹp theo cos_th!
                # Càng ra sườn cong (cos_th nhỏ), gờ nứt càng dẹt lại
                offset_px = max(0.35, 0.65 * cos_th)
                
                hl_pt = mid_pt + normal_2d * offset_px
                sh_pt = mid_pt - normal_2d * offset_px
                
                # Cường độ: Rất tinh tế, chuẩn quang học men sứ
                hl_val = float(24.0 * fade * max(0.25, cos_th))
                sh_factor = float(1.0 - (0.22 * fade * max(0.35, cos_th)))
                
                hx, hy = int(round(hl_pt[0])), int(round(hl_pt[1]))
                if 0 <= hx < geo.w and 0 <= hy < geo.h and geo.mask[hy, hx] > 0:
                    out[hy, hx] = np.clip(out[hy, hx] + hl_val, 0, 255)
                    
                sx, sy = int(round(sh_pt[0])), int(round(sh_pt[1]))
                if 0 <= sx < geo.w and 0 <= sy < geo.h and geo.mask[sy, sx] > 0:
                    out[sy, sx] = np.clip(out[sy, sx] * sh_factor, 0, 255)

    # Làm mềm siêu nhẹ 3x3 để hòa nhập vào hạt nhiễu ISO của ảnh chụp thật
    diff_mask = (np.abs(out - canvas.astype(np.float32)).sum(axis=-1) > 1.0).astype(np.uint8)
    diff_dilated = cv2.dilate(diff_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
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
    print(f"[3D CRACK] Đang dựng mô hình hình học 3D cho bình {target_vase}...")
    geo = Vase3DSurfaceModel(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(333)

    print("[3D CRACK] Đang cấy vết nứt uốn lượn ăn theo độ cong 3D (co dẹp cos_theta, quang học thủy tinh)...")
    canvas_crack, bbox = apply_true_3d_conforming_crack(
        geo, clean_canvas,
        start_theta=0.10,       # Bắt đầu gần chính diện
        start_y=int(geo.h * 0.32),
        length_mm=58.0,         # Dài 58mm uốn cong lượn ra sườn
        base_angle_deg=50.0
    )

    exp_dir = "training/experiments/verify_3d_crack"
    os.makedirs(exp_dir, exist_ok=True)

    bx, by, bw, bh = bbox
    print(f"[3D CRACK] Bounding box: x={bx}, y={by}, w={bw}, h={bh}")
    
    pad = 28
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)

    crop_clean = clean_canvas[y1:y2, x1:x2].copy()
    crop_crack = canvas_crack[y1:y2, x1:x2].copy()

    # Nạp bản V5 cũ (bị chê giả, quầng đen đục 10px) để đối chiếu
    v5_old = cv2.imread("training/experiments/verify_v5/vase_v5_overall.png")
    crop_v5 = v5_old[y1:y2, x1:x2].copy() if v5_old is not None else crop_clean.copy()

    cv2.putText(crop_clean, "Men Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(crop_crack, "Nut 3D An Theo Mat Cong (1:1)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)

    row_1x = np.hstack([crop_clean, crop_crack])
    
    # Phóng đại 3X để soi rõ từng pixel quang học và góc gập tinh thể
    h_c, w_c = crop_crack.shape[:2]
    crop_3x = cv2.resize(crop_crack, (w_c * 3, h_c * 3), interpolation=cv2.INTER_CUBIC)
    cv2.putText(crop_3x, "Phong Dai 3X: Cap Khuc Xa (Vien Sang + Khe Ram) Uon Theo Mat Cong 3D", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1, cv2.LINE_AA)

    row_1x_res = cv2.resize(row_1x, (crop_3x.shape[1], int(row_1x.shape[0] * crop_3x.shape[1] / row_1x.shape[1])))
    final_card = np.vstack([row_1x_res, crop_3x])

    crop_path = os.path.join(exp_dir, "crop_3d_crack_conforming.png")
    cv2.imwrite(crop_path, final_card)
    cv2.imwrite(os.path.join(exp_dir, "vase_3d_crack_overall.png"), canvas_crack)
    print(f"[DONE] Đã xuất xong ảnh kiểm chứng Vết Nứt 3D tại: {crop_path}")

if __name__ == "__main__":
    main()
