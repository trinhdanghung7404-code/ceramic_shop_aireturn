"""
Phiên bản V3: Vết nứt men sứ chuẩn thực tế 100%:
1. KHÔNG MÀU ĐEN: Chỉ có sợi chỉ xám khói siêu nhỏ (0.5px) ở lõi.
2. GRADIENT CHUYỂN MƯỢT: Tán xạ quang học trong lòng men thủy tinh, chuyển màu từ xám nhạt lan tỏa mượt mà ra men trắng.
3. KHÔNG THẲNG DÀI: Nứt ngoằn ngoèo ziczac theo đứt gãy giòn (brittle micro-fracture), có các nhánh cụt nhỏ, hai đầu mờ dần rồi biến mất.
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


def apply_real_tortuous_crack(geo: Vase3DGeometry, canvas: np.ndarray,
                              start_theta: float, start_y: int,
                              length_mm: float = 45.0, base_angle_deg: float = 55.0):
    """
    VẾT NỨT MEN SỨ V3 (CHUẨN GRADIENT, SIÊU MẢNH, NGOẰN NGOÈO TỰ NHIÊN):
    - Hình dạng: Đứt gãy giòn ziczac góc nhọn (brittle tortuous path), ngắn vừa phải (45mm), có nhánh cụt nhỏ.
    - Màu sắc: KHÔNG ĐEN. Lõi chỉ là sợi xám khói siêu nhỏ (0.5px).
    - Gradient: Tán xạ quang học trong lòng men, chuyển mượt mà lan tỏa ra ngoài.
    - Hai đầu: Mờ dần và biến mất hoàn toàn.
    """
    iy = int(np.clip(start_y, 0, geo.h - 1))
    r = geo.radius[iy]
    if r <= 10:
        return canvas, None
        
    # Tạo các nhánh nứt (nhánh chính + 1 nhánh phụ ngắn)
    branches = [
        (start_theta, float(start_y), base_angle_deg, float(length_mm), True),
    ]
    
    # Layer gradient độ sâu rãnh nứt vi mô (float 0.0 -> 1.0)
    fracture_intensity = np.zeros((geo.h, geo.w), dtype=np.float32)
    specular_map = np.zeros((geo.h, geo.w), dtype=np.float32)
    all_cam_pts = []
    
    while branches:
        c_th, c_y, cur_angle, rem_l, is_main = branches.pop(0)
        total_branch_l = rem_l
        step = 1.0 # bước nhảy cực ngắn để tạo độ ngoằn ngoèo ziczac
        b_pts = []
        
        while rem_l > 0:
            rem_l -= step
            iy = int(np.clip(c_y, 0, geo.h - 1))
            r = geo.radius[iy]
            if r <= 10 or abs(c_th) >= np.pi / 2.05:
                break
                
            # ĐỨT GÃY GIÒN NGOẰN NGOÈO: Đổi hướng góc nhọn ngẫu nhiên liên tục
            # Không đi thẳng tuột, mà bị khựng và gập góc ziczac
            angle_jitter = np.random.choice([-15, -8, 0, 8, 15]) + np.random.uniform(-4, 4)
            cur_angle += angle_jitter
            rad = np.radians(cur_angle)
            
            d_th = (step * np.sin(rad)) / r
            c_th += d_th
            c_y += step * np.cos(rad)
            
            xc, yc, cos_th = geo.surface_to_camera(c_th, c_y)
            if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
                if geo.mask[int(yc), int(xc)] > 0:
                    prog = 1.0 - (rem_l / max(1.0, total_branch_l))
                    b_pts.append((float(xc), float(yc), cos_th, prog))
                    all_cam_pts.append((int(xc), int(yc)))
                    
            # Tách 1 nhánh con ngắn (chỉ dài 15-20mm rồi tịt ngòi)
            if is_main and rem_l < total_branch_l * 0.6 and rem_l > total_branch_l * 0.3 and np.random.rand() < 0.05 and len(branches) == 0:
                fork_ang = cur_angle + np.random.choice([-45, 50])
                branches.append((c_th, c_y, fork_ang, float(np.random.uniform(12.0, 20.0)), False))
                
        if len(b_pts) > 2:
            for k in range(len(b_pts) - 1):
                p1 = (int(b_pts[k][0]), int(b_pts[k][1]))
                p2 = (int(b_pts[k+1][0]), int(b_pts[k+1][1]))
                cos_th = b_pts[k][2]
                prog = b_pts[k][3]
                
                # HAI ĐẦU MỜ DẦN RỒI BIẾN MẤT (Fade out):
                # Ở giữa vết nứt thì đậm nhất (nhưng vẫn chỉ là xám khói nhẹ)
                fade_factor = np.sin(prog * np.pi) # 0 ở 2 đầu, 1 ở giữa
                fade_factor = np.clip(fade_factor, 0.0, 1.0)
                
                # Độ sâu nứt vi mô: chỉ 0.35 -> 0.55 (CỰC KỲ NHẸ, KHÔNG ĐEN)
                fissure_val = float(0.45 * fade_factor * max(cos_th, 0.3))
                
                # Vẽ sợi chỉ nứt siêu thanh mảnh 1px
                cv2.line(fracture_intensity, p1, p2, fissure_val, thickness=1, lineType=cv2.LINE_AA)
                
                # Sườn men hứng sáng có ánh khúc xạ men thủy tinh siêu mảnh
                if np.random.rand() < 0.60:
                    hl_x, hl_y = p1[0] + 1, p1[1]
                    if 0 <= hl_x < geo.w and 0 <= hl_y < geo.h:
                        specular_map[hl_y, hl_x] = float(0.35 * fade_factor * cos_th)

    if len(all_cam_pts) < 6:
        return canvas, None

    # -------------------------------------------------------------
    # GRADIENT TÁN XẠ QUANG HỌC TRONG LÒNG MEN THỦY TINH
    # Làm mờ Gaussian để rãnh nứt lan tỏa gradient cực mượt sang hai bên men
    # Lõi ở giữa hơi sẫm nhẹ, lan dần ra ngoài mờ đục tự nhiên
    # -------------------------------------------------------------
    fracture_gradient = cv2.GaussianBlur(fracture_intensity, (5, 5), 0.85)
    specular_gradient = cv2.GaussianBlur(specular_map, (3, 3), 0.5)

    affected = np.where((fracture_gradient > 0.02) & (geo.mask > 0))
    out = canvas.copy().astype(np.float32)
    
    for yp, xp in zip(affected[0], affected[1]):
        grad_val = fracture_gradient[yp, xp] # từ 0.02 -> 0.45
        spec_val = specular_gradient[yp, xp]
        
        orig_c = out[yp, xp]
        
        # GRADIENT MÀU:
        # Không tô màu đen! Chỉ làm sẫm nhẹ màu men nền tự nhiên theo gradient
        # Ở lõi sẫm nhất: màu men nền chỉ giảm 25% - 35% độ sáng (màu xám khói men ngà)
        dark_factor = 1.0 - (grad_val * 0.70)
        new_c = orig_c * dark_factor
        
        # Thêm vệt sáng men thủy tinh khúc xạ bên sườn
        new_c += spec_val * 30.0
        
        out[yp, xp] = np.clip(new_c, 0, 255)

    arr = np.array(all_cam_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    return out.astype(np.uint8), (int(bx), int(by), int(bx2 - bx), int(by2 - by))


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[V3] Nạp ảnh bình B10: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(888)

    # Cấy vết nứt V3: ngắn vừa phải (45mm), ngoằn ngoèo ziczac, gradient khói mờ, lõi siêu mảnh
    print("[V3] Đang cấy vết nứt men chuẩn thực tế V3 (Gradient mượt, không đen, ziczac)...")
    canvas_v3, bbox = apply_real_tortuous_crack(
        geo, clean_canvas,
        start_theta=0.15,
        start_y=int(geo.h * 0.36),
        length_mm=42.0,
        base_angle_deg=58.0
    )

    exp_dir = "training/experiments/verify_v3"
    os.makedirs(exp_dir, exist_ok=True)

    # Cắt crop cực cận cảnh để kiểm tra từng pixel gradient
    bx, by, bw, bh = bbox
    pad = 25
    y1, y2 = max(0, by - pad), min(geo.h, by + bh + pad)
    x1, x2 = max(0, bx - pad), min(geo.w, bx + bw + pad)

    crop_clean = clean_canvas[y1:y2, x1:x2].copy()
    crop_v3 = canvas_v3[y1:y2, x1:x2].copy()

    # Ảnh so sánh Trước vs Sau
    cv2.putText(crop_clean, "Binh Chuan Goc", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(crop_v3, "Nut Men V3 (Gradient, Ziczac, Khong Den)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

    comp_crop = np.hstack([crop_clean, crop_v3])
    comp_path = os.path.join(exp_dir, "crop_v3_tortuous_crack_gradient.png")
    cv2.imwrite(comp_path, comp_crop)

    cv2.imwrite(os.path.join(exp_dir, "vase_v3_overall.png"), canvas_v3)
    print(f"[DONE] Đã xuất xong ảnh kiểm chứng V3 tại: {comp_path}")

if __name__ == "__main__":
    main()
