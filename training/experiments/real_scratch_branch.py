"""
Mô phỏng Vết Trầy Xước Men Thực Tế (Cắt ngang cành cây hoa văn B10)
Dựa trên thực tiễn thị giác mắt người ngoài đời:
1. Khi cào qua nét vẽ đen (cành cây): Cào tróc lớp mực lộ cốt gốm sáng -> Hiện lên thành vệt xước MÀU TRẮNG SÁNG / NGÀ PHẤN làm trầy rách nét vẽ.
2. Hiện tượng vấp rạch ngắt quãng (Slip-stick chattering): Chỗ đậm chỗ nhạt, có đoạn đứt quãng li ti do trượt trên men bóng.
3. Hai đầu vuốt nhọn tự nhiên (Tapered ends).
4. Có 1-2 vệt xước mờ nhỏ chạy kèm theo do vật cào rung lắc.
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


def apply_real_glaze_scratch(geo: Vase3DGeometry, canvas: np.ndarray,
                             start_theta: float, start_y: int,
                             length_mm: float = 65.0, angle_deg: float = 40.0):
    """
    Tạo vết trầy xước men thật sự cắt qua cành cây:
    - Khi cắt qua nét vẽ tối màu: Cào rách mực, tạo vệt trầy MÀU TRẮNG SÁNG (#ECE7DF).
    - Khi đi trên men trắng: Vệt rãnh xước mờ nhám có viền bắt sáng óng ánh.
    - Có hiện tượng vấp nhát gừng (slip-stick chattering), đứt quãng li ti, vuốt nhọn 2 đầu.
    """
    iy = int(np.clip(start_y, 0, geo.h - 1))
    r = geo.radius[iy]
    if r <= 10:
        return canvas, None
        
    rad = np.radians(angle_deg)
    curr_th = start_theta
    curr_y = float(start_y)
    
    # Sinh các điểm theo đường trượt tự nhiên trên mặt cong 3D
    pts = []
    step = 1.5
    rem_len = float(length_mm)
    total_steps = int(rem_len / step)
    
    step_idx = 0
    while rem_len > 0:
        rem_len -= step
        step_idx += 1
        iy = int(np.clip(curr_y, 0, geo.h - 1))
        r = geo.radius[iy]
        if r <= 10 or abs(curr_th) >= np.pi / 2.05:
            break
            
        # Dao động nhỏ tự nhiên khi tì đè vật nhọn
        d_th = (step * np.sin(rad) + np.random.uniform(-0.10, 0.10)) / r
        curr_th += d_th
        curr_y += step * np.cos(rad) + np.random.uniform(-0.10, 0.10)
        
        xc, yc, cos_th = geo.surface_to_camera(curr_th, curr_y)
        if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
            if geo.mask[int(yc), int(xc)] > 0:
                # Tiến trình từ 0.0 -> 1.0 dọc chiều dài vết xước
                progress = step_idx / max(1, total_steps)
                pts.append((int(xc), int(yc), cos_th, progress))

    if len(pts) < 6:
        return canvas, None

    all_pts = []
    
    # -------------------------------------------------------------
    # 1. SINH CÁC ĐƯỜNG XƯỚC PHỤ LI TI CHẠY KÈM THEO (Collateral Scratches)
    # Vật cào rung lắc cọ xát tạo 1-2 sợi xước mờ nhỏ song song bên cạnh
    # -------------------------------------------------------------
    for side in [-1, 1]:
        if np.random.rand() < 0.65:
            offset_dist = np.random.uniform(2.0, 4.5) * side
            sub_pts = []
            # Chỉ cào xước phụ ở một đoạn ngắn (30-60% chiều dài)
            start_sub = np.random.uniform(0.15, 0.35)
            end_sub = np.random.uniform(0.60, 0.85)
            
            for p in pts:
                if start_sub <= p[3] <= end_sub:
                    nx = -np.sin(rad) * offset_dist
                    ny = np.cos(rad) * offset_dist
                    sp_x = int(p[0] + nx)
                    sp_y = int(p[1] + ny)
                    if 0 <= sp_x < geo.w and 0 <= sp_y < geo.h and geo.mask[sp_y, sp_x] > 0:
                        sub_pts.append((sp_x, sp_y))
                        
            if len(sub_pts) > 2:
                for k in range(len(sub_pts) - 1):
                    # Bỏ qua ngẫu nhiên vài đoạn mô phỏng vấp trượt
                    if np.random.rand() < 0.20:
                        continue
                    p_a, p_b = sub_pts[k], sub_pts[k+1]
                    orig_sub = canvas[p_a[1], p_a[0]].astype(np.float32)
                    lum_sub = 0.299 * orig_sub[2] + 0.587 * orig_sub[1] + 0.114 * orig_sub[0]
                    if lum_sub < 135: # Trên nền hoa văn tối: xước phụ màu sáng
                        sub_color = np.clip(orig_sub + 45.0, 0, 255).astype(np.uint8)
                    else: # Trên nền men sáng: xước phụ hơi mờ nhạt
                        sub_color = np.clip(orig_sub * 0.88, 0, 255).astype(np.uint8)
                    cv2.line(canvas, p_a, p_b, tuple(int(c) for c in sub_color), thickness=1, lineType=cv2.LINE_AA)

    # -------------------------------------------------------------
    # 2. VẼ VẾT XƯỚC CHÍNH (THE REAL SCRATCH TRACK)
    # -------------------------------------------------------------
    for i in range(len(pts) - 1):
        p1 = (pts[i][0], pts[i][1])
        p2 = (pts[i+1][0], pts[i+1][1])
        cos_th = pts[i][2]
        prog = pts[i][3]
        all_pts.extend([p1, p2])
        
        # Hiện tượng VẤP NGẮT QUÃNG (Chattering / Slip-stick):
        # Có những điểm cực nhỏ bị nhấc lên, không cào liên tục 100%
        if np.random.rand() < 0.10 and (0.2 < prog < 0.8):
            continue
            
        # Hai đầu vết xước vuốt nhọn tự nhiên:
        # Giữa vết xước dày dặn hơn (tì mạnh nhất)
        taper_factor = np.sin(prog * np.pi) # 0 ở 2 đầu, 1 ở giữa
        taper_factor = np.clip(taper_factor, 0.25, 1.0)
        
        # Lấy mẫu màu nền gốc tại điểm đang xét
        orig_bgr = canvas[p1[1], p1[0]].astype(np.float32)
        # Độ sáng của pixel nền (Luminance)
        luminance = 0.299 * orig_bgr[2] + 0.587 * orig_bgr[1] + 0.114 * orig_bgr[0]
        
        # =========================================================
        # TRƯỜNG HỢP A: VẾT XƯỚC CÀO QUA CÀNH CÂY ĐEN / HOA VĂN TỐI (L < 140)
        # Bóc tách lớp mực đen, bộc lộ cốt gốm sáng màu -> MÀU TRẮNG SÁNG!
        # =========================================================
        if luminance < 140:
            # Màu trắng ngà phấn của cốt sứ Bát Tràng cọ xước (#ECE7DF)
            chalky_white = np.array([218, 225, 230], dtype=np.float32)
            # Thêm vi mô hạt nhám gốm
            chalky_white += np.random.uniform(-6, 6, 3)
            
            # Trầy sáng cành cây ra với độ đậm phụ thuộc lực tì
            scratch_thickness = 2 if (taper_factor > 0.6 and cos_th > 0.5) else 1
            cv2.line(canvas, p1, p2, tuple(int(c) for c in chalky_white), thickness=scratch_thickness, lineType=cv2.LINE_AA)
            
            # Mép nét vẽ bị sứt mẻ xơ xác nhẹ hai bên
            if np.random.rand() < 0.35:
                jit_x = p1[0] + np.random.choice([-1, 1])
                jit_y = p1[1] + np.random.choice([-1, 1])
                if 0 <= jit_x < geo.w and 0 <= jit_y < geo.h:
                    canvas[jit_y, jit_x] = np.clip(chalky_white * 0.92, 0, 255).astype(np.uint8)

        # =========================================================
        # TRƯỜNG HỢP B: VẾT XƯỚC ĐI TRÊN NỀN MEN TRẮNG (L >= 140)
        # Rãnh men mờ nhám: sườn hứng sáng bắt bóng óng ánh, lòng rãnh mờ xám nhẹ
        # =========================================================
        else:
            # Lòng rãnh xước mờ nhám (không vẽ đen sì, chỉ mờ đục xám nhẹ do khúc xạ)
            scratch_matte = np.clip(orig_bgr * (0.80 + 0.10 * (1.0 - taper_factor)), 130, 220)
            cv2.line(canvas, p1, p2, tuple(int(c) for c in scratch_matte), thickness=1, lineType=cv2.LINE_AA)
            
            # Gờ men bắt sáng sắc lẹm (1px Specular Catchlight) ở mép sườn hứng sáng
            hl_x = p1[0] + 1
            hl_y = p1[1] - 1
            if 0 <= hl_x < geo.w and 0 <= hl_y < geo.h and geo.mask[hl_y, hl_x] > 0:
                orig_hl = canvas[hl_y, hl_x].astype(np.float32)
                # Lóe sáng trắng men thủy tinh
                hl_color = np.clip(orig_hl + (35.0 * cos_th * taper_factor), 0, 255).astype(np.uint8)
                canvas[hl_y, hl_x] = hl_color

    arr = np.array(all_pts)
    bx, by = np.min(arr, axis=0)
    bx2, by2 = np.max(arr, axis=0)
    return canvas, (int(bx), int(by), int(bx2 - bx), int(by2 - by))


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[REAL SCRATCH] Nạp ảnh bình B10: {nb_path}")
    geo = Vase3DGeometry(nb_path)

    clean_canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    clean_canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]

    np.random.seed(999)

    # Vị trí chọn lọc: Cắt ngang cành cây chính diện của bình B10 (nơi có nét mực đen dày và rõ nhất)
    # Tọa độ mặt cong: theta = -0.05 rad (gần chính giữa), y = 35% chiều cao thân bình
    # Hướng cào: nghiêng 48 độ cắt chéo qua thân cành cây
    print("[REAL SCRATCH] Cấy vết trầy xước men thực tế cắt ngang cành cây đen...")
    canvas_scratched = clean_canvas.copy()
    canvas_scratched, bbox = apply_real_glaze_scratch(
        geo, canvas_scratched,
        start_theta=-0.08,
        start_y=int(geo.h * 0.33),
        length_mm=75.0,
        angle_deg=46.0
    )

    exp_dir = "training/experiments"
    os.makedirs(exp_dir, exist_ok=True)

    # Lưu ảnh toàn cảnh
    out_all_path = os.path.join(exp_dir, "real_scratch_overall.png")
    cv2.imwrite(out_all_path, canvas_scratched)

    # Cắt CROP CỰC CẬN CẢNH (Extreme Close-up) đúng ngay chỗ cành cây bị cào trầy để mắt người nhìn rõ từng pixel
    y_center = int(geo.h * 0.36)
    xc_cam, _, _ = geo.surface_to_camera(-0.02, y_center)
    x_mid = int(xc_cam)
    
    crop_h = 160
    crop_w = 200
    y1, y2 = max(0, y_center - crop_h//2), min(geo.h, y_center + crop_h//2)
    x1, x2 = max(0, x_mid - crop_w//2), min(geo.w, x_mid + crop_w//2)

    crop_clean = clean_canvas[y1:y2, x1:x2].copy()
    crop_damaged = canvas_scratched[y1:y2, x1:x2].copy()

    # Thêm chú thích
    cv2.putText(crop_clean, "Binh Chuan (Canh cay nguyen)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(crop_damaged, "Trai Xuoc That (Trang rach muc)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

    comp_crop = np.hstack([crop_clean, crop_damaged])
    crop_comp_path = os.path.join(exp_dir, "real_scratch_branch_crop.png")
    cv2.imwrite(crop_comp_path, comp_crop)

    print(f"[DONE] Đã xuất xong ảnh kiểm chứng thực tế!")
    print(f" - BBox: {bbox}")
    print(f" - Ảnh cận cảnh so sánh: {crop_comp_path}")

if __name__ == "__main__":
    main()
