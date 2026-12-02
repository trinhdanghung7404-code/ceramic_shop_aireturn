"""
Thuật toán cấy lỗi siêu chân thực uốn theo mặt cong 3D (Photorealistic 3D Curved Surface Defect)
Loại bỏ hoàn toàn viền hoạt hình (cartoon outline), mô phỏng chính xác quang học men sứ:
1. Vết sứt mẻ (Chip): Cắn lẹm vào thành gốm hoặc bóc tách men, lộ cốt gốm nhám đục với bóng đổ rãnh (drop-shadow) và gờ phản xạ men thủy tinh (specular rim highlight).
2. Vết rạn nứt (Crack): Uốn lượn theo đường sinh 3D quanh thân bình, co ngắn thật theo góc xiên.
3. Vết ố men (Stain): Loang mờ mao dẫn theo màu nước chè / rỉ sắt tự nhiên.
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
            raise ValueError(f"Không thể mở ảnh RGBA từ: {rgba_path}")
            
        self.h, self.w = self.rgba.shape[:2]
        self.bgr = self.rgba[:, :, :3]
        self.alpha = self.rgba[:, :, 3]
        
        # Mask thân bình loại bỏ móc treo
        self.mask = (self.alpha > 200).astype(np.uint8) * 255
        self.mask[int(self.h * 0.90):, :] = 0
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(self.mask)
        if num_labels > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            self.mask = (labels == largest).astype(np.uint8) * 255
        self.mask = cv2.morphologyEx(self.mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        
        # Bán kính R(y) và Tâm Xc(y)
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
                    
        # Làm mượt đường biên
        valid_y = np.where(~np.isnan(self.xc))[0]
        if len(valid_y) > 20:
            k = np.ones(11) / 11.0
            self.radius[valid_y] = np.convolve(self.radius[valid_y], k, mode='same')
            self.xc[valid_y] = np.convolve(self.xc[valid_y], k, mode='same')

    def surface_to_xy(self, theta: float, y: float):
        """Ánh xạ từ tọa độ mặt cong 3D (theta, y) ra tọa độ pixel camera (x, y) kèm hệ số co ngắn cos(theta)"""
        iy = int(np.clip(y, 0, self.h - 1))
        r = self.radius[iy]
        c = self.xc[iy]
        if np.isnan(c) or r <= 0:
            return None, None, 0.0
        x = c + r * np.sin(theta)
        cos_th = np.cos(theta)
        return x, y, max(0.0, float(cos_th))


def apply_photorealistic_edge_chip(geo: PhotorealisticVase3D, canvas: np.ndarray, alpha_out: np.ndarray,
                                  center_y: int, chip_radius: int = 24, on_left: bool = True):
    """
    Tạo vết sứt mẻ gốm thật sự (Chipping Fracture):
    - Cắn lẹm tự nhiên vào thành gốm (Notch in silhouette).
    - KHÔNG viền hoạt hình đen (Zero cartoon borders).
    - Bên trong là cốt gốm nhám mờ màu trắng ngà/xám sáng (#E8E3D8) có độ sâu lún.
    - Gờ men bị vỡ có viền khúc xạ sáng nhẹ (Specular highlight) và bóng đổ lòng mẻ (Inner shadow).
    """
    iy = int(np.clip(center_y, 0, geo.h - 1))
    edge_x = geo.x_left[iy] if on_left else geo.x_right[iy]
    if np.isnan(edge_x):
        return canvas, alpha_out
        
    c = geo.xc[iy]
    r = geo.radius[iy]
    
    # Tâm vết mẻ nằm sát mép thành bình, thụt nhẹ vào trong 25-40% bán kính vết mẻ
    dir_inward = 1.0 if on_left else -1.0
    cx = edge_x + dir_inward * (chip_radius * 0.45)
    cy = float(center_y)
    
    # Tạo hình dáng vết vỡ tự nhiên (Conchoidal fracture bite)
    # Vết vỡ hình vỏ sò với các lát cong tự nhiên
    num_pts = 16
    angles = np.linspace(0, 2*np.pi, num_pts, endpoint=False)
    pts = []
    for a in angles:
        # Độ dẹt theo hướng cong mặt bình
        # Thành bình nghiêng -> elip xoay theo tiếp tuyến
        dy_scale = 1.15
        dx_scale = 0.75 # Co dẹt tự nhiên ở sườn cong
        noise_r = chip_radius * np.random.uniform(0.75, 1.25)
        px = cx + dx_scale * noise_r * np.cos(a)
        py = cy + dy_scale * noise_r * np.sin(a)
        pts.append([int(px), int(py)])
        
    poly = np.array(pts, dtype=np.int32)
    
    # Mask vùng mẻ
    chip_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.fillPoly(chip_mask, [poly], 255)
    # Vùng nằm trên thân bình
    chip_on_vase = cv2.bitwise_and(chip_mask, geo.mask)
    # Vùng cắn lẹm ra ngoài không gian (mất thịt gốm)
    notch_cut = cv2.bitwise_and(chip_mask, cv2.bitwise_not(geo.mask))
    
    if np.sum(chip_on_vase > 0) < 15:
        return canvas, alpha_out

    # 1. Cắn lẹm vào đường viền bình (Silhouette Notch):
    # Một góc mép ngoài cùng của bình bị vỡ bay mất -> khoét thủng alpha
    alpha_out[chip_mask > 0] = np.where(chip_on_vase[chip_mask > 0] > 0, 255, 0)
    
    # 2. Xương gốm bộc lộ bên trong (Ceramic Biscuit Body):
    # Lấy mẫu màu men xung quanh để pha màu cốt gốm hài hòa (thường là màu ngà, xám sáng, mờ ráp)
    local_area = canvas[max(0, int(cy - chip_radius*1.5)):min(geo.h, int(cy + chip_radius*1.5)),
                        max(0, int(cx - chip_radius*1.5)):min(geo.w, int(cx + chip_radius*1.5))]
    mean_color = np.median(local_area[local_area > 0].reshape(-1, 3), axis=0) if np.any(local_area > 0) else np.array([230, 230, 230])
    
    # Cốt gốm Bát Tràng: Màu đất sét trắng ngà/xám nhạt, độ phản xạ thấp hơn men bóng ~15-20%
    biscuit_base = np.clip(mean_color * 0.88 - np.array([10, 8, 5]), 160, 235).astype(np.float32)
    
    # Tạo texture thô ráp vi mô của hạt đất nung (Chalky / biscuit micro-texture)
    noise_grain = np.random.normal(0, 4.5, (geo.h, geo.w, 3)).astype(np.float32)
    biscuit_tex = np.clip(biscuit_base + noise_grain, 0, 255).astype(np.uint8)
    
    # 3. Đổ bóng hốc va đập (Inner Ambient Shadow) & Gờ bắt sáng men thủy tinh (Specular Lip Highlight):
    # Ánh sáng từ trên chiếu xuống -> Phía trên hốc mẻ có bóng đổ nhẹ, phía dưới gờ men bắt sáng
    dist_map = cv2.distanceTransform(chip_on_vase, cv2.DIST_L2, 3)
    max_d = np.max(dist_map) if np.max(dist_map) > 0 else 1.0
    depth_factor = np.clip(dist_map / max_d, 0.0, 1.0)
    
    # Bóng đổ ở nửa trên của vết mẻ
    y_coords, x_coords = np.where(chip_on_vase > 0)
    for y_p, x_p in zip(y_coords, x_coords):
        # Tính độ sâu: Càng ở giữa vết mẻ thì càng sâu vào trong xương gốm
        d = depth_factor[y_p, x_p]
        c_tex = biscuit_tex[y_p, x_p].astype(np.float32)
        
        # Bóng đổ tự nhiên theo góc tới
        norm_y = (y_p - cy) / max(chip_radius, 1)
        if norm_y < -0.1: # Nửa trên: bị gờ men che khuất tạo bóng
            c_tex *= (0.75 + 0.25 * (1.0 + norm_y))
        else: # Nửa dưới: hứng ánh sáng tán xạ
            c_tex *= (0.92 + 0.08 * norm_y)
            
        canvas[y_p, x_p] = np.clip(c_tex, 0, 255).astype(np.uint8)
        
    # 4. Viền mép men vỡ thủy tinh (Micro Specular Glaze Highlight):
    # Lớp men thủy tinh bị gãy tạo một đường ranh giới mảnh 1px có ánh khúc xạ
    contours, _ = cv2.findContours(chip_on_vase, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    highlight_mask = np.zeros((geo.h, geo.w), dtype=np.uint8)
    cv2.drawContours(highlight_mask, contours, -1, 255, 1)
    
    # Chỉ sáng ở nửa dưới hứng sáng (phản xạ men vỡ)
    for y_p, x_p in zip(*np.where(highlight_mask > 0)):
        if (y_p - cy) > 0 and geo.mask[y_p, x_p] > 0 and chip_on_vase[y_p, x_p] == 0:
            orig = canvas[y_p, x_p].astype(np.float32)
            canvas[y_p, x_p] = np.clip(orig + 30.0, 0, 255).astype(np.uint8)

    return canvas, alpha_out


def apply_photorealistic_curved_crack(geo: PhotorealisticVase3D, canvas: np.ndarray,
                                     start_theta: float, start_y: int, length: int = 180,
                                     curvature_dir: float = 1.0, is_structural: bool = True):
    """
    Tạo vết nứt uốn cong thật sự theo mặt bình 3D (3D Curvilinear Fracture):
    - Tọa độ nứt chạy theo mặt cong (theta, y).
    - Vết nứt uốn vòng qua thành bình, tự động co ngắn bề rộng khi ra mép cong theo cos(theta).
    - Lòng rãnh nứt tối do đứt gãy vật lý, viền men khúc xạ ánh sáng mảnh 1px.
    """
    curr_theta = start_theta
    curr_y = float(start_y)
    
    step_s = 2.0 # bước nhảy theo mm bề mặt
    pts_3d = []
    
    # Góc chạy theo đường trắc địa thân bình
    angle_rad = np.radians(45.0 if is_structural else 25.0) * curvature_dir
    
    rem_len = float(length)
    while rem_len > 0:
        rem_len -= step_s
        iy = int(np.clip(curr_y, 0, geo.h - 1))
        r = geo.radius[iy]
        if r <= 10 or abs(curr_theta) >= np.pi / 2.05:
            break
            
        # Biến thiên tự nhiên của vết nứt theo ứng suất kéo (jitter)
        d_theta_surf = (step_s * np.sin(angle_rad) + np.random.uniform(-0.6, 0.6))
        d_y = step_s * np.cos(angle_rad) + np.random.uniform(-0.4, 0.4)
        
        curr_theta += d_theta_surf / r
        curr_y += d_y
        
        xc, yc, cos_th = geo.surface_to_xy(curr_theta, curr_y)
        if xc is not None and 0 <= xc < geo.w and 0 <= yc < geo.h:
            if geo.mask[int(yc), int(xc)] > 0:
                pts_3d.append((int(xc), int(yc), cos_th))
                
        # Góc lượn nhẹ dần theo vòng cung thân bình
        angle_rad += np.radians(np.random.uniform(-6, 6))

    if len(pts_3d) < 5:
        return canvas
        
    for i in range(len(pts_3d) - 1):
        p1 = (pts_3d[i][0], pts_3d[i][1])
        p2 = (pts_3d[i+1][0], pts_3d[i+1][1])
        cos_th = pts_3d[i][2]
        
        # Bề rộng biểu kiến co ngắn theo độ nghiêng góc nhìn
        w_px = max(1, int((2.5 if is_structural else 1.2) * max(cos_th, 0.35)))
        
        # Lấy màu men nền tại điểm đó để làm tối tự nhiên (Multiplicative Shading)
        # Không dùng màu đen kịt cứng ngắc, mà nhân độ tối với men nền
        y_m, x_m = p1[1], p1[0]
        bg_c = canvas[y_m, x_m].astype(np.float32)
        # Rãnh nứt ăn sâu vào men: tối đi 75-85%
        crack_c = (bg_c * (0.18 if is_structural else 0.30)).astype(np.uint8)
        
        cv2.line(canvas, p1, p2, tuple(int(x) for x in crack_c), thickness=w_px, lineType=cv2.LINE_AA)
        
        # Viền bắt sáng mảnh (1px) ở sườn đối diện
        if np.random.rand() < 0.7:
            hl_x = p1[0] + 1
            hl_y = p1[1]
            if 0 <= hl_x < geo.w and geo.mask[hl_y, hl_x] > 0:
                orig_c = canvas[hl_y, hl_x].astype(np.float32)
                canvas[hl_y, hl_x] = np.clip(orig_c + (28.0 * cos_th), 0, 255).astype(np.uint8)

    return canvas


def main():
    target_vase = "B10"
    nb_path = f"data/ghost_overlays/{target_vase}/truoc_nb.png"
    print(f"[PHOTOREALISTIC 3D] Đang đọc ảnh: {nb_path}")
    geo = PhotorealisticVase3D(nb_path)
    
    # Tạo canvas nền xám trung tính (128) để chuẩn hóa phơi sáng
    canvas = np.full((geo.h, geo.w, 3), 128, dtype=np.uint8)
    alpha_out = geo.alpha.copy()
    canvas[geo.mask > 0] = geo.bgr[geo.mask > 0]
    
    np.random.seed(2026)
    
    # 1. Cấy vết sứt mẻ gốm THẬT SỰ (Edge Chipping) ngay tại vị trí mép vai bình (như ảnh bạn gửi):
    # Thay vì một hình đa giác hoạt hình vẽ đè lên hoa văn, đây là vết sứt mẻ cắn lẹm vào gờ vai,
    # làm vỡ lớp men bóng và lộ cốt gốm nhám ngà tự nhiên với bóng đổ thật.
    y_shoulder = int(geo.h * 0.23)
    print(f"[SIM] Cấy vết sứt mẻ men gốm thật sự tại mép vai trái (y={y_shoulder})...")
    canvas, alpha_out = apply_photorealistic_edge_chip(geo, canvas, alpha_out,
                                                       center_y=y_shoulder,
                                                       chip_radius=22,
                                                       on_left=True)
                                                       
    # 2. Cấy một vết mẻ nhỏ dăm (Micro chip) ở chân đế:
    y_base = int(geo.h * 0.82)
    print(f"[SIM] Cấy vết mẻ dăm nhỏ ở chân đế (y={y_base})...")
    canvas, alpha_out = apply_photorealistic_edge_chip(geo, canvas, alpha_out,
                                                       center_y=y_base,
                                                       chip_radius=11,
                                                       on_left=False)

    # 3. Cấy vết nứt cấu trúc lớn uốn cong mềm mại theo mặt trụ (Macro Crack):
    # Nứt từ ngực bình bò uốn lượn qua sườn phải ra phía sau
    print("[SIM] Cấy vết nứt cấu trúc uốn cong 3D theo thân bình...")
    canvas = apply_photorealistic_curved_crack(geo, canvas,
                                               start_theta=0.20,
                                               start_y=int(geo.h * 0.35),
                                               length=220,
                                               curvature_dir=1.2,
                                               is_structural=True)

    # 4. Cấy vết rạn tóc vi mô (Hairline Crack) siêu mảnh uốn cong chính diện:
    print("[SIM] Cấy vết rạn tóc vi mô siêu mảnh 1px...")
    canvas = apply_photorealistic_curved_crack(geo, canvas,
                                               start_theta=-0.25,
                                               start_y=int(geo.h * 0.48),
                                               length=85,
                                               curvature_dir=-0.8,
                                               is_structural=False)

    # Lưu kết quả
    exp_dir = "training/experiments"
    out_img = os.path.join(exp_dir, "B10_photorealistic_3d_defects.png")
    cv2.imwrite(out_img, canvas)
    print(f"[DONE] Đã xuất ảnh siêu chân thực tại: {out_img}")
    
    # Cắt crop đúng ngay vị trí vết mẻ vai trái (so sánh trực tiếp với ảnh bạn gửi)
    y_crop_min = max(0, y_shoulder - 80)
    y_crop_max = min(geo.h, y_shoulder + 110)
    x_crop_min = max(0, int(geo.x_left[y_shoulder] - 30))
    x_crop_max = min(geo.w, int(geo.x_left[y_shoulder] + 160))
    
    crop_shoulder_chip = canvas[y_crop_min:y_crop_max, x_crop_min:x_crop_max]
    crop_chip_path = os.path.join(exp_dir, "crop_photorealistic_shoulder_chip.png")
    cv2.imwrite(crop_chip_path, crop_shoulder_chip)
    print(f"[DONE] Đã lưu ảnh crop cận cảnh vết mẻ vai thật: {crop_chip_path}")

    # Cắt crop vết nứt uốn 3D
    y_crack_min = int(geo.h * 0.33)
    y_crack_max = int(geo.h * 0.58)
    x_crack_min = int(geo.w * 0.45)
    x_crack_max = min(geo.w, int(geo.w * 0.98))
    crop_crack = canvas[y_crack_min:y_crack_max, x_crack_min:x_crack_max]
    crop_crack_path = os.path.join(exp_dir, "crop_photorealistic_crack_3d.png")
    cv2.imwrite(crop_crack_path, crop_crack)
    print(f"[DONE] Đã lưu ảnh crop cận cảnh vết nứt uốn 3D: {crop_crack_path}")

if __name__ == "__main__":
    main()
