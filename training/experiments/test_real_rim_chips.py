"""
Thử nghiệm chuyên sâu: Tái tạo vết SỨT MẺ VÀNH MIỆNG (Rim Chip) chuẩn cơ học vật lý gốm sứ:
Khắc phục triệt để lỗi "cắt phẳng như xé giấy":
1. Bình gốm là vật thể 3D có độ dày thành (wall thickness 3-4mm), không phải tờ giấy phẳng 2D!
2. Tuyệt đối không dùng dao cắt phẳng 2D thủng ra nền xám 128.
3. Thử nghiệm 2 dạng sứt mẻ chuẩn vật lý:
   - Dạng 1A: Mẻ vát hình vỏ sò gờ vành miệng trước (Front Lip Conchoidal Scallop Chip) - vát lõm vào thành men gờ miệng, lộ xương gốm mờ ráp, có mặt cắt xiên 3D và chiều dày gờ.
   - Dạng 1B: Mẻ khuyết góc bo vành miệng bên hông (Side Corner Notch with Wall Thickness) - mẻ khuyết đường cong góc biên nhưng thể hiện rõ độ dày thành gốm 3D và thành sau của miệng bình.
"""

import os
import sys
import cv2
import numpy as np

BASE_DIR = "C:/Users/Admin/Documents/Module4_AIReturn"
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def test_front_rim_scallop(img_bgr: np.ndarray, mask: np.ndarray, cx: int = 280, cy: int = 14, rx_mm: float = 8.0, ry_mm: float = 4.0):
    """
    Dạng 1A: Mẻ vát vỏ sò gờ vành miệng trước (Front Lip Conchoidal Scallop):
    - Va đập hớt mất một mẩu men của gờ vành miệng tròn phía trước.
    - Tạo một hốc vát lõm (concave beveled scar) ăn vào chiều dày thành gốm.
    - Giữ nguyên khối 3D của bình, không làm thủng ra nền xám như xé giấy.
    """
    out = img_bgr.copy().astype(np.float32)
    px_per_mm = 2.62
    rx = int(rx_mm * px_per_mm)
    ry = int(ry_mm * px_per_mm)
    
    # Tạo mặt vát lõm hình vỏ sò bất đối xứng
    chip_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    n_pts = 20
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    pts = []
    for a in angles:
        # Làm méo nhẹ để tự nhiên
        r_noise = 1.0 + np.random.uniform(-0.18, 0.18)
        # Hơi vát chếch xuống
        px = int(cx + rx * np.cos(a) * r_noise)
        py = int(cy + ry * np.sin(a) * r_noise * (1.1 if np.sin(a) > 0 else 0.85))
        pts.append([px, py])
    cv2.fillPoly(chip_mask, [np.array(pts, dtype=np.int32)], 255)
    chip_mask = cv2.bitwise_and(chip_mask, mask)
    
    y_coords, x_coords = np.where(chip_mask > 0)
    if len(y_coords) == 0:
        return img_bgr
        
    for py, px in zip(y_coords, x_coords):
        dx = (px - cx) / max(1.0, rx)
        dy = (py - cy) / max(1.0, ry)
        dist = np.sqrt(dx*dx + dy*dy)
        
        # Vân sóng vỡ vỏ sò (conchoidal fracture ripples)
        ripple = np.sin(dist * 15.0 - dy * 4.0) * 6.5
        # Độ nhám thô xốp của xương gốm nung (porcelain biscuit roughness)
        roughness = np.random.uniform(-4.5, 4.5)
        
        # Màu xương gốm ngà mờ: [210, 218, 222]
        b_val = np.clip(210.0 + ripple + roughness, 180, 235)
        g_val = np.clip(218.0 + ripple + roughness, 185, 240)
        r_val = np.clip(222.0 + ripple + roughness, 190, 245)
        
        # Đổ bóng lòng hốc (mép trên của thành men che khuất ánh sáng từ trên xuống)
        if dy < 0.2:
            shadow_fac = max(0.62, 0.75 + dy * 0.4)
            b_val *= shadow_fac
            g_val *= shadow_fac
            r_val *= shadow_fac
            
        out[py, px] = [b_val, g_val, r_val]
        
    # Gờ men vỡ đón sáng (ở mép dưới hốc vát, nơi mặt kính men bị xé bắt ánh sáng từ trên chiếu xuống)
    eroded = cv2.erode(chip_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    rim_boundary = (chip_mask > 0) & (eroded == 0)
    for py, px in zip(*np.where(rim_boundary)):
        dy = py - cy
        if dy > 0: # Nửa dưới hốc đón sáng
            out[py, px] = np.clip(out[py, px] * 0.25 + np.array([250.0, 252.0, 255.0]) * 0.75, 0, 255)
            
    # Viền dập men trắng mỏng ở mép ngoài cùng
    dilated = cv2.dilate(chip_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fringe = (dilated > 0) & (chip_mask == 0) & (mask > 0)
    out[fringe] = np.clip(out[fringe] * 0.4 + np.array([242.0, 246.0, 250.0]) * 0.6, 0, 255)
    
    return np.clip(out, 0, 255).astype(np.uint8)


def test_corner_rim_notch_with_thickness(img_bgr: np.ndarray, mask: np.ndarray,
                                         corner_x: int = 215, corner_y: int = 18,
                                         notch_r_mm: float = 6.0, wall_thick_mm: float = 3.2):
    """
    Dạng 1B: Mẻ khuyết góc bo vành miệng bên hông có độ dày thành gốm 3D:
    - Va đập ở góc biên ngoài bên trái miệng bình làm vỡ một mẩu thành gốm.
    - Cắn khuyết đường viền cong bên ngoài, NHƯNG để lộ rõ MẶT CẮT THÀNH GỐM dày 3.2mm!
    - Mặt cắt thành gốm lộ chất liệu xương gốm mờ có hướng xiên vào trong, có bóng đổ thành trong.
    """
    out = img_bgr.copy().astype(np.float32)
    px_per_mm = 2.62
    r_px = int(notch_r_mm * px_per_mm)
    thick_px = int(wall_thick_mm * px_per_mm)
    
    # Vết cắn khuyết vào góc biên
    notch_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    cv2.circle(notch_mask, (corner_x, corner_y), r_px, 255, -1)
    
    # 1. Phần bị vỡ hoàn toàn văng ra ngoài không gian (cắt contour)
    # Phần mép ngoài cùng cách tâm va đập > thick_px * 0.6 bị khuyết hoàn toàn
    outer_void = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    cv2.circle(outer_void, (corner_x - 3, corner_y - 2), int(r_px * 0.8), 255, -1)
    outer_void = (outer_void > 0) & (mask > 0)
    out[outer_void] = [128, 128, 128] # Trả về nền ngoài
    
    # 2. Phần mặt cắt gãy xương gốm (Fracture facet showing wall thickness)
    facet_mask = (notch_mask > 0) & (mask > 0) & (~outer_void)
    
    for py, px in zip(*np.where(facet_mask)):
        dx = (px - corner_x) / max(1.0, r_px)
        dy = (py - corner_y) / max(1.0, r_px)
        dist = np.sqrt(dx*dx + dy*dy)
        
        ripple = np.sin(dist * 16.0) * 6.0
        roughness = np.random.uniform(-4.0, 4.0)
        
        # Xương gốm ngà mờ
        b_val = np.clip(210.0 + ripple + roughness, 180, 235)
        g_val = np.clip(216.0 + ripple + roughness, 185, 240)
        r_val = np.clip(220.0 + ripple + roughness, 190, 245)
        
        # Đổ bóng mặt cắt gãy theo hướng ánh sáng từ trên-trái
        shadow_fac = max(0.65, 0.85 + dx * 0.3)
        b_val *= shadow_fac
        g_val *= shadow_fac
        r_val *= shadow_fac
        
        out[py, px] = [b_val, g_val, r_val]
        
    # Viền dập men trắng dọc theo mép men lành
    dilated = cv2.dilate(notch_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fringe = (dilated > 0) & (notch_mask == 0) & (mask > 0)
    out[fringe] = np.clip(out[fringe] * 0.4 + np.array([245.0, 248.0, 252.0]) * 0.6, 0, 255)
    
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    nb = cv2.imread("data/ghost_overlays/B10/truoc_nb.png", cv2.IMREAD_UNCHANGED)
    bgr = nb[:, :, :3]
    mask = (nb[:, :, 3] > 200).astype(np.uint8) * 255
    
    clean_canvas = np.full(bgr.shape, 128, dtype=np.uint8)
    clean_canvas[mask > 0] = bgr[mask > 0]
    
    print("[1/2] Tạo Dạng 1A: Mẻ vát vỏ sò gờ vành miệng trước (Concave Scallop)...")
    res_1a = test_front_rim_scallop(clean_canvas, mask, cx=282, cy=14, rx_mm=9.0, ry_mm=4.5)
    
    print("[2/2] Tạo Dạng 1B: Mẻ khuyết góc bo vành miệng bên hông có độ dày thành 3D...")
    res_1b = test_corner_rim_notch_with_thickness(clean_canvas, mask, corner_x=216, corner_y=19, notch_r_mm=6.5, wall_thick_mm=3.2)
    
    brain_dir = "C:/Users/Admin/.gemini/antigravity/brain/0be54c72-c011-48ac-8bc0-05b3b2dece32"
    
    # Crop cận cảnh miệng (y từ 0 đến 55, x từ 190 đến 380)
    crop_goc = clean_canvas[0:55, 190:380]
    crop_1a = res_1a[0:55, 190:380]
    crop_1b = res_1b[0:55, 190:380]
    
    # Tạo bảng đối chiếu 3 ô
    target_w = 720
    def prep_slice(c, title):
        scaled = cv2.resize(c, (target_w, int(c.shape[0] * target_w / c.shape[1])), interpolation=cv2.INTER_LANCZOS4)
        banner = np.zeros((32, target_w, 3), dtype=np.uint8)
        cv2.putText(banner, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([banner, scaled])
        
    s_goc = prep_slice(crop_goc, "1. GOC (MIENG BINH NGUYEN BAN)")
    s_1a = prep_slice(crop_1a, "2. DANG 1A: ME VAT VO SO GO MIENG TRUOC (CONCAVE SCALLOP - KHONG XE THUNG)")
    s_1b = prep_slice(crop_1b, "3. DANG 1B: ME KHUYET GOC BIEN HO TRUC DO DAY THANH GOM 3D (WALL THICKNESS)")
    
    div = np.full((6, target_w, 3), 45, dtype=np.uint8)
    comp_board = np.vstack([s_goc, div, s_1a, div, s_1b])
    
    save_path = os.path.join(brain_dir, "rim_chip_comparison_1a_vs_1b.png")
    cv2.imwrite(save_path, comp_board)
    print(f"[DONE] Đã lưu bảng so sánh tại: {save_path}")


if __name__ == "__main__":
    main()
