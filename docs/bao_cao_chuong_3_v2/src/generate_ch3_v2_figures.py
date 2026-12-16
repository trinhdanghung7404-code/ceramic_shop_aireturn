"""
Generate 5 publication-grade 300 DPI Vietnamese figures for Chapter 3 v2
(Methods & Architecture only, synchronized with Module4_AIReturn commit 76d6cb2):
  1. hinh_3_1_kien_truc_5_tang.png
  2. hinh_3_2_tang2_can_chinh_quang_hoc.png
  3. hinh_3_3_tang3_8_luong_va_kiem_chung.png
  4. hinh_3_4_pho_cuc_360_gamut_ood.png  (real B21, B14, B17 .pt profiles)
  5. hinh_3_5_khu_trung_lap_3d.png

Exact 1:1 physical sizing for PTIT/VNU A4 (text width = 16.0 cm):
  - Width = 6.06 in (15.4 cm) at 300 DPI
  - Every label uses DejaVu Sans >= 8.2 pt (1:1 physical pt when printed at 15.4 cm)
  - All box lines strictly obey physical width budget -> zero overflow, zero overlap.
"""

import os
import cv2
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge

BASE_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn"
PROFILES_DIR = os.path.join(BASE_DIR, "data", "profiles")
OUT_DIR = os.path.join(BASE_DIR, "docs", "bao_cao_chuong_3_v2", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

C_BLUE_BG   = "#EAF1F8"
C_BLUE_BD   = "#2B5B84"
C_AMBER_BG  = "#FDF3E7"
C_AMBER_BD  = "#B86B14"
C_TEAL_BG   = "#E4F4F0"
C_TEAL_BD   = "#177A6E"
C_GREEN_BG  = "#E8F4EA"
C_GREEN_BD  = "#2E7D32"
C_PURPLE_BG = "#F2ECFA"
C_PURPLE_BD = "#5E3C99"
C_GRAY_BG   = "#F4F5F7"
C_GRAY_BD   = "#4A5568"
C_TEXT      = "#1A222D"

W_IN = 6.06  # 15.4 cm exact print width


def draw_box(ax, x, y, w, h, title, body="", bg=C_BLUE_BG, bd=C_BLUE_BD,
             title_fs=8.6, body_fs=8.2, lw=1.2, title_y_frac=0.77, body_y_frac=0.35,
             align="center"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor=bg, edgecolor=bd, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    if body:
        ax.text(
            x + w / 2.0, y + h * title_y_frac, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=bd, zorder=3
        )
        tx = (x + w / 2.0) if align == "center" else (x + 0.018)
        ax.text(
            tx, y + h * body_y_frac, body,
            ha=align, va="center", fontsize=body_fs,
            color=C_TEXT, zorder=3, linespacing=1.24
        )
    else:
        ax.text(
            x + w / 2.0, y + h / 2.0, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=bd, zorder=3, linespacing=1.22
        )


def draw_arrow(ax, x1, y1, x2, y2, color="#3A4756", lw=1.3, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=4
    )
    ax.add_patch(arr)


# =============================================================================
# HÌNH 3.1: KIẾN TRÚC TỔNG THỂ 5 TẦNG & TÍCH HỢP SÀN TMĐT
# =============================================================================
def gen_fig_3_1():
    fig, ax = plt.subplots(figsize=(W_IN, 5.45), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.980, "KIẾN TRÚC 5 TẦNG MODULE ĐỔI TRẢ & TÍCH HỢP HỆ THỐNG",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_TEXT)

    # Top row
    draw_box(ax, 0.015, 0.835, 0.47, 0.118,
             "Sàn TMĐT (gomsuhuunhat.io.vn)",
             "Tạo phiếu trả → sinh QR (B1–B21)\nChụp 4 góc có Ghost Overlay",
             bg=C_GRAY_BG, bd=C_GRAY_BD, title_fs=8.2, body_fs=7.8, title_y_frac=0.77, body_y_frac=0.33)
    draw_box(ax, 0.515, 0.835, 0.47, 0.118,
             "Kho Hồ sơ vân tay chuẩn (.pt)",
             "Ảnh mẫu 4 góc đồng bộ Cloudinary\nẢnh chuẩn, silhouette & biên hoa văn",
             bg=C_PURPLE_BG, bd=C_PURPLE_BD, title_fs=8.2, body_fs=7.8, title_y_frac=0.77, body_y_frac=0.33)

    # Tier 1
    draw_box(ax, 0.015, 0.692, 0.97, 0.112,
             "Tầng 1: Tiền xử lý, Tách nền & Mặt nạ Loại trừ",
             "Tách nền u2netp (ONNX, 4,36 MB) → chuẩn hóa khung 1024×1024\nPhát hiện vùng lóa bão hòa (ignore_mask) và loại trừ chân đế gỗ tự động",
             bg=C_BLUE_BG, bd=C_BLUE_BD, title_fs=8.3, body_fs=7.6, title_y_frac=0.77, body_y_frac=0.33)

    # Tier 2
    draw_box(ax, 0.015, 0.546, 0.97, 0.114,
             "Tầng 2: Căn chỉnh Hình học 2 Giai đoạn & Chuẩn hóa Quang học",
             "Bước 1: SIFT + RANSAC (SIM4 → AFF6 → HOM8)  |  Bước 2: Log-Retinex 8 tham số\nBước 3: Dòng quang Farnebäck (det J ≥ 0,70) & Cửa lọc lóa Shafer (Glare Gate)",
             bg=C_BLUE_BG, bd=C_BLUE_BD, title_fs=8.3, body_fs=7.55, title_y_frac=0.77, body_y_frac=0.33)

    # Tier 3
    draw_box(ax, 0.015, 0.345, 0.47, 0.168,
             "Tầng 3A: Nhánh Sắc độ Độc lập",
             "• Luồng 1A (CHROMATIC_S1):\n  Chỉ mảnh & ruy-băng Đỏ–Lam–Lơ\n• Luồng 1B (GAMUT_OOD 360°):\n  Phổ cực CIELab + MORPH_OPEN",
             bg=C_TEAL_BG, bd=C_TEAL_BD, title_fs=8.1, body_fs=7.55, title_y_frac=0.85, body_y_frac=0.39, align="left")
    draw_box(ax, 0.515, 0.345, 0.47, 0.168,
             "Tầng 3B: 6 Luồng Vi sai & Nơ-ron",
             "• 6 luồng (Luồng 2–6): CIELab, mẻ,\n  hố, nứt tóc, DINOv2 (84,19 MB)\n• SpatialPairwiseVerifier (59.908 ts)\n• Mạng CD-MLP (53.860 ts, 4 lớp)",
             bg=C_BLUE_BG, bd=C_BLUE_BD, title_fs=8.1, body_fs=7.55, title_y_frac=0.85, body_y_frac=0.39, align="left")

    # Tier 4
    draw_box(ax, 0.015, 0.195, 0.97, 0.116,
             "Tầng 4: Hoàn thiện Vùng lỗi (Support Completion) & Lọc Viền bóng",
             "Pillar 1A (trắc địa sắc độ Luồng 1A)  |  Pillar 2B & 1B (nâng hướng SE(2), Elastica)\nCổng lọc viền bóng silhouette (Halo Gate) + hợp nhất mảnh đồng lớp theo biên thực",
             bg=C_AMBER_BG, bd=C_AMBER_BD, title_fs=8.3, body_fs=7.55, title_y_frac=0.77, body_y_frac=0.33)

    # Tier 5
    draw_box(ax, 0.015, 0.020, 0.97, 0.142,
             "Tầng 5: Khử trùng lặp Đa góc 3D & Đồng bộ Kết quả (Webhook)",
             "• Hợp nhất khuyết tật giáp ranh 45° giữa 4 góc (x_norm, y_norm, hàm chi phí)\n• Xuất ảnh khoanh lỗi (*_annotated.jpg) → Webhook khóa giao dịch PostgreSQL\n• return-service cập nhật phiếu trả hàng, tính % hư hại và ước lượng hoàn tiền",
             bg=C_GREEN_BG, bd=C_GREEN_BD, title_fs=8.3, body_fs=7.55, title_y_frac=0.82, body_y_frac=0.37, align="left")

    # Arrows
    draw_arrow(ax, 0.25, 0.835, 0.34, 0.804)
    draw_arrow(ax, 0.75, 0.835, 0.66, 0.804)
    draw_arrow(ax, 0.50, 0.692, 0.50, 0.660)
    draw_arrow(ax, 0.36, 0.546, 0.25, 0.513)
    draw_arrow(ax, 0.64, 0.546, 0.75, 0.513)
    draw_arrow(ax, 0.25, 0.345, 0.36, 0.311)
    draw_arrow(ax, 0.75, 0.345, 0.64, 0.311)
    draw_arrow(ax, 0.50, 0.195, 0.50, 0.162)

    plt.tight_layout(pad=0.08)
    out_p = os.path.join(OUT_DIR, "hinh_3_1_kien_truc_5_tang.png")
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_p)


# =============================================================================
# HÌNH 3.2: TẦNG 2 — 3 BƯỚC CĂN CHỈNH HÌNH HỌC, LOG-RETINEX & GLARE GATE
# =============================================================================
def gen_fig_3_2():
    fig, ax = plt.subplots(figsize=(W_IN, 4.55), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.974, "LUỒNG XỬ LÝ 3 BƯỚC TẦNG 2: CĂN CHỈNH HÌNH HỌC & QUANG HỌC",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_TEXT)

    draw_box(ax, 0.015, 0.822, 0.47, 0.118,
             "Ảnh mẫu chuẩn (I_ref, M_ref)",
             "Nạp từ Hồ sơ vân tay chuẩn (.pt) 1024×1024",
             bg=C_PURPLE_BG, bd=C_PURPLE_BD, title_fs=8.2, body_fs=7.8, title_y_frac=0.72, body_y_frac=0.28)
    draw_box(ax, 0.515, 0.822, 0.47, 0.118,
             "Ảnh trả về đã tách nền (I_ret, M_ret)",
             "Sau tách nền u2netp, loại chân đế & ignore_mask",
             bg=C_GRAY_BG, bd=C_GRAY_BD, title_fs=8.2, body_fs=7.8, title_y_frac=0.72, body_y_frac=0.28)

    draw_box(ax, 0.015, 0.592, 0.97, 0.180,
             "Bước 1: Căn chỉnh Toàn cục Phân cấp (SIFT 2.500 điểm + RANSAC)",
             "• SIM4 (4 DOF): khớp xoay, tịnh tiến, tỷ lệ (s ∈ [0,40; 1,65] khi ≥ 30 điểm khớp)\n• AFF6 (6 DOF): chấp nhận khi dị hướng ≤ 1,18 và RMSE giảm ≥ 15%\n• HOM8 (8 DOF): lồi, p_norm < 3,5×10⁻⁴ và RMSE giảm ≥ 20%",
             bg=C_BLUE_BG, bd=C_BLUE_BD, title_fs=8.3, body_fs=7.8, title_y_frac=0.84, body_y_frac=0.39, align="left")

    draw_box(ax, 0.015, 0.362, 0.97, 0.180,
             "Bước 2: Chuẩn hóa Quang học Log-Retinex 8 Tham số & Khớp Phân vị",
             "• Hồi quy bậc hai log(I_ret,c / I_ref,c) theo (x_n, y_n) trên vùng chung (Huber IRLS)\n• Khử đồng thời chênh lệch chiếu sáng nghiêng và lệch nhiệt độ màu (Von Kries)\n• Cân chỉnh tuyến tính trung vị và độ trải p10–p90 theo từng kênh CIELab (L*, a*, b*)",
             bg=C_TEAL_BG, bd=C_TEAL_BD, title_fs=8.3, body_fs=7.8, title_y_frac=0.84, body_y_frac=0.39, align="left")

    draw_box(ax, 0.015, 0.025, 0.47, 0.282,
             "Bước 3A: Dòng quang Farnebäck",
             "Khử thị sai phi tuyến mặt cong:\n• Tính ở ½ độ phân giải, lọc σ=21\n• Tắt dần về 0 tại biên silhouette\n• Chặn tanh (u_max = 9,0 px)\n• Vi phôi: det(I + ∇ũ) ≥ 0,70\n• Chỉ nhận khi lỗi p85 giảm ≥ 8%",
             bg=C_BLUE_BG, bd=C_BLUE_BD, title_fs=8.2, body_fs=7.65, title_y_frac=0.89, body_y_frac=0.43, align="left")
    draw_box(ax, 0.515, 0.025, 0.47, 0.282,
             "Bước 3B: Cửa lọc Phản xạ Gương",
             "Theo mô hình lưỡng sắc Shafer:\n• Lóa men trắng bóng:\n  min ΔL* ≥ 0, Sobel < 190, ΔC* < 18\n• Lóa trên họa tiết màu đậm:\n  min ΔL* ≥ 10, Sobel < 190,\n  và sắc độ giảm C_ret < C_ref − 5",
             bg=C_AMBER_BG, bd=C_AMBER_BD, title_fs=8.2, body_fs=7.65, title_y_frac=0.89, body_y_frac=0.43, align="left")

    draw_arrow(ax, 0.25, 0.822, 0.34, 0.772)
    draw_arrow(ax, 0.75, 0.822, 0.66, 0.772)
    draw_arrow(ax, 0.50, 0.592, 0.50, 0.542)
    draw_arrow(ax, 0.34, 0.362, 0.25, 0.307)
    draw_arrow(ax, 0.66, 0.362, 0.75, 0.307)
    draw_arrow(ax, 0.485, 0.165, 0.515, 0.165, ls="--")

    plt.tight_layout(pad=0.08)
    out_p = os.path.join(OUT_DIR, "hinh_3_2_tang2_can_chinh_quang_hoc.png")
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_p)


# =============================================================================
# HÌNH 3.3: TẦNG 3 — ĐỘNG CƠ 8 LUỒNG & KIỂM CHỨNG NƠ-RON (ĐÚNG 4 LỚP CD-MLP)
# =============================================================================
def gen_fig_3_3():
    fig, ax = plt.subplots(figsize=(W_IN, 5.65), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.980, "TẦNG 3: ĐỘNG CƠ ĐỀ XUẤT 8 LUỒNG & KIỂM CHỨNG NƠ-RON SONG SONG",
            ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_TEXT)

    draw_box(ax, 0.015, 0.898, 0.97, 0.060,
             "Cặp ảnh đã căn chỉnh (I_ret^phot, I_ref^aligned) & Mặt nạ hợp lệ",
             "", bg=C_GRAY_BG, bd=C_GRAY_BD, title_fs=8.0)

    ax.text(0.245, 0.862, "NHÁNH SẮC ĐỘ ĐỘC LẬP (2 LUỒNG)",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_TEAL_BD)
    ax.text(0.755, 0.862, "NHÁNH VI SAI & NƠ-RON (6 LUỒNG)",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_BLUE_BD)

    # Left column (compact, crisp 4 boxes)
    draw_box(ax, 0.015, 0.678, 0.46, 0.162,
             "Luồng 1A (CHROMATIC_S1)",
             "• Bắt sợi chỉ mảnh (w ≤ 15 px) &\n  ruy-băng Đỏ – Lam – Lơ\n• Trừ màu gốc (dilate 31), cờ bảo\n  vệ bình men đỏ/lam tự nhiên",
             bg=C_TEAL_BG, bd=C_TEAL_BD, title_fs=7.9, body_fs=7.5, title_y_frac=0.85, body_y_frac=0.39, align="left")

    draw_box(ax, 0.015, 0.455, 0.46, 0.188,
             "Luồng 1B (GAMUT_OOD 360°)",
             "• Đường bao phổ cực 360° R_ref(θ)\n  (36 cung × 10°, giãn ±20°)\n• Bắt toàn phổ (vàng, cam, lục,\n  ngọc, tím) cả ở vành vai trên\n• Chống FP: MORPH_OPEN & ΔC_ring",
             bg=C_TEAL_BG, bd=C_TEAL_BD, title_fs=7.9, body_fs=7.5, title_y_frac=0.87, body_y_frac=0.41, align="left")

    draw_box(ax, 0.015, 0.248, 0.46, 0.172,
             "Phân loại hình học & Pillar 1A",
             "• Pillar 1A: hoàn thiện trắc địa sắc\n  độ cho hạt giống Luồng 1A\n• Tách hình học: Thread / Ribbon /\n  Stain (độc lập với CD-MLP)",
             bg=C_AMBER_BG, bd=C_AMBER_BD, title_fs=7.9, body_fs=7.5, title_y_frac=0.86, body_y_frac=0.40, align="left")

    draw_box(ax, 0.015, 0.025, 0.46, 0.185,
             "Đầu ra nhánh sắc độ ngoại lai",
             "• Thread (Sợi chỉ mảnh)\n• Ribbon (Ruy-băng / băng keo)\n• Stain (Vết ố sắc tố ngoại lai)\n→ Khử trùng (NMS) với Luồng 2–6",
             bg=C_GREEN_BG, bd=C_GREEN_BD, title_fs=7.9, body_fs=7.5, title_y_frac=0.86, body_y_frac=0.40, align="left")

    # Right column (compact, crisp 4 boxes)
    draw_box(ax, 0.525, 0.542, 0.46, 0.298,
             "6 Luồng Đề xuất Đối chiếu Cặp",
             "• Luồng 2 (SIFT_DIFF): K=7, CFAR\n  & sắc tố sáng Beer–Lambert\n• Luồng 3 (BOUNDARY_CHIP): Mẻ viền\n• Luồng 4A (GLAZE_CRATER): Hố sứt\n• Luồng 4B (GLAZE_HAIRLINE): Nứt tóc\n• Luồng 5 (DUALSCALE_SALIENT): K=3\n• Luồng 6 (V10_DINOV2_PAIRWISE):\n  Lưới 32×32 + lọc trôi sáng mượt",
             bg=C_BLUE_BG, bd=C_BLUE_BD, title_fs=7.9, body_fs=7.45, title_y_frac=0.91, body_y_frac=0.44, align="left")

    draw_box(ax, 0.525, 0.312, 0.46, 0.195,
             "DINOv2 Đóng băng & Kiểm chứng",
             "• SpatialPairwiseVerifier (59.908 ts,\n  0,47 MB): lưới 16×16, song ánh B(p),\n  Dual-Regime (τ = 0,0522 / 0,12)\n• Mạng CD-MLP (53.860 ts, 0,21 MB):\n  Δf = |f_ret − f_ref| (384→128→32→4)",
             bg=C_PURPLE_BG, bd=C_PURPLE_BD, title_fs=7.85, body_fs=7.45, title_y_frac=0.87, body_y_frac=0.41, align="left")

    draw_box(ax, 0.525, 0.165, 0.46, 0.115,
             "Hòa trộn & Hài hòa Vật lý–Nơ-ron",
             "P_fused = 0,45·P_CD-MLP + 0,55·P_PW\nPhủ quyết Normal & bảo toàn cơ học",
             bg=C_AMBER_BG, bd=C_AMBER_BD, title_fs=7.8, body_fs=7.45, title_y_frac=0.77, body_y_frac=0.31, align="left")

    draw_box(ax, 0.525, 0.025, 0.46, 0.112,
             "4 lớp Softmax thật (CD-MLP)",
             "0: Normal  |  1: Crack  |  2: Chip\n3: Stain (Vết ố bẩn / Lem màu)",
             bg=C_GREEN_BG, bd=C_GREEN_BD, title_fs=7.9, body_fs=7.5, title_y_frac=0.77, body_y_frac=0.31, align="center")

    # Arrows
    draw_arrow(ax, 0.25, 0.898, 0.245, 0.877)
    draw_arrow(ax, 0.75, 0.898, 0.755, 0.877)
    draw_arrow(ax, 0.245, 0.678, 0.245, 0.643)
    draw_arrow(ax, 0.245, 0.455, 0.245, 0.420)
    draw_arrow(ax, 0.245, 0.248, 0.245, 0.210)

    draw_arrow(ax, 0.755, 0.542, 0.755, 0.507)
    draw_arrow(ax, 0.755, 0.312, 0.755, 0.280)
    draw_arrow(ax, 0.755, 0.165, 0.755, 0.137)

    draw_arrow(ax, 0.475, 0.082, 0.525, 0.082, color=C_AMBER_BD, ls="--")

    plt.tight_layout(pad=0.08)
    out_p = os.path.join(OUT_DIR, "hinh_3_3_tang3_8_luong_va_kiem_chung.png")
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_p)


# =============================================================================
# HÌNH 3.4: PHỔ CỰC 360° CIELAB (DỮ LIỆU THẬT B21, B14, B17) + MORPH_OPEN
# =============================================================================
def _compute_polar_gamut_real(pid, n_bins=36):
    p = os.path.join(PROFILES_DIR, f"{pid}_profile.pt")
    d = torch.load(p, map_location="cpu", weights_only=False)
    ref_bgr, ref_fg = d["reference_bgr"], d["fg_mask"]
    fg_er = cv2.erode((ref_fg > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    da = lab[..., 1][fg_er] - 128.0
    db = lab[..., 2][fg_er] - 128.0
    C = np.hypot(da, db)
    ang = (np.degrees(np.arctan2(db, da)) + 360.0) % 360.0
    bins = np.floor(ang / (360.0 / n_bins)).astype(np.int32) % n_bins
    n_tot = max(1, int(np.count_nonzero(fg_er)))
    n_min = max(40, int(0.0004 * n_tot))
    r_glob = np.zeros(n_bins, dtype=np.float32)
    for k in range(n_bins):
        mk = (bins == k) & (C >= 4.0)
        if np.count_nonzero(mk) >= n_min:
            r_glob[k] = float(np.percentile(C[mk], 99.5))
    out = r_glob.copy()
    for sh in range(-2, 3):
        out = np.maximum(out, np.roll(r_glob, sh))
    return out


def gen_fig_3_4():
    fig = plt.figure(figsize=(W_IN, 4.05), dpi=300)
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    n_bins = 36
    thetas = np.deg2rad(np.arange(n_bins) * 10.0 + 5.0)
    thetas_c = np.append(thetas, thetas[0])

    r_b21 = _compute_polar_gamut_real("B21_02_back", n_bins)
    r_b14 = _compute_polar_gamut_real("B14_01_front", n_bins)
    r_b17 = _compute_polar_gamut_real("B17_01_front", n_bins)

    ax1.plot(thetas_c, np.append(r_b21, r_b21[0]), color="#177A6E", lw=2.0, label="B21 (men trắng–ô-liu)")
    ax1.fill(thetas_c, np.append(r_b21, r_b21[0]), color="#177A6E", alpha=0.18)
    ax1.plot(thetas_c, np.append(r_b21 + 15.0, r_b21[0] + 15.0), color="#177A6E", lw=1.2, ls="--", label="Ngưỡng OOD B21 (+15)")
    ax1.plot(thetas_c, np.append(r_b14, r_b14[0]), color="#C62828", lw=1.6, ls="-.", label="B14 (men đỏ cam)")
    ax1.plot(thetas_c, np.append(r_b17, r_b17[0]), color="#D48806", lw=1.6, ls=":", label="B17 (men vàng kim)")

    th_stain = np.arctan2(5.3, -26.7)
    ax1.scatter([th_stain], [27.2], color="#009688", s=42, zorder=6, edgecolors="black", linewidths=0.7)
    ax1.annotate("Vết xanh ngọc\n(ngoài phổ B21)", xy=(th_stain, 27.2), xytext=(np.deg2rad(225), 70),
                 fontsize=7.6, fontweight="bold", color="#00695C", ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
                 arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.0))

    ax1.set_ylim(0, 92)
    ax1.set_yticks([20, 40, 60, 80])
    ax1.set_yticklabels(["20", "40", "60", "80"], fontsize=7.6)
    ax1.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax1.set_xticklabels(["+a*\n(Đỏ)", "+b* (Vàng)", "−a*\n(Lục)", "−b* (Lam)"], fontsize=8.0)
    ax1.tick_params(axis="x", pad=5)
    ax1.set_title("(a) Đường bao phổ cực 360° R_ref(θ)", fontsize=8.6, fontweight="bold", color=C_TEXT, pad=12)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, -0.34), ncol=2, fontsize=7.3, frameon=True)

    # Right panel: clean spacious geometric diagram
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_xlim(0, 1.25)
    ax2.set_ylim(0, 1.02)
    ax2.axis("off")
    ax2.set_title("(b) Vành vai trên & loại vật nền RemBG", fontsize=8.6, fontweight="bold", color=C_TEXT, pad=8)

    t = np.linspace(0, 2 * np.pi, 200)
    vx = 0.33 + 0.25 * np.cos(t)
    vy = 0.48 + 0.33 * np.sin(t)
    ax2.fill(vx, vy, color="#F3F7FB", edgecolor=C_BLUE_BD, lw=1.8, zorder=1)

    rx = 0.33 + 0.20 * np.cos(t)
    ry = 0.42 + 0.26 * np.sin(t)
    ax2.fill(rx, ry, color="#DCE9F5", edgecolor="#2B5B84", lw=1.2, ls="--", zorder=2)

    # Protruding RemBG background jar lid on right
    jar_x = [0.565, 0.69, 0.69, 0.565]
    jar_y = [0.45, 0.45, 0.56, 0.56]
    ax2.fill(jar_x, jar_y, color="#FDE8E8", edgecolor="#C62828", lw=1.3, hatch="///", zorder=2)

    # Stain in upper shoulder blind ring
    stain_c = (0.44, 0.70)
    ax2.add_patch(Circle(stain_c, 0.072, facecolor="none", edgecolor=C_AMBER_BD, lw=1.1, ls=":", zorder=4))
    ax2.add_patch(Circle(stain_c, 0.034, facecolor="#26A69A", edgecolor="#004D40", lw=1.1, zorder=5))

    ax2.text(0.33, 0.41, "Vùng chung\ncommon_vase\n(ref_fg_w)", ha="center", va="center",
             fontsize=7.7, color=C_BLUE_BD, fontweight="bold", zorder=3)

    ax2.annotate("Vành mù vai trên\n(ret_fg \\ ref_fg_w)", xy=(0.20, 0.76), xytext=(0.21, 0.93),
                 fontsize=7.4, color=C_TEXT, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE_BD, lw=0.9))
    ax2.annotate("Vết sắc tố ngoại lai\nĐạt MORPH_OPEN &\nΔC_ring ≥ 16–20", xy=(0.48, 0.73), xytext=(0.94, 0.86),
                 fontsize=7.4, color="#00695C", fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#00695C", lw=1.0))
    ax2.annotate("Vật nền lọt RemBG\nBị cắt bởi MORPH_OPEN\n& ring_body < 70%", xy=(0.66, 0.445), xytext=(0.94, 0.22),
                 fontsize=7.3, color="#B71C1C", fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.0))
    ax2.text(0.60, 0.03, "Nét chấm cam: vòng lân cận tính ΔC_ring",
             ha="center", va="center", fontsize=7.4, style="italic", color=C_AMBER_BD)

    plt.tight_layout(pad=0.25)
    out_p = os.path.join(OUT_DIR, "hinh_3_4_pho_cuc_360_gamut_ood.png")
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_p)


# =============================================================================
# HÌNH 3.5: KHỬ TRÙNG LẶP ĐA GÓC 3D (SẠCH TIẾNG VIỆT CÓ DẤU, ZERO OVERLAP)
# =============================================================================
def gen_fig_3_5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 4.4), dpi=300,
                                   gridspec_kw={"width_ratios": [0.92, 1.25]})

    # Left: clean 3D top-down cross-section
    ax1.set_xlim(-1.55, 1.55)
    ax1.set_ylim(-1.60, 1.72)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("(a) Mặt cắt ngang 3D & vùng giáp ranh", fontsize=8.5, fontweight="bold", color=C_TEXT, pad=4)

    ax1.add_patch(Circle((0, 0), 0.68, facecolor="#EAF1F8", edgecolor=C_BLUE_BD, lw=1.7, zorder=2))
    ax1.add_patch(Wedge((0, 0), 0.68, 22, 68, facecolor="#FDE8D0", edgecolor=C_AMBER_BD, lw=1.0, alpha=0.85, zorder=3))
    for deg in [45, 135, 225, 315]:
        rad = np.deg2rad(deg)
        ax1.plot([0, 0.96 * np.cos(rad)], [0, 0.96 * np.sin(rad)], color="#C62828", ls="--", lw=0.9, alpha=0.75, zorder=3)

    ang_d = np.deg2rad(45)
    dx_d, dy_d = 0.68 * np.cos(ang_d), 0.68 * np.sin(ang_d)
    ax1.scatter([dx_d], [dy_d], s=58, color="#D32F2F", edgecolors="white", lw=1.0, zorder=6)
    ax1.annotate("1 khuyết tật tại\nranh giới 45°", xy=(dx_d, dy_d), xytext=(0.95, 1.38),
                 fontsize=7.6, fontweight="bold", color="#B71C1C", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.0))

    cams = [
        (0, -1.25, "Góc Trước\n(0°)"),
        (1.16, 0,  "Góc Phải\n(90°)"),
        (-0.22, 1.25, "Góc Sau\n(180°)"),
        (-1.16, 0, "Góc Trái\n(270°)"),
    ]
    for cx, cy, lbl in cams:
        ax1.text(cx, cy, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_BLUE_BD,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_BLUE_BD, lw=0.9), zorder=5)
    # 4 cardinal arrows pointing inward
    for (x0, y0, x1, y1) in [(0, -0.94, 0, -0.71), (0.86, 0, 0.71, 0), (0, 0.94, 0, 0.71), (-0.86, 0, -0.71, 0)]:
        ax1.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=C_GRAY_BD, lw=1.0))

    ax1.text(0, 0, "Thân bình\n3D", ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_TEXT, zorder=4)

    # Right: clean step boxes (width = 3.45 in -> <= 44 chars/line)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("(b) Quy tắc ghép cặp & khử trùng lặp (Mục 3.4.2)", fontsize=8.5, fontweight="bold", color=C_TEXT, pad=4)

    draw_box(ax2, 0.02, 0.76, 0.96, 0.21,
             "1. Cặp góc liền kề & mép giáp ranh",
             "{Trước–Phải, Phải–Sau, Sau–Trái, Trái–Trước}\nx_norm(A) ≥ 0,70 và x_norm(B) ≤ 0,30\n(hoặc đối xứng ngược lại)",
             bg=C_BLUE_BG, bd=C_BLUE_BD, title_fs=8.2, body_fs=7.7, title_y_frac=0.84, body_y_frac=0.38)

    draw_box(ax2, 0.02, 0.52, 0.96, 0.19,
             "2. Đồng cao độ & tương thích lớp",
             "|y_norm(A) − y_norm(B)| ≤ 0,05\ncat(A) = cat(B) (cho phép Crack ↔ Thread)",
             bg=C_AMBER_BG, bd=C_AMBER_BD, title_fs=8.2, body_fs=7.7, title_y_frac=0.81, body_y_frac=0.36)

    draw_box(ax2, 0.02, 0.25, 0.96, 0.22,
             "3. Hàm chi phí tổng hợp (Composite Cost)",
             "Cost = 0,40·D_pos + 0,35·D_size + 0,25·D_shape\nChấp nhận hợp nhất khi Cost ≤ 0,38\n(D_pos, D_size, D_shape chuẩn hóa ∈ [0; 1])",
             bg=C_PURPLE_BG, bd=C_PURPLE_BD, title_fs=8.2, body_fs=7.6, title_y_frac=0.84, body_y_frac=0.38)

    draw_box(ax2, 0.02, 0.03, 0.96, 0.17,
             "4. Hợp nhất khuyết tật độc bản",
             "Gộp thành 1 lỗi vật lý duy nhất (unique_defects)\nvà lưu cặp dedup_pairs để không tính trùng.",
             bg=C_GREEN_BG, bd=C_GREEN_BD, title_fs=8.2, body_fs=7.6, title_y_frac=0.79, body_y_frac=0.34)

    draw_arrow(ax2, 0.50, 0.76, 0.50, 0.71)
    draw_arrow(ax2, 0.50, 0.52, 0.50, 0.47)
    draw_arrow(ax2, 0.50, 0.25, 0.50, 0.20)

    plt.tight_layout(pad=0.2)
    out_p = os.path.join(OUT_DIR, "hinh_3_5_khu_trung_lap_3d.png")
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_p)


# =============================================================================
# HÌNH 3.6: SO SÁNH 5 MÔ HÌNH TRÊN 3 BỘ CÔNG KHAI (n=1.397) & 3 LỚP CHƯA THẤY
# =============================================================================
def gen_fig_3_6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_IN, 3.35), dpi=300)

    # Panel (a): 3 Public Datasets Combined Held-Out (MVTec AD + VisA + MPDD, n=1,397)
    labels_pub = ["M1\nCIELAB", "M2\nResNet50", "M3\nDINOv2\nCosine", "M4\nCD-MLP", "M5\nSpatial\nPairwise"]
    auroc_pub  = [0.6957, 0.7914, 0.7783, 0.9634, 0.9955]
    mf1_pub    = [0.6492, 0.7096, 0.6943, 0.9060, 0.9757]
    x = np.arange(len(labels_pub))
    w = 0.36

    b1 = ax1.bar(x - w/2, auroc_pub, w, label="AUROC", color="#2B5B84", edgecolor="white", lw=0.6)
    b2 = ax1.bar(x + w/2, mf1_pub,   w, label="Macro F1", color="#177A6E", edgecolor="white", lw=0.6)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            lbl = "0,996" if v >= 0.995 else f"{v:.2f}".replace(".", ",")
            ax1.text(bar.get_x() + bar.get_width()/2, v + 0.018, lbl,
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEXT)
    ax1.set_ylim(0, 1.24)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_pub, fontsize=7.0)
    ax1.set_ylabel("Chỉ số (0 – 1)", fontsize=7.5)
    ax1.set_title("(a) Tổng hợp 3 bộ công khai (n = 1.397)", fontsize=8.1, fontweight="bold", color=C_TEXT, pad=6)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.8, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): 3 Completely Unseen Categories (Macro F1) — MVTec bottle, VisA chewinggum, MPDD metal_plate
    f1_bottle = [0.4106, 0.8435, 0.9349, 0.9019, 0.9919]
    f1_gum    = [0.5020, 0.7790, 0.7594, 0.8638, 0.9850]
    f1_metal  = [0.7133, 0.7830, 0.6930, 0.7914, 0.9590]
    w3 = 0.25

    g1 = ax2.bar(x - w3, f1_bottle, w3, label="MVTec bottle", color="#2B5B84", edgecolor="white", lw=0.5)
    g2 = ax2.bar(x,      f1_gum,    w3, label="VisA chewinggum", color="#B86B14", edgecolor="white", lw=0.5)
    g3 = ax2.bar(x + w3, f1_metal,  w3, label="MPDD metal_plate", color="#2E7D32", edgecolor="white", lw=0.5)
    # Annotate M5 peak values with clean horizontal stagger so labels never touch
    for bar, col, dx, dy in ((g1[-1], "#2B5B84", -0.10, 0.025), (g2[-1], "#B86B14", 0.00, 0.085), (g3[-1], "#2E7D32", 0.10, 0.025)):
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2 + dx, v + dy, f"{v:.2f}".replace(".", ","),
                 ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=col)
    ax2.set_ylim(0, 1.28)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_pub, fontsize=7.0)
    ax2.set_ylabel("Macro F1 (0 – 1)", fontsize=7.5)
    ax2.set_title("(b) 3 danh mục hoàn toàn chưa thấy", fontsize=8.1, fontweight="bold", color=C_TEXT, pad=6)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", ncol=1, fontsize=6.4, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.35)
    out_p = os.path.join(OUT_DIR, "hinh_3_6_so_sanh_mo_hinh_va_public.png")
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_p)


if __name__ == "__main__":
    gen_fig_3_1()
    gen_fig_3_2()
    gen_fig_3_3()
    gen_fig_3_4()
    gen_fig_3_5()
    gen_fig_3_6()
    print("ALL 6 CHAPTER 3 V2 FIGURES REGENERATED CLEANLY.")
