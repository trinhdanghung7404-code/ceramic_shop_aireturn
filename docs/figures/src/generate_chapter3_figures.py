"""
Generate standardized, 300-DPI figures for Chapter 3 (PTIT thesis format).
Printed text width on A4 (21.0 cm - 3.0 cm left - 2.0 cm right) = 16.0 cm (6.30 in).
All fonts: DejaVu Sans >= 8.5 pt at printed size.
All bar charts start at 0, use grayscale-distinguishable shades + hatching.

Rebuild command:
    python docs/figures/src/generate_chapter3_figures.py
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(BASE_DIR, "docs", "figures", "generated")
REAL_DIR = os.path.join(BASE_DIR, "docs", "figures", "real_sessions")
EVIDENCE_DIR = os.path.join(BASE_DIR, "evidence")
BENCH_DIR = os.path.join(BASE_DIR, "benchmarks", "results")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

W_IN = 6.30  # 16.0 cm printed text width


def draw_box(ax, x, y, w, h, text, fc="#EEF3F8", ec="#2B4C7E", lw=1.1, fontsize=8.6, bold=False):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color="#1A1A1A",
        linespacing=1.22,
    )


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#2B4C7E", lw=1.1, mutation_scale=10),
    )


def fig_3_1_architecture():
    fig, ax = plt.subplots(figsize=(W_IN, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        ("Đầu vào: 4 ảnh chụp điện thoại (trước, sau, trái, phải)\nvà Hồ sơ vân tay chuẩn (.pt)", "#F5F5F5", "#555555", True),
        ("Tầng 1: Tiền xử lý và tách nền\nu2netp (rembg), kiểm tra mất biên, căn giữa 1024×1024", "#EAF1F8", "#2B4C7E", False),
        ("Tầng 2: Chuẩn hóa ánh sáng và căn chỉnh hình học 2 tầng\nLog-Retinex CIE L*a*b*, SIFT/RANSAC + Farneback, lọc lóa", "#EAF1F8", "#2B4C7E", False),
        ("Tầng 3: Đề xuất 7 luồng và kiểm chứng DINOv2\n7 luồng ứng viên → Cổng kiểm chứng không gian song ánh → CD-MLP", "#DFECF7", "#1F4E79", False),
        ("Tầng 4: Hoàn thiện vùng lỗi và chặn viền bóng\nPillar 1A, Pillar 2B, Cổng lọc viền bóng silhouette, Pillar 1B", "#DFECF7", "#1F4E79", False),
        ("Tầng 5: Khử trùng lặp đa góc 3D và tổng hợp phiên\nHợp nhất cặp góc liền kề, phân mức và xuất ảnh 3 khung", "#E8F4EA", "#2E6B3E", False),
    ]
    n = len(boxes)
    h = 0.122
    gap = 0.042
    top = 0.965
    for i, (txt, fc, ec, bold) in enumerate(boxes):
        y = top - h - i * (h + gap)
        draw_box(ax, 0.03, y, 0.94, h, txt, fc=fc, ec=ec, fontsize=8.6, bold=bold)
        if i < n - 1:
            draw_arrow(ax, 0.50, y, 0.50, y - gap)

    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "hinh_3_1_kien_truc_5_tang.png"), dpi=300)
    plt.close(fig)


def fig_3_2_alignment():
    fig, ax = plt.subplots(figsize=(W_IN, 3.9), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.04, 0.80, 0.42, 0.15, "Ảnh hoàn trả đã tách nền\n(1024×1024)", "#F5F5F5", "#555555", fontsize=8.6)
    draw_box(ax, 0.54, 0.80, 0.42, 0.15, "Ảnh chuẩn từ Hồ sơ vân tay chuẩn (.pt)\n(1024×1024)", "#F5F5F5", "#555555", fontsize=8.6)

    draw_box(ax, 0.08, 0.55, 0.84, 0.16, "Bước 1: Căn chỉnh toàn cục bằng SIFT và RANSAC phân cấp\n(Dự phòng theo đường bao silhouette khi bình ít hoa văn)", "#EAF1F8", "#2B4C7E", fontsize=8.6)
    draw_box(ax, 0.08, 0.30, 0.84, 0.16, "Bước 2: Tinh chỉnh phi tuyến và chuẩn hóa quang học\nDòng quang Farneback (lưới 512×512) + Log-Retinex CIE L*a*b*", "#DFECF7", "#1F4E79", fontsize=8.6)
    draw_box(ax, 0.08, 0.04, 0.84, 0.17, "Bước 3: Tách mặt nạ lóa sáng vật lý và xác định vùng giao hiệu lực\ngiữa ảnh hoàn trả và ảnh chuẩn chuyển sang Tầng 3", "#E8F4EA", "#2E6B3E", fontsize=8.6)

    draw_arrow(ax, 0.25, 0.80, 0.35, 0.71)
    draw_arrow(ax, 0.75, 0.80, 0.65, 0.71)
    draw_arrow(ax, 0.50, 0.55, 0.50, 0.46)
    draw_arrow(ax, 0.50, 0.30, 0.50, 0.21)

    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "hinh_3_2_can_chinh_2_tang.png"), dpi=300)
    plt.close(fig)


def fig_3_3_streams_verifier():
    fig, ax = plt.subplots(figsize=(W_IN, 5.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 2 rows for 7 streams + horizontal collector bus so NO arrow crosses any text box
    top_streams = [
        ("Luồng 1\nSắc độ nổi bật\n(Chromatic S1)", 0.02),
        ("Luồng 2\nVi sai quang học\n(SIFT Diff)", 0.265),
        ("Luồng 3\nKhuyết biên\n(Boundary Chip)", 0.51),
        ("Luồng 4\nHố lõm trên men\n(Glaze Crater)", 0.755),
    ]
    y_bus_top = 0.77
    ax.plot([0.132, 0.867], [y_bus_top, y_bus_top], color="#2B4C7E", lw=1.1)
    for txt, x in top_streams:
        draw_box(ax, x, 0.81, 0.225, 0.16, txt, "#EAF1F8", "#2B4C7E", fontsize=8.5)
        ax.plot([x + 0.112, x + 0.112], [0.81, y_bus_top], color="#2B4C7E", lw=1.1)
    # Route top collector bus around the right edge cleanly to the main bus
    y_bus_main = 0.53
    ax.plot([0.867, 0.98, 0.98, 0.50], [y_bus_top, y_bus_top, y_bus_main, y_bus_main], color="#2B4C7E", lw=1.1)

    bot_streams = [
        ("Luồng 5\nVết nứt tóc mảnh\n(Glaze Hairline)", 0.05),
        ("Luồng 6\nNổi bật đa tỷ lệ\n(Dualscale Salient)", 0.365),
        ("Luồng 7\nVi sai DINOv2\n(Pairwise DINOv2)", 0.68),
    ]
    ax.plot([0.165, 0.795], [y_bus_main, y_bus_main], color="#2B4C7E", lw=1.1)
    for txt, x in bot_streams:
        draw_box(ax, x, 0.57, 0.23, 0.16, txt, "#EAF1F8", "#2B4C7E", fontsize=8.5)
        ax.plot([x + 0.115, x + 0.115], [0.57, y_bus_main], color="#2B4C7E", lw=1.1)

    draw_arrow(ax, 0.50, y_bus_main, 0.50, 0.49)

    draw_box(ax, 0.04, 0.35, 0.92, 0.14, "Cổng kiểm chứng không gian song ánh (SpatialPairwiseVerifier Dual-Regime)\nBù dịch cục bộ + đối ứng 2 chiều trên lưới 16×16 DINOv2 (nhánh Studio / Di động)", "#DFECF7", "#1F4E79", fontsize=8.5)
    draw_box(ax, 0.04, 0.17, 0.92, 0.13, "Lọc lóa sáng vật lý & Mạng phân loại CD-MLP (53.860 tham số)\nPhân loại 4 nhóm khuyết tật: Vết nứt, Vết mẻ, Vết ố, Dị vật/dây", "#EAF1F8", "#2B4C7E", fontsize=8.5)
    draw_box(ax, 0.14, 0.02, 0.72, 0.10, "Tập khuyết tật đã xác thực ở cấp mầm → Chuyển sang Tầng 4", "#E8F4EA", "#2E6B3E", fontsize=8.6, bold=True)

    draw_arrow(ax, 0.50, 0.35, 0.50, 0.30)
    draw_arrow(ax, 0.50, 0.17, 0.50, 0.12)

    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "hinh_3_3_de_xuat_6_luong_va_kiem_chung.png"), dpi=300)
    plt.close(fig)


def fig_3_4_pillar_se2_halo():
    fig, ax = plt.subplots(figsize=(W_IN, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        ("1. Hợp nhất mảnh thẳng hàng và mảnh gần nhau\ntheo khoảng cách đường bao thực (contour)", "#EAF1F8", "#2B4C7E"),
        ("2. Pillar 1A (Chromatic Geodesic):\nLan truyền sắc độ phủ đủ chiều dài ruy-băng, chặn tràn nền", "#EAF1F8", "#2B4C7E"),
        ("3. Pillar 2B (Global SE(2) Seeding):\nTính bản đồ hướng SE(2) và gieo mầm tuyến tính không cần mầm ban đầu", "#DFECF7", "#1F4E79"),
        ("4. Cổng lọc viền bóng silhouette:\nLoại mầm nứt/dây vô sắc chạy song song sát mép tách nền", "#FDF3E7", "#A65E00"),
        ("5. Pillar 1B (SE(2) Elastica):\nTheo dấu đường cong 2 tầng và chặn bước leo dọc mép silhouette", "#DFECF7", "#1F4E79"),
        ("6. Khử trùng lặp chéo lớp theo mặt nạ thực\n→ Khử trùng lặp đa góc 3D (Composite Cost)", "#E8F4EA", "#2E6B3E"),
    ]
    h = 0.122
    gap = 0.042
    top = 0.965
    for i, (txt, fc, ec) in enumerate(steps):
        y = top - h - i * (h + gap)
        draw_box(ax, 0.03, y, 0.94, h, txt, fc=fc, ec=ec, fontsize=8.6)
        if i < len(steps) - 1:
            draw_arrow(ax, 0.50, y, 0.50, y - gap)

    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "hinh_3_4_hoan_thien_se2_va_chan_vien.png"), dpi=300)
    plt.close(fig)


def fig_3_5_m1_m5_chart():
    # Load directly from raw benchmark JSON files (apples-to-apples, no hand-crafted Glare Gate)
    files = [
        ("M1\nCIELAB", "m1_cielab_benchmark_results.json"),
        ("M2\nResNet-50", "m2_resnet50_benchmark_results.json"),
        ("M3\nCLIP", "m3_clip_benchmark_results.json"),
        ("M4\nDINOv2\nCosine", "m4_dinov2_cosine_benchmark_results.json"),
        ("M5\nDINOv2 +\nPairwise", "m5_spatial_pairwise_benchmark_results.json"),
    ]
    models, acc_d25, macro_f1, far_d2 = [], [], [], []
    for lbl, fn in files:
        with open(os.path.join(BENCH_DIR, fn), "r", encoding="utf-8") as f:
            d = json.load(f)
        sm = d["scenario_metrics"]
        models.append(lbl)
        avg_d25 = sum(sm[k]["accuracy"] for k in ("D2", "D3", "D4", "D5")) / 4.0 * 100.0
        acc_d25.append(round(avg_d25, 1))
        avg_f1 = sum(sm[k]["macro_f1"] for k in ("D1", "D2", "D3", "D4", "D5")) / 5.0 * 100.0
        macro_f1.append(round(avg_f1, 1))
        far_d2.append(round(sm["D2"]["false_alarm_rate"], 1))

    x = range(len(models))
    w = 0.26

    fig, ax = plt.subplots(figsize=(W_IN, 4.1), dpi=300)
    b1 = ax.bar([i - w for i in x], acc_d25, width=w, label="Accuracy D2–D5 thử thách (%)", color="#2B5C8F", edgecolor="#1A1A1A", linewidth=0.6)
    b2 = ax.bar(x, macro_f1, width=w, label="Macro F1 (D1–D5) × 100 (%)", color="#7BAFD4", edgecolor="#1A1A1A", linewidth=0.6, hatch="//")
    b3 = ax.bar([i + w for i in x], far_d2, width=w, label="FAR trên D2 Lóa (%) — thấp hơn tốt hơn", color="#D97B48", edgecolor="#1A1A1A", linewidth=0.6, hatch="..")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val:.1f}".replace(".", ",")
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, lbl, ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(list(x))
    ax.set_xticklabels(models, fontsize=8.8)
    ax.set_ylabel("Giá trị (%)", fontsize=9.2)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.4, frameon=True)

    plt.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT_DIR, "hinh_3_5_doi_chuan_m1_m5.png"), dpi=300)
    plt.close(fig)


def fig_3_6_ablation_chart():
    # Read strictly from raw JSON evidence
    with open(os.path.join(EVIDENCE_DIR, "v12_post_pillar2b_d1_d4_report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    sc = rep["scenarios"]
    base_d1_d3 = sc["D1"]["baseline_dual_regime"]["macro_f1"] * 100.0
    base_d4 = sc["D4"]["baseline_dual_regime"]["macro_f1"] * 100.0
    base_mean = sum(sc[k]["baseline_dual_regime"]["macro_f1"] for k in ("D1", "D2", "D3", "D4")) / 4.0 * 100.0

    post_d1_d3 = sc["D1"]["post_pillar2b"]["macro_f1"] * 100.0
    post_d4 = sc["D4"]["post_pillar2b"]["macro_f1"] * 100.0
    post_mean = sum(sc[k]["post_pillar2b"]["macro_f1"] for k in ("D1", "D2", "D3", "D4")) / 4.0 * 100.0

    groups = ["D1–D3 Macro F1", "D4 Macro F1\n(Nghiêng góc)", "MeanMF1\n(D1–D4)"]
    vals_base = [base_d1_d3, base_d4, base_mean]
    vals_post = [post_d1_d3, post_d4, post_mean]

    x = range(len(groups))
    w = 0.34

    fig, ax = plt.subplots(figsize=(W_IN, 3.9), dpi=300)
    b1 = ax.bar([i - w / 2 for i in x], vals_base, width=w, label="Trước Pillar 2B và Cổng lọc viền bóng", color="#7BAFD4", edgecolor="#1A1A1A", linewidth=0.6, hatch="//")
    b2 = ax.bar([i + w / 2 for i in x], vals_post, width=w, label="Phiên bản hoàn chỉnh (+ Pillar 2B + Cổng lọc viền bóng)", color="#2B5C8F", edgecolor="#1A1A1A", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=8.6)

    ax.set_xticks(list(x))
    ax.set_xticklabels(groups, fontsize=9.0)
    ax.set_ylabel("Macro F1 (%)", fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=8.5, frameon=True)

    plt.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT_DIR, "hinh_3_6_ablation_pipeline.png"), dpi=300)
    plt.close(fig)
    print(f"Verified from JSON: base_mean={base_mean:.2f}%, post_mean={post_mean:.2f}%, D4={base_d4:.2f}%->{post_d4:.2f}%")


def fig_3_7_real_outputs():
    items = [
        ("session_02b2aaa6_front_thread.jpg", "(a) Phiên 02b2aaa6 (mặt trước): THREAD — Pillar 1B bám liền mạch sợi dây đen"),
        ("session_b4b3df28_back_ribbon.jpg", "(b) Phiên b4b3df28 (mặt sau): RIBBON — Pillar 1A phủ trọn dải băng xanh"),
        ("session_e5a41425_front_crack_p2b.jpg", "(c) Phiên e5a41425 (mặt trước): CRACK — Pillar 2B gieo mầm trên nền moiré"),
        ("session_b710fcbb_back_clean_halo.jpg", "(d) Phiên b710fcbb (mặt sau): INTACT — 0 cảnh báo giả nhờ Cổng lọc viền bóng silhouette"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(W_IN, 8.6), dpi=300)
    for ax, (fname, title) in zip(axes, items):
        img = Image.open(os.path.join(REAL_DIR, fname)).convert("RGB")
        ax.imshow(img)
        ax.set_title(title, fontsize=8.6, pad=3, loc="left", color="#1A1A1A")
        ax.axis("off")

    plt.tight_layout(pad=0.35, h_pad=0.55)
    fig.savefig(os.path.join(OUT_DIR, "hinh_3_7_ket_qua_thuc_te_di_dong.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_3_1_architecture()
    fig_3_2_alignment()
    fig_3_3_streams_verifier()
    fig_3_4_pillar_se2_halo()
    fig_3_5_m1_m5_chart()
    fig_3_6_ablation_chart()
    fig_3_7_real_outputs()
    print("Regenerated all 7 standardized Chapter 3 figures successfully.")
