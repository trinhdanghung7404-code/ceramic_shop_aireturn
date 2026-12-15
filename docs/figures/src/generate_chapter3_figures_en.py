"""
Generate complete English 300-DPI figures for Chapter 3 (Complete-Revised-English-Report_Ch3_fixed_v3.docx).
All labels in English, decimal points (.), DejaVu Sans >= 8.5 pt, bar charts start strictly at 0.
Output folder: docs/figures/generated_en/
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(BASE_DIR, "docs", "figures", "generated_en")
REAL_DIR = os.path.join(BASE_DIR, "docs", "figures", "real_sessions")
EVIDENCE_DIR = os.path.join(BASE_DIR, "evidence")
BENCH_DIR = os.path.join(BASE_DIR, "benchmarks", "results")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

W_IN = 6.30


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


def fig_3_1_en():
    fig, ax = plt.subplots(figsize=(W_IN, 5.4), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    boxes = [
        ("Input: 4 Smartphone Capture Views (Front, Back, Left, Right)\n+ Reference Fingerprint Profile (.pt)", "#F5F5F5", "#555555", True),
        ("Layer 1: Preprocessing & Background Removal\nu2netp (rembg), border-crop check, 1024×1024 centering", "#EAF1F8", "#2B4C7E", False),
        ("Layer 2: Illumination Normalization & Two-Stage Alignment\nLog-Retinex CIE L*a*b*, SIFT/RANSAC + Farnebäck Flow, Glare Mask", "#EAF1F8", "#2B4C7E", False),
        ("Layer 3: 7-Stream Proposals & DINOv2 Verification\n7 Streams → SpatialPairwiseVerifier (16×16) → CD-MLP Classifier", "#DFECF7", "#1F4E79", False),
        ("Layer 4: SE(2) Defect Refinement & Halo Rejection\nPillar 1A, Pillar 2B, Silhouette-Rim Halo Gate, Pillar 1B", "#DFECF7", "#1F4E79", False),
        ("Layer 5: Adjacent-View 3D Deduplication & Session Verdict\nComposite-Cost merging, aiDamageScore, 3-panel visualization", "#E8F4EA", "#2E6B3E", False),
    ]
    h, gap, top = 0.122, 0.042, 0.965
    for i, (txt, fc, ec, bold) in enumerate(boxes):
        y = top - h - i * (h + gap)
        draw_box(ax, 0.03, y, 0.94, h, txt, fc=fc, ec=ec, fontsize=8.6, bold=bold)
        if i < len(boxes) - 1:
            draw_arrow(ax, 0.50, y, 0.50, y - gap)
    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_1_architecture_en.png"), dpi=300)
    plt.close(fig)


def fig_3_3_en():
    fig, ax = plt.subplots(figsize=(W_IN, 3.9), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    draw_box(ax, 0.04, 0.80, 0.42, 0.15, "Background-Removed Return Photo\n(1024×1024)", "#F5F5F5", "#555555", fontsize=8.6)
    draw_box(ax, 0.54, 0.80, 0.42, 0.15, "Reference Image from .pt Profile\n(1024×1024)", "#F5F5F5", "#555555", fontsize=8.6)
    draw_box(ax, 0.06, 0.55, 0.88, 0.16, "Step 1: Global Alignment via Hierarchical SIFT + RANSAC\n(4-DoF Similarity → Homography + Silhouette Fallback & IoU Quality Gate)", "#EAF1F8", "#2B4C7E", fontsize=8.4)
    draw_box(ax, 0.06, 0.30, 0.88, 0.16, "Step 2: Log-Retinex Illumination Normalization & Von Kries Adaptation\nPhotometric matching to the warped reference in CIE L*a*b* space", "#DFECF7", "#1F4E79", fontsize=8.4)
    draw_box(ax, 0.06, 0.04, 0.88, 0.17, "Step 3: Local Non-Linear Refinement & Physics-Based Glare Filtering\nDense Farnebäck Optical Flow (512×512) + Glare Mask & common_vase → Layer 3", "#E8F4EA", "#2E6B3E", fontsize=8.4)
    draw_arrow(ax, 0.25, 0.80, 0.35, 0.71)
    draw_arrow(ax, 0.75, 0.80, 0.65, 0.71)
    draw_arrow(ax, 0.50, 0.55, 0.50, 0.46)
    draw_arrow(ax, 0.50, 0.30, 0.50, 0.21)
    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_3_alignment_en.png"), dpi=300)
    plt.close(fig)


def fig_3_4_en():
    fig, ax = plt.subplots(figsize=(W_IN, 5.5), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    top_streams = [
        ("Stream 1\nChromatic S1\n(Ribbons/Tape)", 0.02),
        ("Stream 2\nSIFT Diff\n(Cracks/Stains)", 0.265),
        ("Stream 3\nBoundary Chip\n(Rim/Base)", 0.51),
        ("Stream 4\nGlaze Crater\n(Interior Chip)", 0.755),
    ]
    y_bus_top = 0.77
    ax.plot([0.132, 0.867], [y_bus_top, y_bus_top], color="#2B4C7E", lw=1.1)
    for txt, x in top_streams:
        draw_box(ax, x, 0.81, 0.225, 0.16, txt, "#EAF1F8", "#2B4C7E", fontsize=8.5)
        ax.plot([x + 0.112, x + 0.112], [0.81, y_bus_top], color="#2B4C7E", lw=1.1)
    y_bus_main = 0.53
    ax.plot([0.867, 0.98, 0.98, 0.50], [y_bus_top, y_bus_top, y_bus_main, y_bus_main], color="#2B4C7E", lw=1.1)

    bot_streams = [
        ("Stream 5\nGlaze Hairline\n(Thin Cracks)", 0.05),
        ("Stream 6\nDualscale Salient\n(Stains/Large)", 0.365),
        ("Stream 7\nPairwise DINOv2\n(Dense Motifs)", 0.68),
    ]
    ax.plot([0.165, 0.795], [y_bus_main, y_bus_main], color="#2B4C7E", lw=1.1)
    for txt, x in bot_streams:
        draw_box(ax, x, 0.57, 0.23, 0.16, txt, "#EAF1F8", "#2B4C7E", fontsize=8.5)
        ax.plot([x + 0.115, x + 0.115], [0.57, y_bus_main], color="#2B4C7E", lw=1.1)

    draw_arrow(ax, 0.50, y_bus_main, 0.50, 0.49)
    draw_box(ax, 0.04, 0.35, 0.92, 0.14, "Spatial Pairwise Verification Gate (SpatialPairwiseVerifier Dual-Regime)\nShift-tolerant bidirectional correspondence on 16×16 DINOv2 grids (Studio / Phone)", "#DFECF7", "#1F4E79", fontsize=8.4)
    draw_box(ax, 0.04, 0.17, 0.92, 0.13, "Physical Glare Filtering & CD-MLP Classifier (53,860 parameters)\n4 Softmax Classes: Normal, Crack, Chip, Stain (Ribbon/Thread via Stream 1 & Pillars 1A/1B)", "#EAF1F8", "#2B4C7E", fontsize=8.2)
    draw_box(ax, 0.14, 0.02, 0.72, 0.10, "Verified Seed-Level Defects → Passed to Layer 4", "#E8F4EA", "#2E6B3E", fontsize=8.6, bold=True)
    draw_arrow(ax, 0.50, 0.35, 0.50, 0.30)
    draw_arrow(ax, 0.50, 0.17, 0.50, 0.12)
    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_4_streams_en.png"), dpi=300)
    plt.close(fig)


def fig_3_5_en():
    fig, ax = plt.subplots(figsize=(W_IN, 5.4), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [
        ("1. Fragment Merging & Cross-Class Suppression\nUsing true Euclidean contour distance and pixel-mask overlap", "#EAF1F8", "#2B4C7E"),
        ("2. Pillar 1A (Chromatic Geodesic Propagation):\nReconnects colored ribbons/tape, blocks background spillover", "#EAF1F8", "#2B4C7E"),
        ("3. Pillar 2B (Global SE(2) Seeding):\nShared SE(2) orientation map & seed-free linear defect recovery", "#DFECF7", "#1F4E79"),
        ("4. Silhouette-Rim Halo Gate (Check A):\nRejects elongated achromatic rim-parallel segmentation halos", "#FDF3E7", "#A65E00"),
        ("5. Pillar 1B (Two-Tier SE(2) Elastica + Halo Check B):\nSmooth tangent tracing across motifs; blocks rim-climbing steps", "#DFECF7", "#1F4E79"),
        ("6. Adjacent-View 3D Deduplication (Composite Cost ≤ 0.38)\n→ Session Verdict & aiDamageScore", "#E8F4EA", "#2E6B3E"),
    ]
    h, gap, top = 0.122, 0.042, 0.965
    for i, (txt, fc, ec) in enumerate(steps):
        y = top - h - i * (h + gap)
        draw_box(ax, 0.03, y, 0.94, h, txt, fc=fc, ec=ec, fontsize=8.5)
        if i < len(steps) - 1:
            draw_arrow(ax, 0.50, y, 0.50, y - gap)
    plt.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_5_layer4_en.png"), dpi=300)
    plt.close(fig)


def fig_3_7_en():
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
        acc_d25.append(round(sum(sm[k]["accuracy"] for k in ("D2", "D3", "D4", "D5")) / 4.0 * 100.0, 1))
        macro_f1.append(round(sum(sm[k]["macro_f1"] for k in ("D1", "D2", "D3", "D4", "D5")) / 5.0 * 100.0, 1))
        far_d2.append(round(sm["D2"]["false_alarm_rate"], 1))

    x = range(len(models)); w = 0.26
    fig, ax = plt.subplots(figsize=(W_IN, 4.1), dpi=300)
    b1 = ax.bar([i - w for i in x], acc_d25, width=w, label="Challenging Accuracy D2–D5 (%)", color="#2B5C8F", edgecolor="#1A1A1A", linewidth=0.6)
    b2 = ax.bar(x, macro_f1, width=w, label="Macro F1 (D1–D5) × 100 (%)", color="#7BAFD4", edgecolor="#1A1A1A", linewidth=0.6, hatch="//")
    b3 = ax.bar([i + w for i in x], far_d2, width=w, label="Glare FAR on D2 (%) — lower is better", color="#D97B48", edgecolor="#1A1A1A", linewidth=0.6, hatch="..")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(models, fontsize=8.8)
    ax.set_ylabel("Score (%)", fontsize=9.2); ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.4, frameon=True)
    plt.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_7_m1_m5_en.png"), dpi=300)
    plt.close(fig)


def fig_3_8_en():
    # Bar chart strictly starting at 0 (fixing the truncated Y=60 bug!)
    groups = ["D1 Macro F1 (%)", "D4 Macro F1\n(Perspective Tilt, %)", "MeanMF1\n(D1–D4, %)"]
    c1 = [79.85, 76.65, 78.39]
    c2 = [97.34, 91.45, 95.87]
    c3 = [97.34, 91.76, 95.95]
    c4 = [97.34, 91.76, 95.95]

    x = range(len(groups)); w = 0.19
    fig, ax = plt.subplots(figsize=(W_IN, 4.0), dpi=300)
    bars_all = [
        ax.bar([i - 1.5 * w for i in x], c1, width=w, label="w/o SpatialPairwiseVerifier", color="#D97B48", edgecolor="#1A1A1A", linewidth=0.6, hatch=".."),
        ax.bar([i - 0.5 * w for i in x], c2, width=w, label="w/o Farnebäck Optical Flow", color="#A8C8E6", edgecolor="#1A1A1A", linewidth=0.6, hatch="//"),
        ax.bar([i + 0.5 * w for i in x], c3, width=w, label="w/o Pillar 2B (Halo Gate on)", color="#5B8EC1", edgecolor="#1A1A1A", linewidth=0.6, hatch="\\\\"),
        ax.bar([i + 1.5 * w for i in x], c4, width=w, label="Full Proposed Pipeline", color="#1F4E79", edgecolor="#1A1A1A", linewidth=0.6),
    ]
    for bi, bars in enumerate(bars_all):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if bi == 3 else "normal")
    ax.set_xticks(list(x)); ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylabel("Macro F1 (%)", fontsize=9.2); ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.3, frameon=True)
    plt.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_8_ablation_en.png"), dpi=300)
    plt.close(fig)


def fig_3_9_en():
    items = [
        ("session_02b2aaa6_front_thread.jpg", "(a) Session 02b2aaa6 (front): THREAD — Pillar 1B traces full dark thread across sail motif"),
        ("session_b4b3df28_back_ribbon.jpg", "(b) Session b4b3df28 (back): RIBBON — Pillar 1A covers full blue tape length"),
        ("session_e5a41425_front_crack_p2b.jpg", "(c) Session e5a41425 (front): CRACK — Pillar 2B seed-free recovery on moiré recapture"),
        ("session_b710fcbb_back_clean_halo.jpg", "(d) Session b710fcbb (back): INTACT — 0 false alarms via Silhouette-Rim Halo Gate"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(W_IN, 8.6), dpi=300)
    for ax, (fname, title) in zip(axes, items):
        img = Image.open(os.path.join(REAL_DIR, fname)).convert("RGB")
        ax.imshow(img)
        ax.set_title(title, fontsize=8.5, pad=3, loc="left", color="#1A1A1A")
        ax.axis("off")
    plt.tight_layout(pad=0.35, h_pad=0.55)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_9_sessions_en.png"), dpi=300)
    plt.close(fig)


def fig_3_10_public_en():
    with open(os.path.join(EVIDENCE_DIR, "public_benchmark_pillar1_report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    comb = rep["benchmarks"]["all_heldout_combined"]
    unseen_b = rep["benchmarks"]["unseen_mvtec_bottle"]
    unseen_c = rep["benchmarks"]["unseen_visa_chewinggum"]

    keys = [
        ("CIELAB\nΔE", "M1_CIELAB_DeltaE"),
        ("ResNet-50\nCosine", "M2_ResNet50_Cosine"),
        ("DINOv2\nDirect Cosine", "M3_DINOv2_DirectCosine"),
        ("DINOv2 +\nCD-MLP", "M4_DINOv2_CDMLP"),
        ("DINOv2 +\nSpatialPairwise\n(Ours)", "M5_DINOv2_SpatialPairwiseVerifier"),
    ]
    labels = [k[0] for k in keys]
    f1_bottle = [unseen_b[k[1]]["macro_f1"] * 100.0 for k in keys]
    f1_gum = [unseen_c[k[1]]["macro_f1"] * 100.0 for k in keys]
    f1_all = [comb[k[1]]["macro_f1"] * 100.0 for k in keys]

    x = range(len(labels)); w = 0.26
    fig, ax = plt.subplots(figsize=(W_IN, 4.1), dpi=300)
    b1 = ax.bar([i - w for i in x], f1_bottle, width=w, label="Unseen MVTec AD bottle (n=123)", color="#7BAFD4", edgecolor="#1A1A1A", linewidth=0.6, hatch="//")
    b2 = ax.bar(x, f1_gum, width=w, label="Unseen VisA chewinggum (n=200)", color="#6BA368", edgecolor="#1A1A1A", linewidth=0.6, hatch="..")
    b3 = ax.bar([i + w for i in x], f1_all, width=w, label="All Held-Out Public Combined (n=1,064)", color="#1F4E79", edgecolor="#1A1A1A", linewidth=0.6)
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.3)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8.7)
    ax.set_ylabel("Macro F1 × 100 (%)", fontsize=9.2); ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.2, frameon=True)
    plt.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT_DIR, "fig_3_10_public_benchmark_en.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_3_1_en()
    fig_3_3_en()
    fig_3_4_en()
    fig_3_5_en()
    fig_3_7_en()
    fig_3_8_en()
    fig_3_9_en()
    fig_3_10_public_en()
    print("Generated all 8 English 300-DPI Chapter 3 figures in", OUT_DIR)
