"""
Upgrade Complete-Revised-English-Report_Ch3_fixed_v6.docx -> v7.docx:
1. Regenerate Figure 3.7 (fig_3_10_public_benchmark_en.png) with 3-dataset results
   (MVTec AD + VisA + MPDD, 3 unseen categories + 1,397 combined held-out pairs).
2. Update Section 3.6.2, Table 3.6, Figure 3.7 caption, Table 3.11 (Reproducibility Map),
   Section 3.5.3 (P0529), Section 3.7 (P0565), Section 3.8 (P0571) from raw JSON
   evidence/public_benchmark_pillar1_3datasets_report.json.
3. Replace "identical-instance" with academically exact "standardized rigid-object
   (cross-instance reference pairing)" across Chapter 3.
4. Append IEEE reference [9] MPDD (Jezek et al., ICUMT 2021).
"""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

REPO = Path(r"C:\Users\Admin\Documents\Module4_AIReturn")
V6_PATH = Path(r"C:\Users\Admin\Downloads\Complete-Revised-English-Report_Ch3_fixed_v6.docx")
V7_PATH = Path(r"C:\Users\Admin\Downloads\Complete-Revised-English-Report_Ch3_fixed_v7.docx")
JSON_3DS = REPO / "evidence" / "public_benchmark_pillar1_3datasets_report.json"
FIG_OUT = REPO / "docs" / "figures" / "generated_en" / "fig_3_10_public_benchmark_en.png"


def generate_fig37_3datasets(rep: dict):
    bm = rep["benchmarks"]
    keys = [
        ("CIELAB\nΔE", "M1_CIELAB_DeltaE"),
        ("ResNet-50\nCosine", "M2_ResNet50_Cosine"),
        ("DINOv2\nDirect Cosine", "M3_DINOv2_DirectCosine"),
        ("DINOv2 +\nCD-MLP", "M4_DINOv2_CDMLP"),
        ("DINOv2 +\nSpatialPairwise\n(Ours)", "M5_DINOv2_SpatialPairwiseVerifier"),
    ]
    labels = [k[0] for k in keys]
    f1_bot = [bm["unseen_mvtec_bottle"][k[1]]["macro_f1"] * 100.0 for k in keys]
    f1_gum = [bm["unseen_visa_chewinggum"][k[1]]["macro_f1"] * 100.0 for k in keys]
    f1_mpd = [bm["unseen_mpdd_metal_plate"][k[1]]["macro_f1"] * 100.0 for k in keys]
    f1_all = [bm["all_heldout_combined"][k[1]]["macro_f1"] * 100.0 for k in keys]

    x = list(range(len(labels)))
    w = 0.20
    fig, ax = plt.subplots(figsize=(7.2, 4.35), dpi=300)
    b1 = ax.bar([i - 1.5 * w for i in x], f1_bot, width=w, label="Unseen MVTec bottle (n=123)", color="#7BAFD4", edgecolor="#1A1A1A", linewidth=0.55, hatch="//")
    b2 = ax.bar([i - 0.5 * w for i in x], f1_gum, width=w, label="Unseen VisA chewinggum (n=200)", color="#6BA368", edgecolor="#1A1A1A", linewidth=0.55, hatch="..")
    b3 = ax.bar([i + 0.5 * w for i in x], f1_mpd, width=w, label="Unseen MPDD metal_plate (n=97)", color="#E09F3E", edgecolor="#1A1A1A", linewidth=0.55, hatch="xx")
    b4 = ax.bar([i + 1.5 * w for i in x], f1_all, width=w, label="All 3-Dataset Held-Out (n=1,397)", color="#1F4E79", edgecolor="#1A1A1A", linewidth=0.55)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("Macro F1 × 100 (%)", fontsize=9.0)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.0, frameon=True)
    plt.tight_layout(pad=0.25)
    fig.savefig(str(FIG_OUT), dpi=300)
    plt.close(fig)
    print(f"[FIG] Regenerated 3-dataset Figure 3.7 -> {FIG_OUT}")


def set_cell_shading(cell, hex_color: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def set_cell_margins(cell, top=55, bottom=55, left=65, right=65):
    cell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/>'
            f'<w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/>'
            f'</w:tcMar>'
        )
    )


def set_table_borders(table, color="BFBFBF", sz="4"):
    table._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="2F5496"/>'
            f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f'</w:tblBorders>'
        )
    )


def style_run(run, size_pt=9.0, bold=False, color=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def build_styled_table(doc, headers, rows, col_widths_in, bold_rows):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)
    hdr = tbl.rows[0]
    hdr._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for ci, h in enumerate(headers):
        c = hdr.cells[ci]
        set_cell_shading(c, "1F3864")
        set_cell_margins(c, top=65, bottom=65, left=60, right=60)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        style_run(p.add_run(h), size_pt=8.5, bold=True, color=(255, 255, 255))

    for ri, rvals in enumerate(rows):
        row = tbl.rows[ri + 1]
        bg = "EEF3FA" if ri in bold_rows else ("F8F9FB" if ri % 2 == 1 else "FFFFFF")
        for ci, val in enumerate(rvals):
            c = row.cells[ci]
            set_cell_shading(c, bg)
            set_cell_margins(c, top=50, bottom=50, left=60, right=60)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            style_run(p.add_run(str(val)), size_pt=8.3, bold=(ri in bold_rows))

    for row in tbl.rows:
        for ci, w in enumerate(col_widths_in):
            row.cells[ci].width = Inches(w)
    return tbl


def main():
    assert V6_PATH.exists(), f"Missing {V6_PATH}"
    rep = json.loads(JSON_3DS.read_text(encoding="utf-8"))
    generate_fig37_3datasets(rep)

    doc = docx.Document(str(V6_PATH))
    bm = rep["benchmarks"]
    zs_v = rep["cross_dataset"]["mvtec_to_visa_zeroshot"]
    zs_m = rep["cross_dataset"]["mvtec_visa_to_mpdd_zeroshot"]

    # 1. Replace Figure 3.7 embedded image blob (rId115 / image71.png)
    doc.part.related_parts["rId115"]._blob = FIG_OUT.read_bytes()

    # 2. Update Section 3.5.3 (P0529) & Section 3.6.2 (P0534..P0539)
    for p in doc.paragraphs:
        if p.text.startswith("- Three-Tier Anti-Leakage Protocol on Public Benchmarks"):
            p.text = (
                "- Three-Tier Anti-Leakage Protocol on Public Benchmarks (V13 / V14): Pillar 1 enforces "
                "(i) deterministic image-level 60%/40% splitting on in-domain categories so no test return image ever "
                "appears during training; (ii) 100% unseen-category hold-outs across all three benchmarks "
                "(MVTec AD bottle, n = 123; VisA chewinggum, n = 200; MPDD metal_plate, n = 97) excluded entirely "
                "from training and threshold calibration; and (iii) strict cross-dataset zero-shot transfers "
                "(MVTec AD → VisA, n = 500; and MVTec AD + VisA → MPDD reflective metal parts, n = 333). "
                "All nine controlled ceramic mobile capture sessions remained strictly untouched."
            )
        elif p.text.strip().startswith("3.6.2. External Validation"):
            p.text = "3.6.2. External Validation on 100% Real-Defect Public Benchmarks (MVTec AD, VisA & MPDD) and Cross-Domain Transfer"
        elif p.text.startswith("To verify that SpatialPairwiseVerifier generalizes to genuine physical defects"):
            p.text = (
                "To verify that SpatialPairwiseVerifier generalizes to genuine physical defects rather than memorizing "
                "synthetic ceramic artifacts, an independent two-pillar external validation study was conducted across "
                "three peer-reviewed industrial anomaly detection benchmarks containing 100% real physical defects: "
                "MVTec AD (CVPR 2019) [7] (six standardized rigid-object categories: bottle [unseen], capsule, pill, "
                "metal_nut, transistor, and toothbrush; 1,998 pairs), VisA (ECCV 2022) [8] (five categories: "
                "chewinggum [unseen], pcb1, pcb2, candle, and capsules; 1,400 pairs), and MPDD (IEEE 2021) [9] "
                "(six reflective metal-part categories with strong specular highlights analogous to glossy ceramic glaze: "
                "metal_plate [unseen], bracket_black, bracket_brown, bracket_white, connector, and tubes; 1,003 pairs), "
                "totaling 4,401 cross-instance reference-return pairs across 17 categories. Because these public benchmarks "
                "are originally single-image anomaly datasets, pairs were constructed via cross-instance reference pairing "
                "(pairing a distinct Normal training sample from the same standardized SKU category as the reference with a "
                "Normal or Defective sample as the return) under the three-tier anti-leakage protocol in Section 3.5.3."
            )
        elif p.text.startswith("Table 3.6. Pillar 1 external benchmark comparison"):
            p.text = "Table 3.6. Pillar 1 external benchmark comparison across three public real-defect datasets (MVTec AD [7], VisA [8], and MPDD [9]; 4,401 total pairs, 0% synthetic defects)."
        elif p.text.startswith("Figure 3.7. External benchmark comparison"):
            p.text = (
                "Figure 3.7. External benchmark comparison of five pairwise defect-detection methods across three "
                "100% real-defect public datasets (MVTec AD [7], VisA [8], and MPDD [9]; n = 1,397 held-out pairs "
                "including three unseen categories; cross-dataset zero-shot results are reported in Table 3.6)."
            )
        elif p.text.startswith("As shown in Table 3.6 and Figure 3.7"):
            m5 = bm["all_heldout_combined"]["M5_DINOv2_SpatialPairwiseVerifier"]
            m4 = bm["all_heldout_combined"]["M4_DINOv2_CDMLP"]
            m3 = bm["all_heldout_combined"]["M3_DINOv2_DirectCosine"]
            b_bot = bm["unseen_mvtec_bottle"]["M5_DINOv2_SpatialPairwiseVerifier"]
            b_gum = bm["unseen_visa_chewinggum"]["M5_DINOv2_SpatialPairwiseVerifier"]
            b_mpd = bm["unseen_mpdd_metal_plate"]["M5_DINOv2_SpatialPairwiseVerifier"]
            p.text = (
                f"As shown in Table 3.6 and Figure 3.7, DINOv2 + SpatialPairwiseVerifier achieves {m5['auroc']:.4f} AUROC, "
                f"{m5['accuracy_pct']:.2f}% Accuracy, and {m5['macro_f1']:.4f} Macro F1 across all 1,397 held-out real-defect "
                f"pairs spanning MVTec AD, VisA, and MPDD, slashing the False Alarm Rate (FAR) from {m3['far_pct']:.2f}% "
                f"(DINOv2 Direct Cosine) and {m4['far_pct']:.2f}% (DINOv2 + CD-MLP) down to {m5['far_pct']:.2f}% at "
                f"{m5['recall_pct']:.2f}% recall. On the three 100% unseen categories never observed during training, it achieves "
                f"{b_bot['macro_f1']:.4f} Macro F1 on MVTec AD bottle (AUROC {b_bot['auroc']:.4f}), {b_gum['macro_f1']:.4f} "
                f"on VisA chewinggum (FAR 0.00%), and {b_mpd['macro_f1']:.4f} on reflective MPDD metal_plate (AUROC {b_mpd['auroc']:.4f}, "
                f"100.00% recall). Under strict cross-dataset zero-shot transfer, SpatialPairwiseVerifier retains "
                f"{zs_v['auroc']:.4f} AUROC / {zs_v['macro_f1']:.4f} Macro F1 on MVTec AD → VisA (n = 500) and "
                f"{zs_m['auroc']:.4f} AUROC / {zs_m['accuracy_pct']:.2f}% Accuracy / {zs_m['macro_f1']:.4f} Macro F1 "
                f"(FAR {zs_m['far_pct']:.2f}%) when trained solely on MVTec AD + VisA and tested zero-shot on reflective "
                f"metal parts in MPDD (n = 333), demonstrating strong cross-material generalization."
            )
        elif p.text.startswith("- In-domain synthetic and simulated evaluation scope:"):
            p.text = (
                "- In-domain synthetic and simulated evaluation scope: Although Section 3.6.2 externally validates "
                "SpatialPairwiseVerifier on 100% real physical defects across MVTec AD [7], VisA [8], and MPDD [9] "
                "(0.9955 AUROC, 0.9757 Macro F1, 0.75% FAR across 1,397 held-out pairs; 0.9591 zero-shot AUROC on MPDD "
                "reflective metal; and 8/9 controlled mobile capture sessions under zero-synthetic-defect transfer), "
                "the in-domain 306-image ceramic D1–D4 suite remains synthesized from parent photographs shared with the "
                "reference pool, and the six simulated-defect mobile sessions use reversible physical simulations rather "
                "than permanently destroyed vases."
            )
        elif p.text.startswith("Chapter 3 presented the five-layer ReferencePipeline architecture"):
            p.text = (
                "Chapter 3 presented the five-layer ReferencePipeline architecture (Sections 3.1–3.4), formalized the "
                "anti-leakage training protocol and dual-regime conformal calibration (Section 3.5), and evaluated the "
                "system across three complementary tiers (Section 3.6): (i) Pillar 1 external validation on 100% real "
                "physical defects across MVTec AD [7], VisA [8], and MPDD [9] (4,401 total pairs; 0.9955 AUROC, 0.9757 "
                "Macro F1, 0.75% FAR across 1,397 held-out pairs; 0.9590–0.9919 Macro F1 across three 100% unseen "
                "categories; and 0.9591–0.9699 AUROC under cross-dataset zero-shot transfer); (ii) Pillar 2 cross-domain "
                "transfer to Hữu Nhật Ceramics with 0% synthetic defects (8/9 controlled mobile capture sessions, 3/3 "
                "intact at 0 FP); and (iii) in-domain ceramic evaluation (0.9595 MeanMF1 on 306 D1–D4 images, FAR D2 = "
                "13.4% for standalone M5, and 9/9 controlled mobile capture sessions with 0 false alarms on all 3 intact "
                "vases and 6/6 simulated-defect sessions detected, with one minor auxiliary alert in session 66379f44)."
            )

    # 3. Replace Table 3.6 (T09) with 3-dataset Table 3.6 (6 columns, 7 data rows)
    old_t09 = doc.tables[9]
    t36_headers = [
        "Method",
        "Unseen MVTec\nbottle (n=123)",
        "Unseen VisA\ngum (n=200)",
        "Unseen MPDD\nplate (n=97)",
        "All 3-DS Held-out\n(n=1,397) AUC/Acc/F1",
        "Held-out\nRec / FAR (%)",
    ]
    model_labels = [
        ("M1_CIELAB_DeltaE", "CIELAB ΔE"),
        ("M2_ResNet50_Cosine", "ResNet-50 Cosine"),
        ("M3_DINOv2_DirectCosine", "DINOv2 Direct Cosine"),
        ("M4_DINOv2_CDMLP", "DINOv2 + CD-MLP"),
        ("M5_DINOv2_SpatialPairwiseVerifier", "DINOv2 + SpatialPairwiseVerifier (Ours)"),
    ]
    t36_rows = []
    for key, label in model_labels:
        b1 = bm["unseen_mvtec_bottle"][key]
        b2 = bm["unseen_visa_chewinggum"][key]
        b3 = bm["unseen_mpdd_metal_plate"][key]
        ba = bm["all_heldout_combined"][key]
        t36_rows.append([
            label,
            f"{b1['auroc']:.4f} / {b1['macro_f1']:.4f}",
            f"{b2['auroc']:.4f} / {b2['macro_f1']:.4f}",
            f"{b3['auroc']:.4f} / {b3['macro_f1']:.4f}",
            f"{ba['auroc']:.4f} / {ba['accuracy_pct']:.2f}% / {ba['macro_f1']:.4f}",
            f"{ba['recall_pct']:.2f}% / {ba['far_pct']:.2f}%",
        ])
    t36_rows.append([
        "SpatialPairwiseVerifier Zero-Shot (MVTec → VisA, n=500)",
        "—", "—", "—",
        f"{zs_v['auroc']:.4f} / {zs_v['accuracy_pct']:.2f}% / {zs_v['macro_f1']:.4f}",
        f"{zs_v['recall_pct']:.2f}% / {zs_v['far_pct']:.2f}%",
    ])
    t36_rows.append([
        "SpatialPairwiseVerifier Zero-Shot (MVTec+VisA → MPDD, n=333)",
        "—", "—", "—",
        f"{zs_m['auroc']:.4f} / {zs_m['accuracy_pct']:.2f}% / {zs_m['macro_f1']:.4f}",
        f"{zs_m['recall_pct']:.2f}% / {zs_m['far_pct']:.2f}%",
    ])
    new_t09 = build_styled_table(
        doc, t36_headers, t36_rows,
        col_widths_in=[1.85, 0.95, 0.95, 0.95, 1.25, 0.90],
        bold_rows={4, 5, 6},
    )
    old_t09._tbl.addnext(new_t09._tbl)
    old_t09._tbl.getparent().remove(old_t09._tbl)

    # 4. Update Table 3.11 (Reproducibility Map, T14) to include 3-dataset script & report
    t14 = doc.tables[14]
    updated_t14 = False
    for r in t14.rows:
        if "Pillar 1" in r.cells[0].text:
            r.cells[0].text = "Pillar 1 3-Dataset Public Benchmark (MVTec AD + VisA + MPDD; Table 3.6, Fig. 3.7)"
            r.cells[1].text = "training/run_pillar1_3datasets_benchmark.py;\ntraining/run_pillar1_public_benchmark.py"
            r.cells[2].text = "evidence/public_benchmark_pillar1_3datasets_report.json;\nmodels/spatial_pairwise_verifier_v14_public3.pt"
            updated_t14 = True
            break
    assert updated_t14, "Could not locate Pillar 1 row in Table 3.11!"

    # 5. Clean any remaining "identical-instance" phrasing across Chapter 3
    ch3_s = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip().startswith("CHAPTER 3"))
    ch4_s = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip().startswith("CHAPTER 4"))
    for i in range(ch3_s, ch4_s):
        if "identical-instance" in doc.paragraphs[i].text:
            doc.paragraphs[i].text = doc.paragraphs[i].text.replace(
                "identical-instance", "standardized rigid-object (cross-instance reference pairing)"
            )

    # 6. Append IEEE Reference [9] MPDD right after [8]
    ref8_idx = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip().startswith("[8]"))
    ref9_text = (
        "[9] S. Jezek, M. Jonak, R. Burget, P. Dvorak, and M. Skotak, “Deep learning-based defect detection "
        "of metal parts: evaluating current methods in complex conditions,” 13th International Congress on "
        "Ultra Modern Telecommunications and Control Systems and Workshops (ICUMT), 2021, pp. 66–71. "
        "https://doi.org/10.1109/ICUMT54235.2021.9631567"
    )
    if ref8_idx + 1 < len(doc.paragraphs):
        p9 = doc.paragraphs[ref8_idx + 1].insert_paragraph_before("")
    else:
        p9 = doc.add_paragraph("")
    p9.paragraph_format.space_before = Pt(2)
    p9.paragraph_format.space_after = Pt(4)
    p9.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r9 = p9.add_run(ref9_text)
    r9.font.name = "Times New Roman"
    r9.font.size = Pt(11)

    doc.save(str(V7_PATH))
    print(f"[SUCCESS] Saved {V7_PATH} ({V7_PATH.stat().st_size / 1e6:.2f} MB)")

    # Verification
    vdoc = docx.Document(str(V7_PATH))
    h_fig = hashlib.sha256(FIG_OUT.read_bytes()).hexdigest()[:12]
    media_hs = {hashlib.sha256(rel.target_part.blob).hexdigest()[:12] for rel in vdoc.part.rels.values() if "image" in rel.reltype}
    id_hits = [i for i in range(ch3_s, ch4_s) if "identical-instance" in vdoc.paragraphs[i].text.lower()]
    print(f"[VERIFY] Figure 3.7 SHA-256 in v7: {h_fig in media_hs} | identical-instance hits in Ch3: {len(id_hits)}")


if __name__ == "__main__":
    main()
