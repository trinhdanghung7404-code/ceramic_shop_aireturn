"""
Build standardized PTIT Chapter 3 Word document:
    docs/Chuong_3_Mo_hinh_de_xuat.docx

Formatting follows .thesis/profile.json (PTIT community profile):
- Paper: A4 (21.0 x 29.7 cm)
- Margins: top 2.5 cm, bottom 3.0 cm, left 3.0 cm, right 2.0 cm
- w:docDefaults and Normal style: Times New Roman 13 pt, line spacing 1.3, 6 pt after, 1.0 cm first-line indent
- Proper Word Heading 1 / Heading 2 / Heading 3 styles for automatic Table of Contents (TOC)
- Table captions above tables; figure captions below figures
- Vietnamese decimal comma (e.g., 0,9595; 97,34%)
- Impersonal academic prose, calibrated language without hype/absolute claims

Rebuild command:
    python docs/figures/src/build_chuong_3_docx.py
"""

import os
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
GEN_DIR = os.path.join(BASE_DIR, "docs", "figures", "generated")
FIG_DIR = os.path.join(BASE_DIR, "docs", "figures")
OUT_DOCX = os.path.join(BASE_DIR, "docs", "Chuong_3_Mo_hinh_de_xuat.docx")


def set_run_font(run, size_pt=13, bold=False, italic=False, color=None):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def set_doc_defaults(doc):
    """Align word/styles.xml w:docDefaults with PTIT 13 pt Times New Roman."""
    styles_el = doc.styles._element
    doc_defaults = styles_el.find(qn("w:docDefaults"))
    if doc_defaults is None:
        doc_defaults = OxmlElement("w:docDefaults")
        styles_el.insert(0, doc_defaults)
    rpr_default = doc_defaults.find(qn("w:rPrDefault"))
    if rpr_default is None:
        rpr_default = OxmlElement("w:rPrDefault")
        doc_defaults.append(rpr_default)
    rpr = rpr_default.find(qn("w:rPr"))
    if rpr is None:
        rpr = OxmlElement("w:rPr")
        rpr_default.append(rpr)
    for tag in ("w:rFonts", "w:sz", "w:szCs"):
        old = rpr.find(qn(tag))
        if old is not None:
            rpr.remove(old)
    rfonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), "Times New Roman")
    rpr.append(rfonts)
    for tag in ("w:sz", "w:szCs"):
        sz = OxmlElement(tag)
        sz.set(qn("w:val"), "26")  # 13 pt = 26 half-points
        rpr.append(sz)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run()
    set_run_font(r, size_pt=12)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r._r.append(fld_begin)
    r._r.append(instr)
    r._r.append(fld_end)


def configure_heading_style(style, size_pt, bold=True, italic=False, align=WD_ALIGN_PARAGRAPH.LEFT, space_before=12, space_after=6):
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    pf = style.paragraph_format
    pf.alignment = align
    pf.line_spacing = 1.3
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = True
    pf.first_line_indent = Cm(0)


def setup_document():
    doc = Document()
    set_doc_defaults(doc)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(3.0)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.0)
    add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(13)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.space_before = Pt(0)

    configure_heading_style(doc.styles["Heading 1"], 16, bold=True, italic=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=6, space_after=14)
    configure_heading_style(doc.styles["Heading 2"], 14, bold=True, italic=False, align=WD_ALIGN_PARAGRAPH.LEFT, space_before=12, space_after=6)
    configure_heading_style(doc.styles["Heading 3"], 13, bold=True, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_before=8, space_after=4)
    return doc


def add_chapter_title(doc, text):
    p = doc.add_paragraph(style="Heading 1")
    r = p.add_run(text)
    set_run_font(r, size_pt=16, bold=True)


def add_h1(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(text)
    set_run_font(r, size_pt=14, bold=True)


def add_h2(doc, text):
    p = doc.add_paragraph(style="Heading 3")
    r = p.add_run(text)
    set_run_font(r, size_pt=13, bold=True, italic=True)


def add_body(doc, text, indent=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.0)
    r = p.add_run(text)
    set_run_font(r, size_pt=13)
    return p


def add_bullet(doc, lead_bold, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Cm(1.0)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    r0 = p.add_run("- ")
    set_run_font(r0, size_pt=13)
    if lead_bold:
        r1 = p.add_run(lead_bold)
        set_run_font(r1, size_pt=13, bold=True)
    r2 = p.add_run(text)
    set_run_font(r2, size_pt=13)
    return p


def add_equation(doc, eq_text, eq_num):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Cm(13.8)
    tbl.columns[1].width = Cm(2.2)
    for row in tbl.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            borders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                '<w:top w:val="none"/><w:left w:val="none"/>'
                '<w:bottom w:val="none"/><w:right w:val="none"/>'
                "</w:tcBorders>"
            )
            tcPr.append(borders)
    p0 = tbl.cell(0, 0).paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(4)
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(eq_text)
    set_run_font(r0, size_pt=12.5, italic=True)

    p1 = tbl.cell(0, 1).paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(4)
    p1.paragraph_format.space_after = Pt(4)
    r1 = p1.add_run(f"({eq_num})")
    set_run_font(r1, size_pt=12.5)


def add_table(doc, caption, headers, rows, col_widths_cm=None):
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_before = Pt(8)
    pc.paragraph_format.space_after = Pt(4)
    pc.paragraph_format.keep_with_next = True
    rc = pc.add_run(caption)
    set_run_font(rc, size_pt=12, bold=True)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="666666"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="666666"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell._tc.get_or_add_tcPr().append(
            parse_xml(f'<w:shd {nsdecls("w")} w:fill="E8EEF5"/>')
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(htxt)
        set_run_font(r, size_pt=11, bold=True)

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or len(str(val)) > 22 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            set_run_font(r, size_pt=11, bold=(i == len(rows) - 1 and "hoàn chỉnh" in str(rdata[0]).lower()))

    ps = doc.add_paragraph()
    ps.paragraph_format.space_before = Pt(0)
    ps.paragraph_format.space_after = Pt(4)


def add_figure(doc, img_path, caption, width_cm=15.5):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(img_path, width=Cm(width_cm))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_before = Pt(0)
    pc.paragraph_format.space_after = Pt(8)
    rc = pc.add_run(caption)
    set_run_font(rc, size_pt=12, italic=True)


def build_chapter_3():
    doc = setup_document()

    add_chapter_title(doc, "CHƯƠNG 3: MÔ HÌNH ĐỀ XUẤT VÀ THỰC NGHIỆM MODULE ĐỔI TRẢ")

    add_body(
        doc,
        "Chương này trình bày phương pháp kỹ thuật và kết quả thực nghiệm của Module Đổi trả, là phân hệ kiểm định chất lượng bình gốm Bát Tràng tự động qua ảnh chụp điện thoại. Các mô tả kỹ thuật bám sát mã nguồn đang vận hành, còn các chỉ số định lượng được trích xuất trực tiếp từ tập đối chuẩn đa kịch bản và các phiên chụp thực tế."
    )

    # ── 3.1 ──────────────────────────────────────────────────────────────────
    add_h1(doc, "3.1. Phát biểu bài toán và Kiến trúc tổng thể 5 tầng")

    add_body(
        doc,
        "Trong thương mại điện tử đồ gốm thủ công, yêu cầu hoàn hàng cần xác minh liệu sản phẩm khách gửi trả còn nguyên vẹn hay đã phát sinh khuyết tật vật lý. Các dạng lỗi mục tiêu gồm vết nứt (crack), vết sứt mẻ (chip), vết ố bẩn (stain) và dị vật dạng dây hoặc ruy-băng (thread, ribbon)."
    )
    add_body(
        doc,
        "Bài toán đặt ra bốn thách thức kỹ thuật đồng thời. Thứ nhất, ảnh chụp cầm tay từ điện thoại thường bị lệch góc phối cảnh và biến thiên ánh sáng môi trường. Thứ hai, bề mặt men bóng phản xạ đèn tạo đốm lóa trắng dễ nhầm với vết mẻ. Thứ ba, họa tiết vẽ tay dày đặc trên bình Bát Tràng dễ làm bộ lọc cạnh thông thường phát sinh cảnh báo giả. Thứ tư, một khuyết tật nằm tại vùng giáp ranh giữa hai góc chụp liền kề dễ bị đếm lặp."
    )
    add_body(
        doc,
        "Để xử lý bốn thách thức này mà không cần huấn luyện lại mô hình cho từng mẫu bình mới, đồ án đề xuất kiến trúc đối chiếu vi sai dựa trên ảnh mẫu chuẩn (Reference-Guided Differential Inspection) gồm năm tầng nối tiếp. Tổng quan luồng dữ liệu từ bốn ảnh chụp điện thoại đến kết luận cấp phiên được minh họa trong Hình 3.1."
    )

    add_figure(
        doc,
        os.path.join(GEN_DIR, "hinh_3_1_kien_truc_5_tang.png"),
        "Hình 3.1: Kiến trúc tổng thể 5 tầng của Module Đổi trả từ ảnh chụp di động đến kết luận phiên.",
        width_cm=15.5,
    )

    add_body(
        doc,
        "Kiến trúc ở Hình 3.1 phân tách rõ bốn nhóm chức năng: chuẩn hóa đầu vào (Tầng 1 và Tầng 2), đề xuất và xác thực ngữ nghĩa cục bộ (Tầng 3), hoàn thiện hình học vùng lỗi kèm bảo vệ biên tách nền (Tầng 4), và hợp nhất đa góc 3D (Tầng 5). Từng tầng thực hiện nhiệm vụ cụ thể như sau:"
    )
    add_bullet(doc, "Tầng 1 (Tiền xử lý và tách nền): ", "Tách thân bình khỏi nền bằng mô hình u2netp trong thư viện rembg [MISSING: trích dẫn nguồn chính thức của mô hình U2-Net/u2netp và thư viện rembg]. Hệ thống kiểm tra tỷ lệ vùng khuyết biên và căn giữa thân bình vào khung vuông 1024×1024 điểm ảnh.")
    add_bullet(doc, "Tầng 2 (Chuẩn hóa ánh sáng, căn chỉnh hình học hai tầng và lọc lóa): ", "Cân bằng độ sáng và màu đèn bằng Log-Retinex trong không gian CIE L*a*b*, căn chỉnh toàn cục bằng SIFT kết hợp RANSAC, tinh chỉnh phi tuyến bằng dòng quang Farneback và tách mặt nạ lóa sáng vật lý.")
    add_bullet(doc, "Tầng 3 (Đề xuất 7 luồng và kiểm chứng DINOv2): ", "Kết hợp bảy luồng phát hiện ứng viên chuyên biệt, lọc sai lệch góc chụp bằng Cổng kiểm chứng không gian song ánh hai chế độ trên đặc trưng DINOv2 ViT-S/14 [MISSING: trích dẫn bài báo gốc DINOv2 (Oquab et al.)] và phân loại bốn nhóm lỗi bằng mạng phân loại CD-MLP.")
    add_bullet(doc, "Tầng 4 (Hoàn thiện vùng lỗi, chặn viền bóng và khôi phục trên SE(2)): ", "Nối liền các vùng lỗi bị đứt đoạn qua ba trụ cột Pillar 1A, Pillar 2B và Pillar 1B, đồng thời áp dụng Cổng lọc viền bóng silhouette nhằm chặn cảnh báo giả sát mép tách nền.")
    add_bullet(doc, "Tầng 5 (Khử trùng lặp đa góc 3D và tổng hợp phiên): ", "Hợp nhất các phát hiện trùng lặp ở vùng giao thoa giữa các cặp góc liền kề trên hệ tọa độ chuẩn hóa, đánh giá mức độ hư hại và xuất ảnh kiểm định ba khung hình.")

    # ── 3.2 ──────────────────────────────────────────────────────────────────
    add_h1(doc, "3.2. Đăng ký mẫu chuẩn và Quy trình tiền xử lý")

    add_h2(doc, "3.2.1. Tạo Hồ sơ vân tay chuẩn (.pt) không cần huấn luyện lại")
    add_body(
        doc,
        "Mỗi mẫu bình gốm mới chỉ cần bốn ảnh chuẩn chụp ở bốn góc trực giao (mặt trước, mặt sau, mặt trái, mặt phải) trong điều kiện ánh sáng ổn định. Hệ thống tách nền, căn giữa về kích thước chuẩn 1024×1024 điểm ảnh và lưu thành Hồ sơ vân tay chuẩn (.pt) gồm ảnh chuẩn đã tiền xử lý cùng bản đồ đặc trưng DINOv2. Cách lưu tách biệt theo từng mã sản phẩm và góc chụp cho phép bổ sung mẫu bình mới mà không cần huấn luyện lại mạng phân loại CD-MLP."
    )

    add_h2(doc, "3.2.2. Tiền xử lý ảnh di động và kiểm tra khuyết biên")
    add_body(
        doc,
        "Khi khách hàng chụp ảnh hoàn trả bằng điện thoại, bước tiền xử lý chạy mô hình u2netp trên ONNX Runtime để trích đường bao silhouette của thân bình. Các phép toán hình thái học loại bỏ nhiễu nền nhỏ và đặt vật thể vào tâm khung vuông 1024×1024 với tỷ lệ chiều cao đồng nhất. Nếu thân bình bị cắt cụt chạm sát mép khung hình vượt ngưỡng cho phép, hệ thống đánh dấu yêu cầu chụp lại trước khi chuyển sang tầng đối chiếu."
    )

    # ── 3.3 ──────────────────────────────────────────────────────────────────
    add_h1(doc, "3.3. Thiết kế bộ dữ liệu đối chuẩn đa kịch bản")

    add_body(
        doc,
        "Để đánh giá khả năng chịu đựng trước các điều kiện chụp thực tế, đồ án xây dựng bộ dữ liệu đối chuẩn từ 20 mã bình gốm Bát Tràng (từ B1 đến B20) gồm bốn góc chuẩn mỗi bình và tạo năm kịch bản thử thách (D1 đến D5). Quy mô và đặc trưng từng kịch bản được tóm tắt trong Bảng 3.1."
    )

    add_table(
        doc,
        "Bảng 3.1: Đặc trưng năm kịch bản trong bộ dữ liệu đối chuẩn đa điều kiện (D1–D5).",
        ["Kịch bản", "Điều kiện thử nghiệm", "Mục đích đánh giá", "Số mẫu cấp patch / End-to-End"],
        [
            ["D1 (Chuẩn)", "Ánh sáng ổn định, góc chụp chính diện", "Đo hiệu năng nền và độ phủ khung bao (Box-IoU)", "912 / 57 ảnh"],
            ["D2 (Lóa sáng)", "Đốm phản xạ đèn trên men bóng, bão hòa kênh sáng", "Đo tỷ lệ báo động giả (FAR) trước lóa sáng", "912 / 57 ảnh"],
            ["D3 (Ánh sáng yếu/lệch)", "Thay đổi độ sáng mạnh và lệch cân bằng trắng", "Đo tính ổn định của bước chuẩn hóa Log-Retinex", "912 / 57 ảnh"],
            ["D4 (Nghiêng góc)", "Lệch phối cảnh, xoay nhẹ và co giãn tỷ lệ khung bình", "Đo khả năng chịu lệch hình học của căn chỉnh 2 tầng", "912 / 135 ảnh"],
            ["D5 (Hoa văn dày)", "Họa tiết lam vẽ tay phức tạp trên thân bình", "Đo khả năng tách bạch nét cọ nghệ nhân với vết nứt", "912 / đánh giá ở cấp patch"],
        ],
        col_widths_cm=[2.8, 4.7, 4.9, 3.6],
    )

    add_body(
        doc,
        "Hình 3.2 minh họa các mẫu thuộc bộ kịch bản đối chuẩn D1–D5, cho thấy mức độ biến thiên ánh sáng, lóa men và lệch phối cảnh mà hệ thống phải xử lý."
    )
    add_figure(
        doc,
        os.path.join(FIG_DIR, "benchmark_scenarios_showcase.png"),
        "Hình 3.2: Minh họa các kịch bản thử thách trong bộ dữ liệu đối chuẩn đa điều kiện (D1–D5).",
        width_cm=15.5,
    )
    add_body(
        doc,
        "Từ Hình 3.2 có thể thấy các kịch bản D2 (lóa men) và D4 (nghiêng góc) tạo ra sai khác cường độ điểm ảnh lớn hơn nhiều so với một vết nứt mảnh thực tế. Vì vậy, phép trừ ảnh trực tiếp theo cường độ màu dễ phát sinh cảnh báo giả nếu thiếu khâu chuẩn hóa ánh sáng và căn chỉnh hình học."
    )

    # ── 3.4 ──────────────────────────────────────────────────────────────────
    add_h1(doc, "3.4. Chuẩn hóa ánh sáng, Căn chỉnh hình học 2 tầng và Lọc lóa")

    add_body(
        doc,
        "Để đưa ảnh hoàn trả và ảnh mẫu chuẩn về cùng hệ quy chiếu không gian và quang học, Tầng 2 thực hiện quy trình ba bước liên tiếp như trình bày trong Hình 3.3."
    )
    add_figure(
        doc,
        os.path.join(GEN_DIR, "hinh_3_2_can_chinh_2_tang.png"),
        "Hình 3.3: Quy trình chuẩn hóa ánh sáng, căn chỉnh hình học 2 tầng và lọc lóa sáng tại Tầng 2.",
        width_cm=15.0,
    )

    add_body(
        doc,
        "Ba bước trong Hình 3.3 phối hợp nhằm giảm sai lệch do góc chụp cầm tay và nguồn sáng khác biệt:"
    )
    add_bullet(doc, "Căn chỉnh toàn cục bằng SIFT và RANSAC phân cấp: ", "Trích xuất điểm đặc trưng bất biến tỷ lệ SIFT [MISSING: trích dẫn bài báo gốc SIFT (Lowe, 2004)] trên cặp ảnh và ước lượng ma trận biến đổi bằng RANSAC để khử dịch chuyển, xoay và co giãn toàn cục. Với mẫu bình trơn ít hoa văn không đủ điểm ghép tin cậy, hệ thống chuyển sang nhánh dự phòng căn chỉnh theo đường bao silhouette.")
    add_bullet(doc, "Tinh chỉnh cục bộ bằng dòng quang Farneback: ", "Trên thân bình hình trụ cong, phép biến đổi phẳng toàn cục vẫn để lại độ lệch dư vài điểm ảnh tại vùng rìa cong. Dòng quang dày đặc Farneback [MISSING: trích dẫn bài báo Farneback (2003)] ước lượng trường dịch chuyển phi tuyến trên lưới 512×512 nhằm ép khớp từng nét họa tiết ở mức cục bộ.")
    add_bullet(doc, "Chuẩn hóa ánh sáng Log-Retinex và lọc lóa vật lý: ", "Ảnh được chuyển sang không gian màu CIE L*a*b* để tách thành phần phản xạ khỏi trường chiếu sáng biến thiên chậm. Đồng thời, bộ lọc lóa sáng xác định các vùng sáng bão hòa không kèm rãnh tối và có độ lệch sắc độ thấp để loại khỏi tập ứng viên khuyết tật.")

    # ── 3.5 ──────────────────────────────────────────────────────────────────
    add_h1(doc, "3.5. Đề xuất 7 luồng, Cổng kiểm chứng không gian song ánh và CD-MLP")

    add_body(
        doc,
        "Một bộ lọc đơn lẻ khó phát hiện đồng thời vết nứt tóc mảnh, vết mẻ biên, vết ố loang màu và dải ruy-băng nổi bật. Vì vậy, Tầng 3 tổ chức bảy luồng đề xuất ứng viên chạy song song, sau đó hợp nhất qua Cổng kiểm chứng không gian song ánh và mạng phân loại CD-MLP như trong Hình 3.4."
    )
    add_figure(
        doc,
        os.path.join(GEN_DIR, "hinh_3_3_de_xuat_6_luong_va_kiem_chung.png"),
        "Hình 3.4: Bảy luồng đề xuất ứng viên tại Tầng 3 kết hợp Cổng kiểm chứng không gian song ánh và mạng phân loại CD-MLP.",
        width_cm=15.5,
    )

    add_body(
        doc,
        "Vai trò cụ thể của từng luồng đề xuất trong Hình 3.4 được đối chiếu trực tiếp từ mã nguồn và tổng hợp trong Bảng 3.2 (ngoài ra còn luồng thứ tám thuộc Pillar 2B chạy tại Tầng 4 được trình bày ở Mục 3.6.2)."
    )

    add_table(
        doc,
        "Bảng 3.2: Tổng hợp bảy luồng đề xuất vùng nghi ngờ khuyết tật tại Tầng 3.",
        ["Luồng", "Định danh trong mã nguồn", "Tín hiệu đầu vào chính", "Nhóm lỗi mục tiêu"],
        [
            ["Luồng 1", "STREAM_CHROMATIC_S1", "Độ lệch sắc độ nổi bật trên không gian màu đối chiếu", "Ruy-băng màu, băng dính nổi bật"],
            ["Luồng 2", "STREAM_SIFT_DIFF", "Vi sai cường độ và sắc độ sau căn chỉnh hai tầng", "Vết nứt rõ, vết ố bẩn trên thân bình"],
            ["Luồng 3", "STREAM_BOUNDARY_CHIP", "Độ khuyết lõm giữa đường bao silhouette ảnh khách và ảnh mẫu", "Vết sứt mẻ tại vành miệng và chân đế"],
            ["Luồng 4", "STREAM_GLAZE_CRATER", "Độ tương phản vùng lõm và lộ cốt gốm trên bề mặt men", "Vết sứt mẻ nội bộ trên thân bình"],
            ["Luồng 5", "STREAM_GLAZE_HAIRLINE", "Phản hồi rãnh tối mảnh có hướng trên nền men bóng", "Vết nứt tóc mảnh có độ tương phản thấp"],
            ["Luồng 6", "STREAM_DUALSCALE_SALIENT", "Vùng sai khác nổi bật ở hai tỷ lệ không gian kết hợp kiểm chứng cục bộ", "Vết ố bẩn và khuyết tật kích thước vừa đến lớn"],
            ["Luồng 7", "STREAM_V10_DINOV2_PAIRWISE", "Chênh lệch đặc trưng vi sai DINOv2 song ánh trên lưới 16×16", "Vết nứt và vết mẻ nằm trên nền hoa văn dày"],
        ],
        col_widths_cm=[1.7, 4.6, 5.4, 4.3],
    )

    add_body(
        doc,
        "Sau khi bảy luồng sinh ứng viên, hai mô-đun học sâu nhẹ vận hành trên cùng backbone đóng băng DINOv2 ViT-S/14 (chiều đặc trưng 384) thực hiện bước lọc và phân loại:"
    )
    add_bullet(doc, "Cổng kiểm chứng không gian song ánh hai chế độ (SpatialPairwiseVerifier Dual-Regime): ", "Cắt cặp vùng ảnh tương ứng (224×224) quanh ứng viên từ ảnh hoàn trả và ảnh chuẩn đã căn chỉnh, trích xuất lưới đặc trưng 16×16 từ DINOv2 và đánh giá tương đồng đối ứng hai chiều có bù dịch cục bộ. Mô-đun sử dụng hai ngưỡng riêng cho chế độ ảnh phòng chụp chuẩn (Studio) và chế độ ảnh di động thực tế (Phone).")
    add_bullet(doc, "Mạng phân loại CD-MLP: ", "Nhận vector đặc trưng vi sai 384 chiều giữa ảnh hoàn trả và ảnh chuẩn, đi qua kiến trúc đa tầng gồm 53.860 tham số học để phân loại bốn nhóm khuyết tật cơ bản. Bảng 3.3 tổng hợp thông số kích thước tệp trọng số đo trực tiếp trên đĩa của bốn thành phần mạng nơ-ron trong hệ thống.")

    add_table(
        doc,
        "Bảng 3.3: Thông số kỹ thuật các thành phần mạng nơ-ron sử dụng trong Module Đổi trả.",
        ["Thành phần", "Kiến trúc", "Trạng thái trọng số", "Kích thước tệp / Tham số", "Vai trò"],
        [
            ["Tách nền", "u2netp (ONNX)", "Đóng băng", "4,36 MB", "Tạo đường bao silhouette tại Tầng 1"],
            ["Trích đặc trưng", "DINOv2 ViT-S/14", "Đóng băng", "84,19 MB (384 chiều)", "Đặc trưng cục bộ và đối chiếu song ánh"],
            ["Kiểm chứng cặp", "SpatialPairwiseVerifier", "Huấn luyện riêng", "0,47 MB", "Lọc sai lệch phối cảnh hai chế độ tại Tầng 3"],
            ["Mạng phân loại CD-MLP", "CD-MLP Bottleneck", "Huấn luyện riêng", "0,21 MB (53.860 tham số)", "Phân loại 4 nhóm khuyết tật gốm sứ"],
        ],
        col_widths_cm=[2.8, 3.2, 2.4, 3.5, 4.1],
    )

    add_body(
        doc,
        "Số liệu ở Bảng 3.3 cho thấy tổng dung lượng trọng số của cả bốn mô hình là khoảng 89,23 MB, trong đó hai mô-đun huấn luyện riêng cho bài toán gốm sứ chỉ chiếm 0,68 MB. Quy mô gọn nhẹ này giúp hệ thống nạp nhanh trên RAM 16 GB mà không đòi hỏi GPU chuyên dụng."
    )

    # ── 3.6 ──────────────────────────────────────────────────────────────────
    add_h1(doc, "3.6. Hoàn thiện vùng lỗi trên không gian SE(2), Chặn viền bóng và Khử trùng lặp 3D")

    add_h2(doc, "3.6.1. Pillar 1A: Lan truyền sắc độ trắc địa cho dị vật màu")
    add_body(
        doc,
        "Các dải ruy-băng hoặc băng dính màu vắt qua nền hoa văn thường bị đứt thành nhiều đoạn ngắn tại Tầng 3. Pillar 1A dùng thuật toán lan truyền sắc độ trắc địa từ mầm màu ban đầu để nối liền phần thân dải bị che khuất. Cơ chế bảo vệ gồm hai quy tắc: giới hạn khoảng cách tràn ra ngoài đường bao silhouette nhằm tránh nhảy sang vật thể nền còn sót sau tách nền, và kiểm tra độ đặc hình học (solidity) để giữ đúng nhãn ribbon cho các dải uốn vòm qua đỉnh bình."
    )

    add_h2(doc, "3.6.2. Pillar 2B, Cổng lọc viền bóng silhouette và Pillar 1B trên SE(2)")
    add_body(
        doc,
        "Với sợi dây tối màu hoặc vết nứt dài đi xuyên qua vùng hoa văn dày, tín hiệu sắc độ rất yếu trong khi cấu trúc hình học nổi bật là một rãnh tối mảnh có hướng tiếp tuyến liên tục. Hệ thống biểu diễn vùng quan tâm trên không gian vị trí và hướng SE(2) = R² × S¹ bằng bộ lọc Hessian đa thang độ ở độ phân giải giảm một nửa và dùng chung bộ nhớ đệm cho hai trụ cột liên tiếp. Chuỗi xử lý tại Tầng 4 được thể hiện trong Hình 3.5."
    )

    add_figure(
        doc,
        os.path.join(GEN_DIR, "hinh_3_4_hoan_thien_se2_va_chan_vien.png"),
        "Hình 3.5: Chuỗi xử lý Tầng 4 gồm hợp nhất mảnh, Pillar 1A, Pillar 2B, Cổng lọc viền bóng silhouette và Pillar 1B.",
        width_cm=15.5,
    )

    add_body(
        doc,
        "Ba cơ chế cốt lõi của nhánh hình học SE(2) trong Hình 3.5 vận hành theo trình tự sau:"
    )
    add_bullet(doc, "Pillar 2B (Gieo mầm tuyến tính toàn cục không cần mầm ban đầu — STREAM_SE2_ELASTICA_GLOBAL): ", "Chỉ kích hoạt khi ảnh căn chỉnh SIFT đạt độ tin cậy và chỉ quét tại vùng chưa có mầm từ Tầng 3. Các điểm gờ tối được kiểm chứng kép ở tọa độ gốc và tọa độ đã bù dịch tương quan cục bộ (NCC) để loại nét hoa văn lệch nhẹ. Sau đó, tiêu chí độ thẳng và tổng góc quay có dấu tách bạch sợi dây hoặc vết nứt kéo dài khỏi đường cong cánh hoa khép kín.")
    add_bullet(doc, "Cổng lọc viền bóng silhouette (Silhouette-Rim Halo Invariant Gate): ", "Trong điều kiện chụp di động, bước tách nền u2netp có thể giữ lại một dải bóng mờ vô sắc ôm sát mép ngoài thân bình. Để ngăn Pillar 1B nối dài dải bóng này thành vết nứt giả, hệ thống đặt hai điểm chốt bất biến. Trước Pillar 1B, bộ lọc loại bỏ ứng viên nứt hoặc dây kéo dài có sắc độ thấp, nằm trong lớp vỏ sát mép ngoài đường bao silhouette và có tiếp tuyến trục tâm gần song song với đường bao silhouette. Ngay trong vòng lặp theo dấu của Pillar 1B, các bước tiến và bước nhảy nằm sát mép ngoài có phương chuyển động song song với tiếp tuyến đường bao silhouette cũng bị từ chối.")
    add_bullet(doc, "Pillar 1B (Đường cong Elastica hai tầng hoàn thiện chiều dài lỗi): ", "Từ các mầm tuyến tính đã qua cổng lọc, thuật toán dò mượt theo hướng tiếp tuyến về hai phía qua vùng hoa văn che khuất. Độ tin cậy được đánh giá theo giá trị trung vị dọc quỹ đạo, đồng thời xóa các điểm nhiễu nằm ngoài đường bao kết quả trên bản đồ nhiệt.")

    add_body(
        doc,
        "Nhằm tránh tình trạng khung bao hình chữ nhật của một vết lỗi nằm chéo che phủ và loại nhầm vết lỗi độc lập khác ở góc trống, hệ thống hợp nhất mảnh và khử trùng lặp chéo lớp theo khoảng cách Euclid giữa tập điểm đường bao thực (contour) và độ chồng lấn mặt nạ điểm ảnh thực. Bảng 3.4 đối chiếu ba trụ cột hoàn thiện vùng lỗi tại Tầng 4."
    )

    add_table(
        doc,
        "Bảng 3.4: Đối chiếu ba trụ cột hoàn thiện vùng lỗi và cơ chế bảo vệ tại Tầng 4.",
        ["Trụ cột", "Bài toán xử lý", "Yêu cầu mầm", "Cơ chế chống báo động giả chính", "Giới hạn phạm vi"],
        [
            ["Pillar 1A (Chromatic Geodesic)", "Nối liền dải ruy-băng, băng dính màu đứt đoạn", "Cần mầm màu từ Luồng 1", "Chặn tràn ngoài đường bao silhouette; kiểm tra solidity cho dải vòm", "Tập trung nhóm màu đỏ, xanh dương; chưa bao phủ xanh lá/vàng thuần"],
            ["Pillar 2B (Global SE(2) Seeding)", "Bắt dây tối màu hoặc vết nứt dài trên nền hoa văn dày", "Không cần mầm ban đầu", "Kiểm chứng kép bù dịch NCC; lọc độ thẳng và tổng góc quay", "Chỉ kích hoạt với lỗi tuyến tính dài khi SIFT đạt tin cậy"],
            ["Pillar 1B (SE(2) Elastica + Cổng lọc viền bóng silhouette)", "Nối liền toàn chiều dài vết nứt hoặc sợi dây từ mầm cục bộ", "Cần mầm từ Tầng 3 hoặc Pillar 2B", "Độ tin cậy trung vị dọc quỹ đạo; Cổng lọc viền bóng silhouette 2 điểm chốt", "Phụ thuộc độ tương phản rãnh tối cục bộ dọc hướng tiếp tuyến"],
        ],
        col_widths_cm=[2.8, 3.3, 2.2, 4.1, 3.6],
    )

    add_body(
        doc,
        "Bảng 3.4 cho thấy ba trụ cột bổ trợ nhau theo đặc trưng vật lý của lỗi (sắc độ nổi bật đối lập với rãnh tối có hướng) và đều đi kèm ràng buộc hình học riêng nhằm kiểm soát cảnh báo giả tại vùng biên tách nền."
    )

    add_h2(doc, "3.6.3. Thuật toán Khử trùng lặp đa góc 3D")
    add_body(
        doc,
        "Khi bình gốm xoay qua bốn góc trực giao (0°, 90°, 180°, 270°), một khuyết tật nằm tại vùng giáp ranh hai mặt liền kề sẽ xuất hiện trên cả hai ảnh. Để tránh đếm lặp, Tầng 5 chuẩn hóa tọa độ tâm (x_c, y_c) và chiều cao h của từng khuyết tật theo khung bao thân bình (x_vase, y_vase, W_vase, H_vase) theo công thức (3.1):"
    )
    add_equation(doc, "x_norm = (x_c − x_vase) / W_vase ;    y_norm = (y_c − y_vase) / H_vase ;    h_norm = h / H_vase", "3.1")

    add_body(
        doc,
        "Xét từng cặp khuyết tật (A, B) thuộc hai góc nhìn liền kề vô hướng (trước–trái, trái–sau, sau–phải, phải–trước), cặp này chỉ được xét hợp nhất khi thỏa mãn đồng thời ba ràng buộc. Thứ nhất, hai vết nằm ở hai mép giáp ranh đối xứng (một vết có x_norm ≥ 0,70 và vết kia có x_norm ≤ 0,30 hoặc ngược lại). Thứ hai, chênh lệch cao độ chuẩn hóa thỏa |Δy_norm| ≤ 0,05. Thứ ba, hai phát hiện có cùng nhãn hoặc thuộc cặp tuyến tính tương thích {crack, thread}. Khi vượt qua ba ràng buộc này, hệ thống tính hàm chi phí tổng hợp Composite Cost theo công thức (3.2):"
    )
    add_equation(doc, "C(A, B) = 0,40 · D_pos + 0,35 · D_size + 0,25 · D_shape ≤ 0,38", "3.2")

    add_body(
        doc,
        "Trong công thức (3.2), D_pos = min(1; |Δy_norm| / 0,05) đo độ lệch cao độ, D_size = |S_A − S_B| / max(S_A, S_B) đo chênh lệch diện tích vùng lỗi, và D_shape = |asp_A − asp_B| / max(asp_A, asp_B) đo chênh lệch tỷ lệ hình dáng khung bao. Nếu C(A, B) ≤ 0,38, hai phát hiện được gộp thành một khuyết tật 3D độc lập trên báo cáo phiên. Hình 3.6 minh họa kết quả Khử trùng lặp đa góc 3D thực tế trên cặp góc liền kề."
    )
    add_figure(
        doc,
        os.path.join(FIG_DIR, "cross_view_dedup_proof.png"),
        "Hình 3.6: Minh họa thực tế thuật toán Khử trùng lặp đa góc 3D trên hai góc nhìn liền kề.",
        width_cm=15.0,
    )
    add_body(
        doc,
        "Kết quả ở Hình 3.6 cho thấy một khuyết tật xuất hiện ở mép phải mặt trước và mép trái mặt kề có cao độ chuẩn hóa tương đồng được gộp đúng về một lỗi vật lý, tránh phóng đại số lỗi khi tổng hợp phán quyết hoàn hàng."
    )

    # ── 3.7 ──────────────────────────────────────────────────────────────────
    add_h1(doc, "3.7. Thực nghiệm, Đối chuẩn mô hình và Đánh giá kết quả")

    add_h2(doc, "3.7.1. Môi trường thực nghiệm và điều kiện đo")
    add_body(
        doc,
        "Các phép đo định lượng trong mục này được thực hiện trên máy tính cá nhân sử dụng CPU đa nhân (không GPU), RAM 16 GB, môi trường Python với PyTorch CPU, OpenCV và ONNX Runtime. Về quy trình đo, các kịch bản kiểm định tự động trên tập 306 ảnh D1–D4, 9 phiên chụp di động thực tế và phép đo phân bổ thời gian CPU được chạy một lượt đầy đủ trên phiên bản mã nguồn hiện tại với sự hỗ trợ thực thi lệnh tự động. Sinh viên chịu trách nhiệm chạy lại độc lập để xác nhận số liệu trước khi chốt bản nộp cuối. Phạm vi mẫu thử hiện giới hạn trong 20 mã bình chuẩn và các phiên chụp thực tế thu thập trong khuôn khổ đồ án."
    )

    add_h2(doc, "3.7.2. Cấp độ 1: Đối chuẩn năm mô hình phân loại đơn lẻ (M1–M5)")
    add_body(
        doc,
        "Để làm rõ lý do lựa chọn nền tảng DINOv2 kết hợp Cổng kiểm chứng không gian song ánh (SpatialPairwiseVerifier), đồ án đối chuẩn năm phương pháp đại diện ở cấp độ phân loại vùng ảnh trên bộ kịch bản D1–D5 (912 mẫu mỗi kịch bản, tổng 4.560 mẫu). Cả năm mô hình đều chạy thuần theo kiến trúc cốt lõi, không gắn thêm bộ lọc lóa thủ công nhằm giữ điều kiện so sánh công bằng. Kết quả trích trực tiếp từ năm tệp JSON gốc được tổng hợp trong Bảng 3.5 và trực quan hóa qua Hình 3.7."
    )

    add_table(
        doc,
        "Bảng 3.5: Kết quả đối chuẩn năm mô hình phân loại đơn lẻ (M1–M5) trên bộ kịch bản D1–D5 (912 mẫu mỗi kịch bản).",
        ["Mã", "Mô hình", "Tham số học", "Acc D1 (%)", "Acc D2–D5 (%)", "Macro F1", "FAR D2 (%)", "Trọng số"],
        [
            ["M1", "Heuristic CIELAB (ngưỡng ΔE)", "0", "54,6", "40,1", "0,2956", "73,9", "0 KB"],
            ["M2", "ResNet-50 + Linear Head", "8.196", "75,0", "43,3", "0,4844", "91,4", "97,8 MB"],
            ["M3", "CLIP (ViT-B/16) + Linear Head", "2.052", "75,3", "36,7", "0,3715", "100,0", "340,0 MB"],
            ["M4", "DINOv2 Cosine (Zero-shot)", "0", "64,9", "51,3", "0,3921", "84,4", "84,2 MB"],
            ["M5", "DINOv2 + SpatialPairwiseVerifier", "59.908", "71,8", "70,5", "0,6831", "13,4", "84,7 MB"],
        ],
        col_widths_cm=[1.2, 4.3, 2.0, 1.7, 2.0, 1.6, 1.6, 1.6],
    )

    add_figure(
        doc,
        os.path.join(GEN_DIR, "hinh_3_5_doi_chuan_m1_m5.png"),
        "Hình 3.7: Biểu đồ so sánh Accuracy trên bốn kịch bản thử thách (D2–D5), Macro F1 (D1–D5) và tỷ lệ báo động giả dưới lóa sáng (FAR D2) giữa năm mô hình M1–M5.",
        width_cm=15.0,
    )

    add_body(
        doc,
        "Số liệu ở Bảng 3.5 và Hình 3.7 cho thấy sự khác biệt rõ rệt trên các kịch bản thử thách D2–D5. Bốn mô hình nền (M1–M4) đều suy giảm mạnh khi gặp lóa sáng và nghiêng góc (Accuracy D2–D5 chỉ từ 36,7% đến 51,3%; Macro F1 từ 0,2956 đến 0,4844; FAR D2 từ 73,9% đến 100,0%). Ngược lại, M5 sử dụng Cổng kiểm chứng không gian song ánh trên lưới 16×16 DINOv2 (59.908 tham số học) nâng Accuracy D2–D5 lên 70,5% (tăng 19,2 điểm phần trăm so với M4), đạt Macro F1 cao nhất là 0,6831 và giảm FAR D2 xuống 13,4% ngay cả khi chưa dùng bộ lọc lóa thủ công. Tuy vậy, độ chính xác ở cấp vùng ảnh chưa qua căn chỉnh hai tầng vẫn dừng ở 70,8% (riêng tập hoa văn dày D5 đạt 58,7%), tạo cơ sở trực tiếp để tích hợp vào kiến trúc năm tầng ở Cấp độ 2."
    )

    add_h2(doc, "3.7.3. Cấp độ 2: Đánh giá pipeline tích hợp trên tập 306 ảnh D1–D4")
    add_body(
        doc,
        "Ở cấp độ toàn pipeline (End-to-End), hệ thống được đánh giá trên 306 ảnh phân tầng gồm D1 (57 ảnh), D2 (57 ảnh), D3 (57 ảnh) và D4 nghiêng góc (135 ảnh). Bảng 3.6 và Hình 3.8 đối chiếu trực tiếp hai mốc có cùng hệ quy chiếu đo trên tập 306 ảnh: phiên bản nền trước khi bổ sung Pillar 2B và Cổng lọc viền bóng silhouette, và phiên bản hoàn chỉnh hiện tại. Các chỉ số cấp patch của M1–M5 ở Bảng 3.5 (trên D1–D5) khác đơn vị đánh giá nên không gộp chung cột với chỉ số cấp ảnh ở Bảng 3.6."
    )

    add_table(
        doc,
        "Bảng 3.6: Kết quả đánh giá End-to-End trên 306 ảnh phân tầng D1–D4 (trích từ dữ liệu đo gốc).",
        ["Cấu hình hệ thống", "D1–D3 Macro F1", "D4 Macro F1", "MeanMF1 (D1–D4)", "D1 MeanIoU (crack / stain / chip)", "D4 MeanIoU (crack / stain / chip)"],
        [
            ["Nền Dual-Regime (trước Pillar 2B và Cổng lọc viền bóng)", "0,9734", "0,9142", "0,9586", "Không lưu trong bản nền", "Không lưu trong bản nền"],
            ["Pipeline đề xuất hoàn chỉnh (+ Pillar 2B + Cổng lọc viền bóng)", "0,9734", "0,9176", "0,9595", "0,6492 (0,7416 / 0,6682 / 0,5380)", "0,4933 (0,5574 / 0,5721 / 0,3449)"],
        ],
        col_widths_cm=[4.2, 1.8, 1.8, 2.0, 3.1, 3.1],
    )

    add_figure(
        doc,
        os.path.join(GEN_DIR, "hinh_3_6_ablation_pipeline.png"),
        "Hình 3.8: Đối chiếu chỉ số Macro F1 giữa phiên bản nền và phiên bản hoàn chỉnh trên 306 ảnh D1–D4.",
        width_cm=15.0,
    )

    add_body(
        doc,
        "Các kết quả đo từ Bảng 3.6 và Hình 3.8 ghi nhận bốn điểm định lượng chính:"
    )
    add_bullet(doc, "Hiệu năng phân loại trên 306 ảnh D1–D4: ", "Ba tập D1, D2 và D3 cùng đạt Macro F1 = 0,9734 (chip F1 = 1,0000; stain F1 = 0,9730; crack F1 = 0,9474). Trên tập nghiêng góc D4 (135 ảnh), Macro F1 tăng từ 0,9142 lên 0,9176 nhờ giảm một ca báo giả vết nứt (crack FP giảm từ 5 xuống 4), đưa giá trị trung bình MeanMF1 đạt 0,9595.")
    add_bullet(doc, "Độ phủ khung bao (Box-IoU) trên D1 và D4: ", "Trên D1, độ phủ trung bình đạt 0,6492 (crack 0,7416; stain 0,6682; chip 0,5380). Trên D4 nghiêng góc, độ phủ giảm xuống 0,4933 (crack 0,5574; stain 0,5721; chip 0,3449), phản ánh rõ ảnh hưởng của biến dạng phối cảnh đối với các vết mẻ nhỏ tại biên.")
    add_bullet(doc, "Hành vi của Pillar 2B và Cổng lọc viền bóng silhouette: ", "Trên cả 306 ảnh D1–D4, Pillar 2B ghi nhận tổng số lần kích hoạt bằng 0 (0 ca đúng, 0 ca báo giả). Điều này cho thấy mức giảm một ca báo giả vết nứt trên D4 đến từ Cổng lọc viền bóng silhouette, còn vai trò bắt lỗi không cần mầm ban đầu của Pillar 2B được minh chứng riêng trên phiên chụp thực tế e5a41425 ở Mục 3.7.4.")
    add_bullet(doc, "Thời gian xử lý và phân bổ tải CPU: ", "Khi chạy song song bốn luồng CPU trên tập 306 ảnh, thời gian xử lý trung bình là 14,28 giây/ảnh (phân vị thứ 95 là 18,13 giây/ảnh). Trên 9 phiên chụp thực tế chạy tuần tự, tổng thời gian dao động từ 11,16 đến 26,86 giây/phiên bốn góc. Phép đo chi tiết từng công đoạn trên ảnh có lỗi (02b2aaa6, mặt trước) cho thấy DINOv2 chiếm 68,6% tổng thời gian CPU (6,10 giây trên 8,90 giây), trong đó riêng bước kiểm chứng nhiều vùng cắt của Pillar 2B chiếm 46,7% (4,15 giây trên 8,90 giây).")

    add_h2(doc, "3.7.4. Kiểm chứng trên các phiên chụp di động thực tế")
    add_body(
        doc,
        "Phiên bản hoàn chỉnh được chạy trực tiếp trên 9 phiên chụp điện thoại thực tế, gồm 3 phiên bình nguyên vẹn (b710fcbb, a6221fba, 82281fcd — cả 3 đều đạt 0 cảnh báo giả) và 6 phiên bình có khuyết tật thực tế. Bảng 3.7 tổng hợp năm phiên tiêu biểu đại diện cho từng cơ chế xử lý, và Hình 3.9 trình bày ảnh kết quả ba khung hình do thuật toán xuất ra."
    )

    add_table(
        doc,
        "Bảng 3.7: Kết quả kiểm định thực tế trên năm phiên chụp di động tiêu biểu sau khi tích hợp Cổng lọc viền bóng silhouette.",
        ["Mã phiên", "Mã bình và tình huống thực tế", "Lỗi thô → Sau 3D", "Thời gian (s)", "Kết quả và cơ chế kiểm chứng"],
        [
            ["02b2aaa6", "B22: Sợi dây đen vắt dài qua hoa văn cánh buồm (mặt trước)", "1 → 1", "26,86", "THREAD; Pillar 1B nối liền mạch toàn thân dây, 3 góc kia nguyên vẹn"],
            ["b4b3df28", "B22: Dải băng xanh xuất hiện ở hai góc kề (sau và phải)", "2 → 1", "21,79", "RIBBON trên 2 góc; Khử trùng lặp đa góc 3D gộp còn 1 lỗi vật lý"],
            ["b85d5279", "B22: Ruy-băng đỏ vòm đỉnh bình, có nắp hũ đỏ ở nền", "4 → 4", "15,76", "Cả 4 góc nhận đúng RIBBON, dừng sạch trước nắp hũ nền"],
            ["e5a41425", "B15: Vết nứt đen chụp qua màn hình có sọc moiré (mặt trước)", "1 → 1", "11,32", "CRACK qua Pillar 2B gieo mầm không cần mầm ban đầu"],
            ["b710fcbb", "B22: Bình nguyên vẹn có viền bóng tách nền sát mép trái (mặt sau)", "0 → 0", "23,77", "INTACT (0 cảnh báo giả); xác thực Cổng lọc viền bóng silhouette"],
        ],
        col_widths_cm=[1.8, 4.3, 1.8, 1.7, 6.4],
    )

    add_figure(
        doc,
        os.path.join(GEN_DIR, "hinh_3_7_ket_qua_thuc_te_di_dong.png"),
        "Hình 3.9: Kết quả xuất ba khung hình thực tế từ thuật toán trên bốn phiên chụp di động đại diện (02b2aaa6, b4b3df28, e5a41425 và b710fcbb).",
        width_cm=15.5,
    )

    add_body(
        doc,
        "Hình 3.9 minh họa trực tiếp khả năng hoạt động đồng thời của các cơ chế bổ trợ: khung (a) thể hiện đường bao bám sát sợi dây đen đi xuyên qua họa tiết cánh buồm; khung (b) cho thấy dải băng xanh được phủ đủ chiều dài; khung (c) thể hiện vết nứt trên nền sọc moiré được phát hiện dù không có mầm ban đầu; và khung (d) xác nhận bình B22 nguyên vẹn có viền bóng tách nền dọc mép trái không còn phát sinh vết nứt giả."
    )

    add_h2(doc, "3.7.5. Thảo luận giới hạn và hướng cải tiến")
    add_body(
        doc,
        "Từ các kết quả định lượng và kiểm thử thực tế, bốn giới hạn kỹ thuật cần được ghi nhận thẳng thắn:"
    )
    add_bullet(doc, "Độ nhạy và độ phủ khung bao khi góc chụp nghiêng lớn (D4): ", "Trên tập 306 ảnh D1–D4, phần lớn các ca bỏ sót tập trung tại D4 (chủ yếu là vết mẻ nhỏ và vết nứt ngắn bị biến dạng phối cảnh), khiến D4 MeanIoU chỉ đạt 0,4933 (riêng chip là 0,3449). Đồng thời, đa số ca báo động giả còn lại phát sinh từ luồng vi sai DINOv2 cục bộ.")
    add_bullet(doc, "Đánh đổi chi phí tính toán và lợi ích của Pillar 2B: ", "Pillar 2B có 0 lần kích hoạt trên toàn bộ 306 ảnh D1–D4 và hiện mới có một ca minh chứng thực tế (e5a41425), trong khi tiêu tốn tới 46,7% thời gian CPU trên ảnh có lỗi (02b2aaa6, mặt trước) do phải kiểm chứng nhiều vùng cắt DINOv2. Trong môi trường máy chủ CPU hạn chế, hướng thiết kế hợp lý là chuyển Pillar 2B thành chế độ bật theo cấu hình hoặc chỉ kích hoạt khi Tầng 3 chưa phát hiện lỗi tuyến tính nào trên góc nhìn đang xét.")
    add_bullet(doc, "Phạm vi có chủ đích của Pillar 1A: ", "Pillar 1A hiện tập trung vào nhóm sắc độ đỏ và xanh dương để giữ tỷ lệ báo động giả thấp, chưa bao phủ dị vật màu xanh lá hoặc vàng thuần.")
    add_bullet(doc, "Chi phí suy luận trên máy chủ chỉ có CPU: ", "Do DINOv2 ViT-S/14 chạy bằng PyTorch FP32 trên CPU chiếm 68,6% thời gian xử lý ở ảnh có lỗi, khi triển khai trên máy chủ ảo 1–2 nhân CPU thời gian kiểm định trọn phiên bốn góc có thể kéo dài khoảng 1,5 đến 2 phút. Hướng khả thi nhất để rút thời gian xuống dưới 15 giây/phiên là xuất DINOv2 sang ONNX Runtime hoặc triển khai trên phần cứng có GPU.")

    add_h1(doc, "3.8. Tổng kết chương")
    add_body(
        doc,
        "Chương 3 đã trình bày kiến trúc năm tầng cho Module Đổi trả cùng kết quả đánh giá định lượng ở hai cấp độ. Thực nghiệm đối chuẩn năm mô hình M1–M5 trên 4.560 mẫu cấp patch cho thấy phân loại đơn lẻ chưa đáp ứng được điều kiện lóa men và lệch góc chụp thực tế. Khi kết hợp căn chỉnh hình học hai tầng, bảy luồng đề xuất ứng viên, Cổng kiểm chứng không gian song ánh trên DINOv2, nhánh hoàn thiện hình học SE(2), Cổng lọc viền bóng silhouette và Khử trùng lặp đa góc 3D, hệ thống đạt MeanMF1 bằng 0,9595 trên 306 ảnh phân tầng D1–D4 và ghi nhận 0 cảnh báo giả trên ba phiên ảnh sạch thực tế."
    )
    add_body(
        doc,
        "Về khả năng triển khai, cách lưu Hồ sơ vân tay chuẩn (.pt) cùng hai mô-đun huấn luyện riêng gọn nhẹ (0,68 MB) cho phép bổ sung mẫu bình mới mà không cần huấn luyện lại mạng phân loại. Các giới hạn đã đo được gồm độ phủ khung bao còn thấp với vết mẻ nhỏ trên góc nghiêng lớn (D4 MeanIoU bằng 0,4933) và chi phí CPU cao của DINOv2 (68,6% thời gian ở ảnh có lỗi, trong đó Pillar 2B chiếm 46,7%). Vì vậy, trong môi trường máy chủ chỉ có CPU, việc đặt Pillar 2B ở chế độ kích hoạt theo cấu hình và nghiên cứu xuất DINOv2 sang ONNX Runtime là bước tiếp theo phù hợp để cân bằng giữa độ nhạy và thời gian phản hồi."
    )

    doc.save(OUT_DOCX)
    print(f"Saved standardized PTIT Word document: {OUT_DOCX}")


if __name__ == "__main__":
    build_chapter_3()
