"""
Build standardized PTIT/VNU Chapter 3 v2 Word document from:
    docs/bao_cao_chuong_3_v2/chuong_3_phuong_phap_va_kien_truc.md
Output:
    docs/bao_cao_chuong_3_v2/Chuong_3_Phuong_phap_va_Kien_truc_v2.docx

Formatting follows .thesis/profile.md (PTIT / VNU standard):
- Paper: A4 (21.0 x 29.7 cm)
- Margins: top 2.5 cm, bottom 3.0 cm, left 3.0 cm, right 2.0 cm (text width = 16.0 cm)
- w:docDefaults & Normal/Heading styles: Times New Roman (all Theme font attributes stripped)
  - Body: 13 pt, line spacing 1.3, 6 pt after, 1.0 cm first-line indent, Justify
  - Heading 1: 15 pt bold center; Heading 2: 14 pt bold left; Heading 3: 13 pt bold left
- Native Word Heading 1 / Heading 2 / Heading 3 styles (auto-TOC compatible, no trailing '.' or ':')
- Table captions above tables; figure captions below figures (12 pt italic centered)
- Embedded 300 DPI figures at 15.4 cm width
- Right-aligned numbered display equations (3.1)-(3.12) with brace-balanced LaTeX parsing,
  native Word subscript/superscript runs, and Cambria Math fallback only for glyphs absent from Times New Roman
- Centered bottom page numbers (12 pt Times New Roman)
"""

import os
import re
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

V2_DIR = r"C:\Users\Admin\Documents\Module4_AIReturn\docs\bao_cao_chuong_3_v2"
MD_PATH = os.path.join(V2_DIR, "chuong_3_phuong_phap_va_kien_truc.md")
OUT_DOCX = os.path.join(V2_DIR, "Chuong_3_Mo_hinh_va_Thuc_nghiem_v4.docx")
REF_MD_PATH = os.path.join(V2_DIR, "tai_lieu_tham_khao_ch3.md")
OUT_REF_DOCX = os.path.join(V2_DIR, "Tai_lieu_tham_khao_Ch3_IEEE.docx")

# Glyphs verified absent in Windows times.ttf; rendered in Cambria Math to guarantee zero missing-glyph boxes
MISSING_TNR_MATH = set("∈∉∖∪∧∨⇒⋯⌊⌋⟨⟩∇𝕀𝒟𝒩")


def set_run_font(
    run,
    size_pt=13,
    bold=False,
    italic=False,
    color=None,
    font_name="Times New Roman",
    subscript=False,
    superscript=False,
):
    run.font.name = font_name
    rpr = run._element.get_or_add_rPr()
    old_rf = rpr.find(qn("w:rFonts"))
    if old_rf is not None:
        rpr.remove(old_rf)
    rfonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), font_name)
    rpr.insert(0, rfonts)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if subscript:
        run.font.subscript = True
    if superscript:
        run.font.superscript = True
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def set_style_font_clean(style, font_name="Times New Roman", size_pt=13, bold=None, color=None):
    """Replace w:rFonts completely so Word Theme font overrides (asciiTheme/hAnsiTheme) are removed."""
    style.font.name = font_name
    style.font.size = Pt(size_pt)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = RGBColor(*color)
    rpr = style._element.get_or_add_rPr()
    old_rf = rpr.find(qn("w:rFonts"))
    if old_rf is not None:
        rpr.remove(old_rf)
    rfonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), font_name)
    rpr.insert(0, rfonts)


def set_doc_defaults(doc):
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
        sz.set(qn("w:val"), "26")  # 13 pt
        rpr.append(sz)


def configure_styles(doc):
    normal = doc.styles["Normal"]
    set_style_font_clean(normal, "Times New Roman", size_pt=13, bold=False)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.first_line_indent = Cm(1.0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    navy = (0x1A, 0x22, 0x2D)
    h1 = doc.styles["Heading 1"]
    set_style_font_clean(h1, "Times New Roman", size_pt=15, bold=True, color=navy)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.space_before = Pt(6)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.line_spacing = 1.25
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    set_style_font_clean(h2, "Times New Roman", size_pt=14, bold=True, color=navy)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.first_line_indent = Cm(0)
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.line_spacing = 1.25
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    set_style_font_clean(h3, "Times New Roman", size_pt=13, bold=True, color=navy)
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.first_line_indent = Cm(0)
    h3.paragraph_format.space_before = Pt(8)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.line_spacing = 1.25
    h3.paragraph_format.keep_with_next = True


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run()
    set_run_font(r, size_pt=12)
    el_beg = OxmlElement("w:fldChar")
    el_beg.set(qn("w:fldCharType"), "begin")
    r._r.append(el_beg)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r._r.append(instr)
    el_sep = OxmlElement("w:fldChar")
    el_sep.set(qn("w:fldCharType"), "separate")
    r._r.append(el_sep)
    el_end = OxmlElement("w:fldChar")
    el_end.set(qn("w:fldCharType"), "end")
    r._r.append(el_end)


# ---- Brace-balanced LaTeX normalizer & native Word sub/sup math emitter ----

def _find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for j in range(open_idx, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return -1


def _replace_macro_1arg(s: str, macro: str, fn) -> str:
    pat = "\\" + macro + "{"
    while True:
        idx = s.find(pat)
        if idx == -1:
            break
        open_b = idx + len(pat) - 1
        close_b = _find_matching_brace(s, open_b)
        if close_b == -1:
            break
        inner = s[open_b + 1 : close_b]
        rep = fn(inner)
        s = s[:idx] + rep + s[close_b + 1 :]
    return s


def _replace_macro_2arg(s: str, macro: str, fn) -> str:
    pat = "\\" + macro + "{"
    while True:
        idx = s.find(pat)
        if idx == -1:
            break
        open1 = idx + len(pat) - 1
        close1 = _find_matching_brace(s, open1)
        if close1 == -1:
            break
        nxt = close1 + 1
        while nxt < len(s) and s[nxt] == " ":
            nxt += 1
        if nxt >= len(s) or s[nxt] != "{":
            break
        close2 = _find_matching_brace(s, nxt)
        if close2 == -1:
            break
        arg1 = s[open1 + 1 : close1]
        arg2 = s[nxt + 1 : close2]
        rep = fn(arg1, arg2)
        s = s[:idx] + rep + s[close2 + 1 :]
    return s


def normalize_latex(s: str) -> str:
    """Brace-balanced LaTeX normalizer keeping _{...} and ^{...} intact for native Word sub/sup."""
    s = s.strip()
    # Protect literal set braces and escaped underscores before brace parsing
    s = s.replace(r"\{", "\x01").replace(r"\}", "\x02").replace(r"\_", "\x03")
    s = s.replace(r"\|", "‖").replace(r"\%", "%")

    # Remove sizing / spacing commands (\, becomes space for crisp readability like 0,45 P_CD-MLP)
    for tok in (r"\left", r"\right", r"\Big", r"\big", r"\!"):
        s = s.replace(tok, "")
    for tok in (r"\quad", r"\;", r"\,"):
        s = s.replace(tok, " ")

    # Expand 1-arg wrapper macros (repeatedly for nested calls)
    bb_map = {"R": "ℝ", "I": "𝕀"}
    cal_map = {"D": "𝒟", "N": "𝒩", "R": "ℛ"}
    tilde_pre = {"u": "ũ", "a": "ã", "o": "õ", "n": "ñ"}

    def _fmt_overline(x: str) -> str:
        x = x.strip()
        # Place combining macron on the primary symbol (e.g. L*, C*_ret, \Delta C*) instead of trailing subscript
        m = re.match(r"^((?:\\Delta\s*|Δ\s*)?[A-Za-z])(.*)$", x)
        if m:
            return f"{m.group(1)}\u0304{m.group(2)}"
        return f"{x}\u0304"

    for _ in range(5):
        before = s
        s = _replace_macro_1arg(s, "mathbb", lambda x: bb_map.get(x.strip(), x))
        s = _replace_macro_1arg(s, "mathcal", lambda x: cal_map.get(x.strip(), x))
        s = _replace_macro_1arg(s, "operatorname", lambda x: x)
        s = _replace_macro_1arg(s, "text", lambda x: x)
        s = _replace_macro_1arg(s, "mathrm", lambda x: x)
        s = _replace_macro_1arg(s, "mathbf", lambda x: x)
        s = _replace_macro_1arg(
            s,
            "tilde",
            lambda x: tilde_pre[x.strip()] if x.strip() in tilde_pre else f"{x.strip()}\u0303",
        )
        s = _replace_macro_1arg(s, "bar", _fmt_overline)
        s = _replace_macro_1arg(s, "overline", _fmt_overline)
        s = _replace_macro_1arg(s, "sqrt", lambda x: f"√({x.strip()})")

        def _fmt_frac(a, b):
            a_s, b_s = a.strip(), b.strip()
            a_need = any(op in a_s for op in (" + ", " - ", "+", " -"))
            b_need = any(op in b_s for op in (" + ", " - ", "+", " -"))
            a_out = f"({a_s})" if a_need else a_s
            b_out = f"({b_s})" if b_need else b_s
            if len(a_out) <= 8 and len(b_out) <= 8 and " " not in a_out and " " not in b_out:
                return f"{a_out}/{b_out}"
            return f"{a_out} / {b_out}"

        s = _replace_macro_2arg(s, "frac", _fmt_frac)
        if s == before:
            break

    # Replace named LaTeX symbols (longest first where prefixes overlap)
    repls = [
        (r"\leftrightarrow", "↔"),
        (r"\Rightarrow", "⇒"),
        (r"\rightarrow", "→"),
        (r"\setminus", "∖"),
        (r"\approx", "≈"),
        (r"\lfloor", "⌊"),
        (r"\rfloor", "⌋"),
        (r"\langle", "⟨"),
        (r"\rangle", "⟩"),
        (r"\times", "×"),
        (r"\notin", "∉"),
        (r"\cdots", "⋯"),
        (r"\ldots", "…"),
        (r"\nabla", "∇"),
        (r"\Delta", "Δ"),
        (r"\Omega", "Ω"),
        (r"\theta", "θ"),
        (r"\sigma", "σ"),
        (r"\alpha", "α"),
        (r"\lambda", "λ"),
        (r"\cdot", "·"),
        (r"\land", "∧"),
        (r"\dots", "…"),
        (r"\circ", "°"),
        (r"\tanh", "tanh"),
        (r"\bmod", " mod "),
        (r"\neq", "≠"),
        (r"\cap", "∩"),
        (r"\cup", "∪"),
        (r"\lor", "∨"),
        (r"\tau", "τ"),
        (r"\rho", "ρ"),
        (r"\top", "T"),
        (r"\mid", " | "),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\log", "log"),
        (r"\det", "det"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\pm", "±"),
        (r"\in", "∈"),
        (r"\to", "→"),
        (r"\pi", "π"),
    ]
    for a, b in repls:
        s = s.replace(a, b)

    # Collapse excess spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _emit_styled_text(p, text: str, size_pt=13, bold=False, italic=False, color=None, sub=False, sup=False):
    """Emit text in Times New Roman, switching ONLY missing-in-TNR math glyphs to Cambria Math."""
    if not text:
        return
    # Restore literal set braces and escaped underscores
    text = text.replace("\x01", "{").replace("\x02", "}").replace("\x03", "_")
    buf = []
    cur_is_cm = None
    for ch in text:
        is_cm = ch in MISSING_TNR_MATH
        if cur_is_cm is None:
            cur_is_cm = is_cm
            buf.append(ch)
        elif is_cm == cur_is_cm:
            buf.append(ch)
        else:
            r = p.add_run("".join(buf))
            set_run_font(
                r,
                size_pt=size_pt,
                bold=bold,
                italic=False if cur_is_cm else italic,
                color=color,
                font_name="Cambria Math" if cur_is_cm else "Times New Roman",
                subscript=sub,
                superscript=sup,
            )
            buf = [ch]
            cur_is_cm = is_cm
    if buf:
        r = p.add_run("".join(buf))
        set_run_font(
            r,
            size_pt=size_pt,
            bold=bold,
            italic=False if cur_is_cm else italic,
            color=color,
            font_name="Cambria Math" if cur_is_cm else "Times New Roman",
            subscript=sub,
            superscript=sup,
        )


def _flatten_nested_scripts(inner: str) -> str:
    """Word does not support double-nested sub/sup; flatten inner _{x} / ^{x} cleanly without braces."""
    while True:
        changed = False
        for sym in ("_", "^"):
            idx = inner.find(sym + "{")
            if idx != -1:
                close_b = _find_matching_brace(inner, idx + 1)
                if close_b != -1:
                    sub_inner = _flatten_nested_scripts(inner[idx + 2 : close_b])
                    # Use clean separator for nested sub/sup
                    if sym == "_":
                        rep = f"({sub_inner})" if len(sub_inner) > 2 else f"_{sub_inner}"
                        # For well-known identifiers like k_open or Ω_valid or ℛ_seed, keep concise
                        if sub_inner in ("valid", "seed", "open"):
                            rep = f"_{sub_inner}"
                    else:
                        rep = sub_inner
                    inner = inner[:idx] + rep + inner[close_b + 1 :]
                    changed = True
                    break
        if not changed:
            break
    # Clean single-char superscripts inside an already-subscripted group (e.g., j^* -> j*)
    sup_inline = {"*": "*", "0": "⁰", "1": "¹", "2": "²", "3": "³"}
    inner = re.sub(r"\^([*0-3])", lambda m: sup_inline[m.group(1)], inner)
    # Remove any stray grouping braces
    inner = inner.replace("{", "").replace("}", "")
    return inner


def add_math_runs(p, latex_expr: str, size_pt=13, base_bold=False, color=None, italic=True):
    """Parse LaTeX math and emit native Word runs with real subscript/superscript formatting."""
    s = normalize_latex(latex_expr)
    i = 0
    n = len(s)
    plain_buf = []

    def flush_plain():
        if plain_buf:
            _emit_styled_text(p, "".join(plain_buf), size_pt=size_pt, bold=base_bold, italic=italic, color=color)
            plain_buf.clear()

    while i < n:
        ch = s[i]
        if ch in ("_", "^") and i + 1 < n:
            flush_plain()
            is_sub = ch == "_"
            nxt = s[i + 1]
            if nxt == "{":
                close_b = _find_matching_brace(s, i + 1)
                if close_b != -1:
                    raw_inner = s[i + 2 : close_b]
                    inner = _flatten_nested_scripts(raw_inner)
                    i = close_b + 1
                else:
                    inner = nxt
                    i += 2
            else:
                inner = nxt
                i += 2
            # If superscript is degree symbol °, emit normal (already elevated)
            if (not is_sub) and inner == "°":
                _emit_styled_text(p, "°", size_pt=size_pt, bold=base_bold, italic=False, color=color)
            else:
                _emit_styled_text(
                    p,
                    inner,
                    size_pt=size_pt,
                    bold=base_bold,
                    italic=italic and len(inner) == 1 and inner.isalpha(),
                    color=color,
                    sub=is_sub,
                    sup=not is_sub,
                )
        elif ch in ("{", "}"):
            # Strip leftover grouping braces
            i += 1
        else:
            plain_buf.append(ch)
            i += 1
    flush_plain()


def add_formatted_runs(p, text: str, size_pt=13, base_bold=False, base_italic=False, color=None, is_heading=False):
    """Parse **bold**, *italic*, `code`, and $math$ cleanly into Times New Roman Word runs."""
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            _emit_styled_text(
                p, text[pos : m.start()], size_pt=size_pt, bold=base_bold, italic=base_italic, color=color
            )
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            add_formatted_runs(
                p, inner, size_pt=size_pt, base_bold=True, base_italic=base_italic, color=color, is_heading=is_heading
            )
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            add_formatted_runs(
                p, inner, size_pt=size_pt, base_bold=base_bold, base_italic=True, color=color, is_heading=is_heading
            )
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            code_sz = size_pt if is_heading else max(10.5, size_pt - 0.5)
            _emit_styled_text(p, inner, size_pt=code_sz, bold=base_bold, italic=base_italic, color=color)
        elif tok.startswith("$") and tok.endswith("$"):
            add_math_runs(p, tok[1:-1], size_pt=size_pt, base_bold=base_bold, color=color, italic=True)
        pos = m.end()
    if pos < len(text):
        _emit_styled_text(p, text[pos:], size_pt=size_pt, bold=base_bold, italic=base_italic, color=color)


def set_cell_shading(cell, fill_hex: str):
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="8A9BB0", sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def remove_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/><w:bottom w:val="none"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_equation_block(doc, raw_eq: str):
    tag_m = re.search(r"\\tag\{([^}]+)\}", raw_eq)
    tag_str = f"({tag_m.group(1)})" if tag_m else ""
    body_raw = re.sub(r"\\tag\{[^}]+\}", "", raw_eq).strip()

    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(tbl)
    tbl.autofit = False
    tbl.columns[0].width = Cm(14.0)
    tbl.columns[1].width = Cm(2.0)

    c0, c1 = tbl.rows[0].cells
    c0.width = Cm(14.0)
    c1.width = Cm(2.0)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_margins(c0, top=40, bottom=40, left=40, right=40)
    set_cell_margins(c1, top=40, bottom=40, left=20, right=20)

    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.first_line_indent = Cm(0)
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(2)
    add_math_runs(p0, body_raw, size_pt=12.5, italic=True)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.first_line_indent = Cm(0)
    p1.paragraph_format.space_before = Pt(2)
    p1.paragraph_format.space_after = Pt(2)
    r1 = p1.add_run(tag_str)
    set_run_font(r1, size_pt=12.5, italic=False)

    sp = doc.add_paragraph()
    sp.paragraph_format.first_line_indent = Cm(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)
    sp.paragraph_format.line_spacing = 1.0


def add_markdown_table(doc, lines):
    rows = []
    aligns = []
    for idx, ln in enumerate(lines):
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if idx == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
            continue
        rows.append(cells)

    if not rows:
        return
    ncols = len(rows[0])
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    for r_i, r_cells in enumerate(rows):
        row_obj = tbl.rows[r_i]
        trPr = row_obj._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_i in range(ncols):
            val = r_cells[c_i] if c_i < len(r_cells) else ""
            cell = row_obj.cells[c_i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            if r_i == 0:
                set_cell_shading(cell, "EAF1F8")
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            al = aligns[c_i] if c_i < len(aligns) else WD_ALIGN_PARAGRAPH.LEFT
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if r_i == 0 else al
            tbl_font_pt = 9.5 if ncols >= 7 else 11.0
            add_formatted_runs(p, val, size_pt=tbl_font_pt, base_bold=(r_i == 0))

    sp = doc.add_paragraph()
    sp.paragraph_format.first_line_indent = Cm(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)
    sp.paragraph_format.line_spacing = 1.0


def build_from_md(md_path: str, out_docx: str, default_in_refs: bool = False):
    with open(md_path, encoding="utf-8") as f:
        raw_lines = [ln.rstrip("\r\n") for ln in f.readlines()]

    doc = Document()
    set_doc_defaults(doc)
    configure_styles(doc)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(3.0)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.0)
    add_page_number_footer(sec)

    navy = (0x1A, 0x22, 0x2D)
    i = 0
    n = len(raw_lines)
    in_references = default_in_refs

    while i < n:
        ln = raw_lines[i].strip()
        if not ln or ln == "---":
            i += 1
            continue

        # Headings (strip trailing '.' or ':' per PTIT convention; parse inline `code` and $math$)
        if ln.startswith("# "):
            title = ln[2:].strip().rstrip(".:")
            if "TÀI LIỆU THAM KHẢO" in title.upper():
                in_references = True
            p = doc.add_heading("", level=1)
            add_formatted_runs(p, title, size_pt=15, base_bold=True, color=navy, is_heading=True)
            i += 1
            continue
        if ln.startswith("## "):
            title = ln[3:].strip().rstrip(".:")
            if "Tài liệu tham khảo" in title:
                in_references = True
            p = doc.add_heading("", level=2)
            add_formatted_runs(p, title, size_pt=14, base_bold=True, color=navy, is_heading=True)
            i += 1
            continue
        if ln.startswith("### "):
            title = ln[4:].strip().rstrip(".:")
            p = doc.add_heading("", level=3)
            add_formatted_runs(p, title, size_pt=13, base_bold=True, color=navy, is_heading=True)
            i += 1
            continue
        if ln.startswith("#### "):
            title = ln[5:].strip().rstrip(".:")
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_formatted_runs(p, title, size_pt=13, base_bold=True, base_italic=True, is_heading=True)
            i += 1
            continue

        # Display equation $$ ... $$
        if ln.startswith("$$") and ln.endswith("$$") and len(ln) > 4:
            add_equation_block(doc, ln[2:-2])
            i += 1
            continue

        # Embedded figure ![alt](rel_path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", ln)
        if img_m:
            rel_p = img_m.group(2).strip()
            abs_p = os.path.join(V2_DIR, rel_p.replace("/", os.sep))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            run = p.add_run()
            run.add_picture(abs_p, width=Cm(14.6))
            i += 1
            continue

        # Table caption (*Bảng 3.x: ...*) -> ABOVE table
        if ln.startswith("*Bảng ") and ln.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, ln[1:-1], size_pt=12, base_bold=True, base_italic=True)
            i += 1
            continue

        # Figure caption (*Hình 3.x: ...*) -> BELOW figure
        if ln.startswith("*Hình ") and ln.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            add_formatted_runs(p, ln[1:-1], size_pt=12, base_bold=False, base_italic=True)
            i += 1
            continue

        # Markdown table block
        if ln.startswith("|"):
            tbl_lines = []
            while i < n and raw_lines[i].strip().startswith("|"):
                tbl_lines.append(raw_lines[i])
                i += 1
            add_markdown_table(doc, tbl_lines)
            continue

        # Bulleted or numbered list item
        if ln.startswith("- ") or re.match(r"^\d+\.\s+", ln):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.3
            if ln.startswith("- "):
                r_b = p.add_run("•  ")
                set_run_font(r_b, size_pt=13)
                add_formatted_runs(p, ln[2:].strip(), size_pt=13)
            else:
                m_num = re.match(r"^(\d+\.)\s+(.*)$", ln)
                r_n = p.add_run(m_num.group(1) + " ")
                set_run_font(r_n, size_pt=13, bold=True)
                add_formatted_runs(p, m_num.group(2).strip(), size_pt=13)
            i += 1
            continue

        # IEEE reference entry
        if in_references and re.match(r"^\[\d+\]\s+", ln):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-1.0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.25
            add_formatted_runs(p, ln, size_pt=12)
            i += 1
            continue

        # Standard body paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.3
        add_formatted_runs(p, ln, size_pt=13)
        i += 1

    doc.save(out_docx)
    print("Successfully built:", out_docx)


def build():
    build_from_md(MD_PATH, OUT_DOCX, default_in_refs=False)
    if os.path.exists(REF_MD_PATH):
        build_from_md(REF_MD_PATH, OUT_REF_DOCX, default_in_refs=True)


if __name__ == "__main__":
    build()
