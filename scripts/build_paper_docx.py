"""Build Fuzhou University standard formatted course_paper.docx from paper/course_paper.md."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_MD = REPO_ROOT / "paper" / "course_paper.md"
PAPER_DOCX = REPO_ROOT / "paper" / "course_paper.docx"

# Metadata for Fuzhou University standard cover & header
THESIS_META = {
    "university": "福  州  大  学",
    "doc_type": "本科生课程论文",
    "en_title": "Single-Lead ECG Screening and Offline Attribution via Confidence-Gated Cross-Lead Knowledge Distillation",
    "course": "医学人工智能导论",
    "college": "计算机与大数据学院",
    "major": "软件工程",
    "grade": "2024级",
    "student_id": "102400225",
    "student_name": "邱青鹏",
    "instructor": "胡桓",
    "project": "CardioDistill（MIT License）",
    "date": "2026 年 12 月",
    "header_text": "福州大学本科生课程论文：医学人工智能导论",
}


def _set_run_font(
    run,
    cn_font: str = "宋体",
    en_font: str = "Times New Roman",
    size_pt: float = 12.0,
    bold: bool = False,
    italic: bool = False,
    color: tuple[int, int, int] | None = (0, 0, 0),
) -> None:
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), en_font)
    rfonts.set(qn("w:hAnsi"), en_font)
    rfonts.set(qn("w:eastAsia"), cn_font)
    rfonts.set(qn("w:cs"), en_font)


def _configure_section_page(sec) -> None:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.17)
    sec.right_margin = Cm(3.17)
    sec.header_distance = Cm(1.5)
    sec.footer_distance = Cm(1.75)


def _set_pg_num_type(sec, fmt: str = "decimal", start: int | None = 1) -> None:
    sectPr = sec._sectPr
    for child in list(sectPr):
        if child.tag == qn("w:pgNumType"):
            sectPr.remove(child)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:fmt"), fmt)
    if start is not None:
        pg_num.set(qn("w:start"), str(start))
    sectPr.append(pg_num)


def _add_page_number_footer(sec, fmt: str = "decimal", start: int | None = 1) -> None:
    _set_pg_num_type(sec, fmt=fmt, start=start)
    footer = sec.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")

    r = p.add_run()
    _set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
    r._r.append(fld_begin)
    r._r.append(instr)
    r._r.append(fld_sep)
    r._r.append(fld_end)


def _add_running_header(sec, text: str) -> None:
    header = sec.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    _set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)

    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '<w:bottom w:val="single" w:sz="6" w:space="4" w:color="000000"/>'
        "</w:pBdr>"
    )
    pPr.append(pBdr)


def _enable_update_fields_on_open(doc: Document) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)


def _clean_math_text(expr: str) -> str:
    """Convert light LaTeX math tokens to clean readable Unicode text for Word."""
    out = expr.strip()
    out = re.sub(r"\\tilde\{\\mathbf\{([^}]*)\}\}", r"\1̃", out)
    out = re.sub(r"\\tilde\{([^}]*)\}", r"\1̃", out)
    out = re.sub(r"\\hat\{\\mathbf\{([^}]*)\}\}", r"\1̂", out)
    out = re.sub(r"\\hat\{([^}]*)\}", r"\1̂", out)
    out = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\mathcal\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\mathbb\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\text\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", out)

    replacements = [
        (r"\sigma", "σ"),
        (r"\tau", "τ"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\lambda", "λ"),
        (r"\gamma", "γ"),
        (r"\theta", "θ"),
        (r"\phi", "φ"),
        (r"\psi", "ψ"),
        (r"\pi", "π"),
        (r"\partial", "∂"),
        (r"\sum", "Σ"),
        (r"\prod", "Π"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\to", "→"),
        (r"\leq", "≤"),
        (r"\geq", "≥"),
        (r"\approx", "≈"),
        (r"\in", "∈"),
        (r"\ell", "l"),
        (r"\arg\max", "argmax"),
        (r"\log", "log"),
        (r"\exp", "exp"),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\left[", "["),
        (r"\right]", "]"),
        (r"\left|", "|"),
        (r"\right|", "|"),
        (r"\langle", "⟨"),
        (r"\rangle", "⟩"),
        (r"\|", "‖"),
        (r"\quad", "  "),
        (r"\;", " "),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\_", "_"),
    ]
    for src, dst in replacements:
        out = out.replace(src, dst)
    out = re.sub(r"_\{([^}]*)\}", r"_\1", out)
    out = re.sub(r"\^\{([^}]*)\}", r"^\1", out)
    for _ in range(3):
        out = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


def _add_formatted_runs(
    para,
    text: str,
    cn_font: str = "宋体",
    en_font: str = "Times New Roman",
    size_pt: float = 12.0,
    base_bold: bool = False,
) -> None:
    """Parse **bold**, `code`, and $math$ inline spans cleanly."""
    token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\$[^$]+\$)")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            r = para.add_run(text[pos : m.start()])
            _set_run_font(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=base_bold)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = para.add_run(tok[2:-2])
            _set_run_font(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=True)
        elif tok.startswith("`") and tok.endswith("`"):
            r = para.add_run(tok[1:-1])
            _set_run_font(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=base_bold)
        elif tok.startswith("$") and tok.endswith("$"):
            r = para.add_run(_clean_math_text(tok[1:-1]))
            _set_run_font(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=base_bold, italic=True)
        pos = m.end()
    if pos < len(text):
        r = para.add_run(text[pos:])
        _set_run_font(r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=base_bold)


def _set_cell_borders(cell, top: str | None = None, bottom: str | None = None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side, sz in (("top", top), ("bottom", bottom), ("left", None), ("right", None)):
        el = OxmlElement(f"w:{side}")
        if sz is None:
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        borders.append(el)
    tcPr.append(borders)


def _set_cell_margins(cell, top_dxa: int = 75, bottom_dxa: int = 75, left_dxa: int = 85, right_dxa: int = 85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top_dxa), ("bottom", bottom_dxa), ("left", left_dxa), ("right", right_dxa)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def _add_three_line_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    ncols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    for r_idx, row_cells in enumerate(rows):
        is_header = r_idx == 0
        is_last = r_idx == len(rows) - 1
        top_sz = "12" if is_header else None
        bot_sz = "6" if is_header else ("12" if is_last else None)
        if is_header and is_last:
            bot_sz = "12"

        tr = table.rows[r_idx]
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if is_header:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx in range(ncols):
            cell = tr.cells[c_idx]
            text = row_cells[c_idx].strip() if c_idx < len(row_cells) else ""
            _set_cell_borders(cell, top=top_sz, bottom=bot_sz)
            _set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (c_idx == 0 and not is_header) else WD_ALIGN_PARAGRAPH.CENTER
            _add_formatted_runs(p, text, cn_font="宋体", size_pt=9.5, base_bold=is_header)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def _configure_heading_styles(doc: Document) -> None:
    """Configure built-in Heading 1/2/3 styles to match FZU spec so native TOC & Navigation Pane work."""
    specs = [
        ("Heading 1", "黑体", 16.0, True, 18.0, 12.0),
        ("Heading 2", "黑体", 14.0, True, 12.0, 6.0),
        ("Heading 3", "黑体", 12.0, True, 6.0, 3.0),
    ]
    for style_name, cn_font, size_pt, bold, sb, sa in specs:
        st = doc.styles[style_name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size_pt)
        st.font.bold = bold
        st.font.color.rgb = RGBColor(0, 0, 0)
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        rfonts.set(qn("w:ascii"), "Times New Roman")
        rfonts.set(qn("w:hAnsi"), "Times New Roman")
        rfonts.set(qn("w:eastAsia"), cn_font)
        rfonts.set(qn("w:cs"), "Times New Roman")
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.line_spacing = Pt(20)
        st.paragraph_format.keep_with_next = True


def _build_cover_page(doc: Document, cn_title: str) -> None:
    """Build Fuzhou University standard undergraduate course thesis cover page."""
    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_before = Pt(24)
    p_uni.paragraph_format.space_after = Pt(8)
    r = p_uni.add_run(THESIS_META["university"])
    _set_run_font(r, cn_font="黑体", size_pt=26.0, bold=True)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(4)
    p_sub.paragraph_format.space_after = Pt(36)
    r = p_sub.add_run(THESIS_META["doc_type"])
    _set_run_font(r, cn_font="黑体", size_pt=22.0, bold=True)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(10)
    p_title.paragraph_format.line_spacing = 1.4
    r = p_title.add_run(cn_title)
    _set_run_font(r, cn_font="黑体", size_pt=16.0, bold=True)

    p_en = doc.add_paragraph()
    p_en.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_en.paragraph_format.space_before = Pt(0)
    p_en.paragraph_format.space_after = Pt(44)
    p_en.paragraph_format.line_spacing = 1.25
    r = p_en.add_run(THESIS_META["en_title"])
    _set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=True)

    fields = [
        ("课程名称：", THESIS_META["course"]),
        ("学　　院：", THESIS_META["college"]),
        ("专　　业：", THESIS_META["major"]),
        ("年　　级：", THESIS_META["grade"]),
        ("学　　号：", THESIS_META["student_id"]),
        ("学生姓名：", THESIS_META["student_name"]),
        ("任课教师：", THESIS_META["instructor"]),
        ("开源项目：", THESIS_META["project"]),
    ]
    tbl = doc.add_table(rows=len(fields), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = tbl._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )
    for idx, (label, value) in enumerate(fields):
        row = tbl.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(3.4)
        c1.width = Cm(7.6)
        _set_cell_borders(c0)
        _set_cell_borders(c1, bottom="6")
        _set_cell_margins(c0, top_dxa=90, bottom_dxa=90, left_dxa=40, right_dxa=40)
        _set_cell_margins(c1, top_dxa=90, bottom_dxa=90, left_dxa=60, right_dxa=60)

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(label)
        _set_run_font(r0, cn_font="黑体", size_pt=14.0, bold=True)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(value)
        _set_run_font(r1, cn_font="宋体", size_pt=14.0, bold=False)

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.space_before = Pt(52)
    p_date.paragraph_format.space_after = Pt(0)
    r = p_date.add_run(THESIS_META["date"])
    _set_run_font(r, cn_font="宋体", size_pt=14.0, bold=False)


def _add_toc_page(doc: Document, headings: list[tuple[int, str]]) -> None:
    """Insert a dedicated TOC page with native Word TOC field plus readable fallback outline."""
    doc.add_page_break()
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(12)
    p_title.paragraph_format.space_after = Pt(16)
    r = p_title.add_run("目　　录")
    _set_run_font(r, cn_font="黑体", size_pt=16.0, bold=True)

    # Native Word TOC field (auto-updates on open via w:updateFields)
    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.space_before = Pt(0)
    p_toc.paragraph_format.space_after = Pt(4)
    p_toc.paragraph_format.line_spacing = Pt(20)

    r_begin = p_toc.add_run()
    _set_run_font(r_begin, cn_font="宋体", size_pt=12.0)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = p_toc.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    r_instr._r.append(instr)

    r_sep = p_toc.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    # Readable fallback entries inside TOC field result until Word updates page numbers
    for idx, (level, title) in enumerate(headings):
        if level > 2:
            continue
        p_item = p_toc if idx == 0 else doc.add_paragraph()
        p_item.paragraph_format.space_before = Pt(1)
        p_item.paragraph_format.space_after = Pt(1)
        p_item.paragraph_format.line_spacing = Pt(20)
        p_item.paragraph_format.left_indent = Pt(0 if level == 1 else 21)
        p_item.paragraph_format.tab_stops.add_tab_stop(Cm(14.66), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r_txt = p_item.add_run(f"{title}\t")
        _set_run_font(r_txt, cn_font="黑体" if level == 1 else "宋体", size_pt=12.0, bold=(level == 1))

    p_end = doc.add_paragraph()
    p_end.paragraph_format.space_before = Pt(0)
    p_end.paragraph_format.space_after = Pt(0)
    r_end = p_end.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def _add_equation_paragraph(doc: Document, math_text: str, eq_label: str) -> None:
    """Add centered equation with right-aligned chapter number (e.g. (3-1))."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = Pt(20)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(7.33), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(14.66), WD_TAB_ALIGNMENT.RIGHT)

    r_tab1 = p.add_run("\t")
    _set_run_font(r_tab1, en_font="Cambria Math", size_pt=11.0)
    r_eq = p.add_run(_clean_math_text(math_text))
    _set_run_font(r_eq, cn_font="宋体", en_font="Cambria Math", size_pt=11.0, italic=True)
    r_tab2 = p.add_run("\t")
    _set_run_font(r_tab2, en_font="Times New Roman", size_pt=11.0)
    r_num = p.add_run(eq_label)
    _set_run_font(r_num, cn_font="宋体", en_font="Times New Roman", size_pt=11.0, italic=False)


def build_docx(md_path: Path = PAPER_MD, out_path: Path = PAPER_DOCX) -> None:
    if not md_path.exists():
        raise FileNotFoundError(f"Missing paper markdown: {md_path}")

    lines = md_path.read_text(encoding="utf-8").splitlines()

    # Pre-scan title, abstracts, keywords, and section headings for front matter
    cn_title = ""
    cn_abs = ""
    cn_kw = ""
    en_abs = ""
    en_kw = ""
    headings: list[tuple[int, str]] = []
    body_start_idx = 0

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("# ") and not cn_title:
            cn_title = s[2:].strip()
        elif s.startswith("**摘要**："):
            cn_abs = s[len("**摘要**：") :].strip()
        elif s.startswith("**关键词**："):
            cn_kw = s[len("**关键词**：") :].strip()
        elif s.startswith("**Abstract**:"):
            en_abs = s[len("**Abstract**:") :].strip()
        elif s.startswith("**Keywords**:"):
            en_kw = s[len("**Keywords**:") :].strip()
        elif s.startswith("## "):
            if body_start_idx == 0:
                body_start_idx = idx
            headings.append((1, s[3:].strip()))
        elif s.startswith("### "):
            headings.append((2, s[4:].strip()))

    doc = Document()
    _enable_update_fields_on_open(doc)
    _configure_heading_styles(doc)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12.0)

    # ---------------- Section 1: Cover Page (no header/footer) ----------------
    sec_cover = doc.sections[0]
    _configure_section_page(sec_cover)
    sec_cover.header.is_linked_to_previous = False
    sec_cover.footer.is_linked_to_previous = False
    _build_cover_page(doc, cn_title)

    # ---------------- Section 2: Front Matter (Roman numerals I, II, III) ----------------
    sec_front = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_page(sec_front)
    sec_front.header.is_linked_to_previous = False
    _add_page_number_footer(sec_front, fmt="upperRoman", start=1)

    # Chinese Abstract Page
    p_abs_h = doc.add_paragraph()
    p_abs_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_h.paragraph_format.space_before = Pt(12)
    p_abs_h.paragraph_format.space_after = Pt(16)
    r = p_abs_h.add_run("摘　　要")
    _set_run_font(r, cn_font="黑体", size_pt=16.0, bold=True)

    p_abs = doc.add_paragraph()
    p_abs.paragraph_format.first_line_indent = Pt(24)
    p_abs.paragraph_format.line_spacing = Pt(20)
    p_abs.paragraph_format.space_before = Pt(0)
    p_abs.paragraph_format.space_after = Pt(12)
    _add_formatted_runs(p_abs, cn_abs, cn_font="宋体", size_pt=12.0)

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.first_line_indent = Pt(0)
    p_kw.paragraph_format.line_spacing = Pt(20)
    p_kw.paragraph_format.space_before = Pt(6)
    p_kw.paragraph_format.space_after = Pt(0)
    r_kw_lbl = p_kw.add_run("关键词：")
    _set_run_font(r_kw_lbl, cn_font="黑体", size_pt=12.0, bold=True)
    _add_formatted_runs(p_kw, cn_kw, cn_font="宋体", size_pt=12.0)

    # English Abstract Page
    doc.add_page_break()
    p_eabs_h = doc.add_paragraph()
    p_eabs_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eabs_h.paragraph_format.space_before = Pt(12)
    p_eabs_h.paragraph_format.space_after = Pt(16)
    r = p_eabs_h.add_run("ABSTRACT")
    _set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=16.0, bold=True)

    p_eabs = doc.add_paragraph()
    p_eabs.paragraph_format.first_line_indent = Pt(24)
    p_eabs.paragraph_format.line_spacing = Pt(20)
    p_eabs.paragraph_format.space_before = Pt(0)
    p_eabs.paragraph_format.space_after = Pt(12)
    _add_formatted_runs(p_eabs, en_abs, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)

    p_ekw = doc.add_paragraph()
    p_ekw.paragraph_format.first_line_indent = Pt(0)
    p_ekw.paragraph_format.line_spacing = Pt(20)
    p_ekw.paragraph_format.space_before = Pt(6)
    p_ekw.paragraph_format.space_after = Pt(0)
    r_ekw_lbl = p_ekw.add_run("Keywords: ")
    _set_run_font(r_ekw_lbl, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=True)
    _add_formatted_runs(p_ekw, en_kw, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)

    # Table of Contents Page
    _add_toc_page(doc, headings)

    # ---------------- Section 3: Main Body + Ack + References (Arabic 1, 2, 3...) ----------------
    sec_body = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_page(sec_body)
    _add_running_header(sec_body, THESIS_META["header_text"])
    _add_page_number_footer(sec_body, fmt="decimal", start=1)

    i = body_start_idx
    n = len(lines)
    in_references = False
    current_chapter = 0
    eq_counter_in_chapter = 0

    while i < n:
        line = lines[i].strip()

        if not line or line == "---":
            i += 1
            continue

        # Display math block $$ ... $$
        if line.startswith("$$"):
            math_lines = []
            if line.endswith("$$") and len(line) > 4:
                math_lines.append(line[2:-2])
                i += 1
            else:
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i].strip())
                    i += 1
                i += 1
            eq_counter_in_chapter += 1
            eq_num = f"({current_chapter}-{eq_counter_in_chapter})" if current_chapter > 0 else f"({eq_counter_in_chapter})"
            _add_equation_paragraph(doc, " ".join(math_lines), eq_num)
            continue

        # Image block ![caption](path)
        img_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", line)
        if img_match:
            caption, rel_path = img_match.group(1).strip(), img_match.group(2).strip()
            img_file = (md_path.parent / rel_path).resolve()
            if img_file.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(8)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                run_img = p_img.add_run()
                run_img.add_picture(str(img_file), width=Cm(14.2))

                if caption:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.space_before = Pt(2)
                    p_cap.paragraph_format.space_after = Pt(8)
                    p_cap.paragraph_format.line_spacing = Pt(18)
                    _add_formatted_runs(p_cap, caption, cn_font="宋体", size_pt=10.5, base_bold=False)
            i += 1
            continue

        # Markdown pipe table
        if line.startswith("|") and i + 1 < n and re.match(r"^\s*\|[\s:\-\|]+\|\s*$", lines[i + 1]):
            table_rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                row_txt = lines[i].strip()
                if not re.match(r"^\|[\s:\-\|]+\|$", row_txt):
                    cells = [c.strip() for c in row_txt.strip("|").split("|")]
                    table_rows.append(cells)
                i += 1
            _add_three_line_table(doc, table_rows)
            continue

        # Level 1 Heading (## )
        if line.startswith("## "):
            heading_txt = line[3:].strip()
            in_references = "参考文献" in heading_txt
            is_ack = "致谢" in heading_txt
            m_ch = re.match(r"^(\d+)\s+", heading_txt)
            if m_ch:
                current_chapter = int(m_ch.group(1))
                eq_counter_in_chapter = 0
            if is_ack or in_references:
                doc.add_page_break()
            p = doc.add_paragraph(style="Heading 1")
            if is_ack or in_references:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            display_txt = "致　　谢" if is_ack else heading_txt
            _add_formatted_runs(p, display_txt, cn_font="黑体", size_pt=16.0, base_bold=True)
            i += 1
            continue

        # Level 2 Heading (### )
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            _add_formatted_runs(p, line[4:].strip(), cn_font="黑体", size_pt=14.0, base_bold=True)
            i += 1
            continue

        # Level 3 Heading (#### )
        if line.startswith("#### "):
            p = doc.add_paragraph(style="Heading 3")
            _add_formatted_runs(p, line[5:].strip(), cn_font="黑体", size_pt=12.0, base_bold=True)
            i += 1
            continue

        # References lines [1] ...
        if in_references or re.match(r"^\[\d+\]\s+", line):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(21)
            p.paragraph_format.first_line_indent = Pt(-21)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = Pt(18)
            _add_formatted_runs(p, line, cn_font="宋体", size_pt=10.5)
            i += 1
            continue

        # Table caption line (**表 4-1 ...** or 表 4-1 ...)
        if re.match(r"^\*{0,2}表\s*\d+", line):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = Pt(18)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, line, cn_font="黑体", size_pt=10.5, base_bold=True)
            i += 1
            continue

        # Regular body or bullet paragraph (小四号 12pt 宋体，固定值 20 磅行距，首行缩进 2 字符)
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(20)
        if line.startswith("- "):
            p.paragraph_format.left_indent = Pt(24)
            p.paragraph_format.first_line_indent = Pt(-12)
            _add_formatted_runs(p, f"• {line[2:].strip()}", cn_font="宋体", size_pt=12.0)
        else:
            p.paragraph_format.first_line_indent = Pt(24)
            _add_formatted_runs(p, line, cn_font="宋体", size_pt=12.0)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[paper] Built FZU-standard Word document: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_docx()
