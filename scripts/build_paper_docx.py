"""Build formatted academic course_paper.docx from paper/course_paper.md."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_MD = REPO_ROOT / "paper" / "course_paper.md"
PAPER_DOCX = REPO_ROOT / "paper" / "course_paper.docx"


def _set_run_font(run, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 10.5, bold: bool = False, italic: bool = False, color: tuple[int, int, int] | None = None) -> None:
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


def _clean_math_text(expr: str) -> str:
    """Convert light LaTeX math tokens to clean readable Unicode text for Word."""
    replacements = [
        (r"\mathcal{L}", "L"),
        (r"\mathbf{x}", "x"),
        (r"\mathbf{y}", "y"),
        (r"\mathbf{f}", "f"),
        (r"\mathbf{h}", "h"),
        (r"\sigma", "σ"),
        (r"\tau", "τ"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\lambda", "λ"),
        (r"\gamma", "γ"),
        (r"\theta", "θ"),
        (r"\phi", "φ"),
        (r"\psi", "ψ"),
        (r"\sum", "Σ"),
        (r"\prod", "Π"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\leq", "≤"),
        (r"\geq", "≥"),
        (r"\approx", "≈"),
        (r"\in", "∈"),
        (r"\mathbb{R}", "R"),
        (r"\ell", "l"),
        (r"\hat{y}", "ŷ"),
        (r"\hat{p}", "p̂"),
        (r"\tilde{x}", "x̃"),
        (r"\log", "log"),
        (r"\exp", "exp"),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\text{BCE}", "BCE"),
        (r"\text{MSE}", "MSE"),
        (r"\text{ReLU}", "ReLU"),
        (r"\text{cos}", "cos"),
        (r"\frac{1}{", "1/("),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\left|", "|"),
        (r"\right|", "|"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\_", "_"),
    ]
    out = expr.strip()
    for src, dst in replacements:
        out = out.replace(src, dst)
    out = re.sub(r"\\text\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", out)
    out = re.sub(r"_\{([^}]*)\}", r"_\1", out)
    out = re.sub(r"\^\{([^}]*)\}", r"^\1", out)
    return out


def _add_formatted_runs(para, text: str, cn_font: str = "宋体", size_pt: float = 10.5, base_bold: bool = False) -> None:
    """Parse **bold**, `code`, and $math$ inline spans cleanly."""
    token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\$[^$]+\$)")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            r = para.add_run(text[pos:m.start()])
            _set_run_font(r, cn_font=cn_font, size_pt=size_pt, bold=base_bold)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = para.add_run(tok[2:-2])
            _set_run_font(r, cn_font=cn_font, size_pt=size_pt, bold=True)
        elif tok.startswith("`") and tok.endswith("`"):
            r = para.add_run(tok[1:-1])
            _set_run_font(r, cn_font=cn_font, en_font="Consolas", size_pt=size_pt - 0.5, bold=base_bold)
        elif tok.startswith("$") and tok.endswith("$"):
            r = para.add_run(_clean_math_text(tok[1:-1]))
            _set_run_font(r, cn_font=cn_font, size_pt=size_pt, bold=base_bold, italic=True)
        pos = m.end()
    if pos < len(text):
        r = para.add_run(text[pos:])
        _set_run_font(r, cn_font=cn_font, size_pt=size_pt, bold=base_bold)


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
            el.set(qn("w:color"), "1D1D1F")
        borders.append(el)
    tcPr.append(borders)


def _set_cell_margins(cell, top_dxa: int = 75, bottom_dxa: int = 75, left_dxa: int = 90, right_dxa: int = 90) -> None:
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
            _add_formatted_runs(p, text, cn_font="宋体", size_pt=9.0, base_bold=is_header)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("— ")
    _set_run_font(r1, size_pt=9.0, color=(110, 110, 115))
    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)
    r2 = p.add_run(" —")
    _set_run_font(r2, size_pt=9.0, color=(110, 110, 115))


def build_docx(md_path: Path = PAPER_MD, out_path: Path = PAPER_DOCX) -> None:
    if not md_path.exists():
        raise FileNotFoundError(f"Missing paper markdown: {md_path}")

    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10.5)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.17)
    sec.right_margin = Cm(3.17)
    _add_page_number_footer(sec)

    i = 0
    in_references = False
    n = len(lines)

    while i < n:
        raw = lines[i]
        line = raw.strip()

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
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(_clean_math_text(" ".join(math_lines)))
            _set_run_font(r, cn_font="宋体", en_font="Cambria Math", size_pt=10.5, italic=True)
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
                run_img.add_picture(str(img_file), width=Cm(14.5))

                if caption:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.space_before = Pt(2)
                    p_cap.paragraph_format.space_after = Pt(8)
                    _add_formatted_runs(p_cap, caption, cn_font="黑体", size_pt=9.5, base_bold=False)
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

        # Headings
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(10)
            _add_formatted_runs(p, line[2:].strip(), cn_font="黑体", size_pt=18.0, base_bold=True)
            i += 1
            continue

        if line.startswith("## "):
            heading_txt = line[3:].strip()
            in_references = "参考文献" in heading_txt
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, heading_txt, cn_font="黑体", size_pt=14.0, base_bold=True)
            i += 1
            continue

        if line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, line[4:].strip(), cn_font="黑体", size_pt=12.0, base_bold=True)
            i += 1
            continue

        if line.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, line[5:].strip(), cn_font="黑体", size_pt=11.0, base_bold=True)
            i += 1
            continue

        # Blockquote / disclaimer callout
        if line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(16)
            p.paragraph_format.right_indent = Pt(12)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.25
            _add_formatted_runs(p, line[2:].strip(), cn_font="楷体", size_pt=10.0)
            i += 1
            continue

        # References lines [1] ...
        if in_references or re.match(r"^\[\d+\]\s+", line):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(20)
            p.paragraph_format.first_line_indent = Pt(-20)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.25
            _add_formatted_runs(p, line, cn_font="宋体", size_pt=9.5)
            i += 1
            continue

        # Table caption line (**表 X ...** or 表 X ...)
        if re.match(r"^\*{0,2}表\s*\d+", line):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, line, cn_font="黑体", size_pt=9.5, base_bold=True)
            i += 1
            continue

        # Metadata / author line directly under H1
        if line.startswith("**课程名称") or line.startswith("**作者") or line.startswith("课程名称"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            _add_formatted_runs(p, line, cn_font="宋体", size_pt=10.5)
            i += 1
            continue

        # Regular body or bullet paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.35
        if line.startswith("- "):
            p.paragraph_format.left_indent = Pt(18)
            p.paragraph_format.first_line_indent = Pt(-10)
            _add_formatted_runs(p, f"• {line[2:].strip()}", cn_font="宋体", size_pt=10.5)
        elif line.startswith("**摘要**") or line.startswith("**关键词**") or line.startswith("**Abstract**") or line.startswith("**Keywords**"):
            _add_formatted_runs(p, line, cn_font="宋体", size_pt=10.0)
        else:
            p.paragraph_format.first_line_indent = Pt(21)
            _add_formatted_runs(p, line, cn_font="宋体", size_pt=10.5)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[paper] Built formatted Word document: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_docx()
