import argparse
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANDOC = Path(r"C:\Users\11698\anaconda3\Scripts\pandoc.exe")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the ZTFD Markdown draft to a Word DOCX with stable equations.")
    parser.add_argument("--input", default="论文编写/ZTFD_paper_draft.md")
    parser.add_argument("--output", default="论文编写/ZTFD_paper_draft.docx")
    parser.add_argument("--reference-doc", default="论文编写/ZTFD_reference_style.docx")
    parser.add_argument(
        "--word-stable-equations",
        action="store_true",
        help="Convert LaTeX equation environments to Pandoc display math with visible numbering before DOCX export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = resolve_path(args.input)
    output = resolve_path(args.output)
    reference_doc = resolve_path(args.reference_doc)
    if not source.exists():
        raise FileNotFoundError(source)
    if not PANDOC.exists():
        raise FileNotFoundError(f"Pandoc not found: {PANDOC}")

    create_reference_doc(reference_doc)
    output.parent.mkdir(parents=True, exist_ok=True)
    pandoc_source = source
    temp_source = None
    if args.word_stable_equations:
        temp_source = Path(tempfile.gettempdir()) / f"{source.stem}_word_stable_equations.md"
        temp_source.write_text(make_word_stable_equations(source.read_text(encoding="utf-8")), encoding="utf-8")
        pandoc_source = temp_source
    command = [
        str(PANDOC),
        str(pandoc_source),
        "--from",
        "markdown+tex_math_dollars+pipe_tables+raw_tex",
        "--to",
        "docx",
        "--reference-doc",
        str(reference_doc),
        "--wrap=none",
        "--standalone",
        "--output",
        str(output),
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    postprocess_docx(output)
    report = {
        "input": str(source),
        "output": str(output),
        "reference_doc": str(reference_doc),
        "math_object_count": count_omml_math(output),
        "word_stable_equations": args.word_stable_equations,
        "temporary_input": str(temp_source) if temp_source else None,
    }
    report_path = output.with_suffix(".conversion_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def make_word_stable_equations(text: str) -> str:
    """Rewrite numbered LaTeX equation blocks into Pandoc display math for DOCX.

    Pandoc's DOCX writer handles `$$...$$` as centered OMML display equations
    more reliably than raw LaTeX `equation` environments with `\tag` and
    `\label`. The visible numbering is kept inside the equation body.
    """

    pattern = re.compile(r"\\begin\{equation\}\s*(.*?)\\end\{equation\}", re.DOTALL)

    def replace(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        tag_match = re.search(r"\\tag\{([^}]+)\}", body)
        label_match = re.search(r"\\label\{([^}]+)\}", body)
        number = tag_match.group(1) if tag_match else None
        body = re.sub(r"\\tag\{[^}]+\}", "", body)
        body = re.sub(r"\\label\{[^}]+\}", "", body).strip()
        if number:
            body = f"{body}\n\\qquad({number})"
        elif label_match:
            body = body.strip()
        return f"$$\n{body}\n$$"

    return pattern.sub(replace, text)


def create_reference_doc(path: Path) -> None:
    doc = Document()
    section = doc.sections[0]
    section.start_type = WD_SECTION.NEW_PAGE
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)

    configure_heading(styles["Title"], "Times New Roman", "SimHei", 18, RGBColor(0, 0, 0), 0, 10, bold=True, center=True)
    configure_heading(styles["Heading 1"], "Times New Roman", "SimHei", 15, RGBColor(31, 77, 120), 14, 7, bold=True)
    configure_heading(styles["Heading 2"], "Times New Roman", "SimHei", 13, RGBColor(46, 116, 181), 12, 6, bold=True)
    configure_heading(styles["Heading 3"], "Times New Roman", "SimHei", 11.5, RGBColor(31, 77, 120), 8, 4, bold=True)

    for style_name in ["Body Text", "First Paragraph"]:
        if style_name in styles:
            style = styles[style_name]
        else:
            style = styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = normal
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
        style.font.size = Pt(10.5)
        style.paragraph_format.line_spacing = 1.15
        style.paragraph_format.space_after = Pt(6)

    for style_name in ["List Bullet", "List Number"]:
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
        style.font.size = Pt(10.5)
        style.paragraph_format.line_spacing = 1.15
        style.paragraph_format.space_after = Pt(4)

    table_style = styles["Table Grid"]
    table_style.font.name = "Times New Roman"
    table_style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    table_style.font.size = Pt(9)

    doc.save(path)


def configure_heading(style, latin_font: str, east_asia_font: str, size_pt: float, color: RGBColor, before_pt: int, after_pt: int, bold: bool, center: bool = False) -> None:
    style.font.name = latin_font
    style._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia_font)
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.color.rgb = color
    style.paragraph_format.space_before = Pt(before_pt)
    style.paragraph_format.space_after = Pt(after_pt)
    style.paragraph_format.keep_with_next = True
    if center:
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER


def postprocess_docx(path: Path) -> None:
    doc = Document(path)
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    for paragraph in doc.paragraphs:
        paragraph.paragraph_format.line_spacing = 1.15
        if paragraph.style.name.startswith("Heading"):
            paragraph.paragraph_format.keep_with_next = True
        for run in paragraph.runs:
            run.font.name = "Times New Roman"
            set_east_asia_font(run, "SimSun")

    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        set_table_cell_margins(table, top=80, bottom=80, start=80, end=80)
        for row in table.rows:
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_before = Pt(0)
                    paragraph.paragraph_format.space_after = Pt(2)
                    paragraph.paragraph_format.line_spacing = 1.05
                    for run in paragraph.runs:
                        run.font.size = Pt(8)
                        run.font.name = "Times New Roman"
                        set_east_asia_font(run, "SimSun")

    doc.save(path)


def set_east_asia_font(run, font_name: str) -> None:
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)


def set_table_cell_margins(table, top: int, bottom: int, start: int, end: int) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_cell_mar = tbl_pr.first_child_found_in("w:tblCellMar")
    if tbl_cell_mar is None:
        tbl_cell_mar = OxmlElement("w:tblCellMar")
        tbl_pr.append(tbl_cell_mar)
    for tag, value in (("top", top), ("bottom", bottom), ("start", start), ("end", end)):
        node = tbl_cell_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tbl_cell_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def count_omml_math(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        document_xml = archive.read("word/document.xml").decode("utf-8", errors="ignore")
    return document_xml.count("<m:oMath") + document_xml.count("<m:oMathPara")


def resolve_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
