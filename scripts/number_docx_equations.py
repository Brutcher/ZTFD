from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"
BACKUP_PATH = ROOT / "论文编写" / "ZTFD_paper_draft_before_equation_numbering.docx"
FALLBACK_PATH = ROOT / "论文编写" / "ZTFD_paper_draft_equation_numbered.docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
}

for prefix, uri in NS.items():
    ET.register_namespace(prefix, uri)


def qn(prefix: str, tag: str) -> str:
    return f"{{{NS[prefix]}}}{tag}"


def paragraph_text(paragraph: ET.Element) -> str:
    return "".join(t.text or "" for t in paragraph.findall(".//w:t", NS))


def has_display_math(paragraph: ET.Element) -> bool:
    return paragraph.find("m:oMathPara", NS) is not None


def already_numbered(paragraph: ET.Element) -> bool:
    text = paragraph_text(paragraph).strip()
    return text.startswith("(") and text.endswith(")") or any(f"({i})" in text for i in range(1, 100))


def make_number_run(number: int) -> ET.Element:
    run = ET.Element(qn("w", "r"))
    tab = ET.SubElement(run, qn("w", "tab"))
    tab.tail = None
    text = ET.SubElement(run, qn("w", "t"))
    text.text = f"({number})"
    return run


def add_right_tab_stop(paragraph: ET.Element) -> None:
    ppr = paragraph.find("w:pPr", NS)
    if ppr is None:
        ppr = ET.Element(qn("w", "pPr"))
        paragraph.insert(0, ppr)
    tabs = ppr.find("w:tabs", NS)
    if tabs is None:
        tabs = ET.SubElement(ppr, qn("w", "tabs"))
    tab = ET.SubElement(tabs, qn("w", "tab"))
    tab.set(qn("w", "val"), "right")
    # 6.5 inch usable width from 1 inch margins on US Letter: 9360 twips.
    tab.set(qn("w", "pos"), "9360")


def number_document_xml(xml_path: Path) -> int:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("word/document.xml has no body.")

    count = 0
    for paragraph in body.iter(qn("w", "p")):
        if not has_display_math(paragraph):
            continue
        if already_numbered(paragraph):
            continue
        count += 1
        add_right_tab_stop(paragraph)
        paragraph.append(make_number_run(count))

    tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    return count


def repack_docx(src: Path, dst: Path) -> int:
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with zipfile.ZipFile(src, "r") as archive:
            archive.extractall(tmp)
        count = number_document_xml(tmp / "word" / "document.xml")
        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in tmp.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(tmp).as_posix())
    return count


def main() -> None:
    if not BACKUP_PATH.exists():
        shutil.copy2(DOCX_PATH, BACKUP_PATH)

    try:
        count = repack_docx(DOCX_PATH, DOCX_PATH)
        output = DOCX_PATH
    except PermissionError:
        count = repack_docx(DOCX_PATH, FALLBACK_PATH)
        output = FALLBACK_PATH

    print(output)
    print(f"numbered_equations={count}")


if __name__ == "__main__":
    main()
