from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"
FALLBACK_PATH = ROOT / "论文编写" / "ZTFD_paper_draft_abstract_200.docx"

ABSTRACT = (
    "本文旨在提升少样本检测中新类别原型可靠性。提出 ZTFD（Z-Entropy and Text-Purified Fused Prototypes for Few-Shot Object Detection），"
    "通过视觉净化、文本去偏和融合原型，引导查询与分类。在 MS-COCO 上，1/2/5/10-shot 平均精度为 16.2/24.4/29.2/32.5。"
    "ZTFD 提升低样本新类别检测性能。"
)


def update(save_path: Path) -> None:
    doc = Document(str(DOCX_PATH))
    if doc.paragraphs[1].text.strip() != "摘要":
        raise RuntimeError("Could not locate abstract heading.")
    paragraph = doc.paragraphs[2]
    style = paragraph.style
    paragraph.clear()
    paragraph.style = style
    run = paragraph.add_run(ABSTRACT)
    run.font.name = "SimSun"
    run.font.size = Pt(10.5)
    doc.save(str(save_path))


def main() -> None:
    try:
        update(DOCX_PATH)
        print(DOCX_PATH)
    except PermissionError:
        update(FALLBACK_PATH)
        print(FALLBACK_PATH)
    print(f"abstract_length={len(ABSTRACT)}")


if __name__ == "__main__":
    main()
