from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"
FIG_DIR = ROOT / "论文编写" / "figures"
FRAMEWORK = FIG_DIR / "framework.png"
HEATMAP = FIG_DIR / "hotmap.png"

FIG1_CAPTION = (
    "Fig. 1. Overall framework of ZTFD. The training stage constructs reliable category priors from two complementary "
    "sources: the visual stream extracts support RoI features, performs Z-Entropy visual purification, and aggregates "
    "role subprototypes; the text stream builds text-purified prototypes from multi-view category descriptions through "
    "CLIP encoding, global de-centering, and PCA debiasing. The text prototype then guides the selection and calibration "
    "of visual subprototypes to obtain P_TGV, which is injected into DINO for prototype-guided query selection, content "
    "query enhancement, and query-prototype classification."
)

SECTION_44_TEXT = "4.4 Qualitative visualization"

HEATMAP_TEXT = (
    "为进一步分析文本指导视觉融合原型在检测过程中的作用，本文可视化 query image 与多模态原型之间的响应热力图，如 Fig. 2 所示。"
    "热力图展示了 P_TGV 与图像区域特征之间的相似度分布，颜色越强表示该区域与当前类别原型越一致。可以观察到，融合原型的响应主要集中在"
    "目标主体及其具有判别性的局部区域，而不是均匀扩散到背景或上下文纹理。这说明文本净化后的类别语义能够对视觉子原型进行有效筛选，"
    "使最终原型更倾向于突出形状、部件和类别区分线索。同时，热力图中的高响应区域与最终检测框具有较好的一致性，进一步说明 P_TGV "
    "不仅作为分类中心存在，也能够在 query selection 和 decoder 阶段为 novel-class object localization 提供有效先验。"
)

FIG2_CAPTION = (
    "Fig. 2. Qualitative visualization of multimodal prototype heatmaps. Each example shows the response between the "
    "query image and the text-guided visual prototype P_TGV. Stronger responses indicate regions that are more consistent "
    "with the purified multimodal category prior. The heatmaps show that ZTFD concentrates on foreground objects and "
    "discriminative local regions, supporting the role of P_TGV in prototype-guided query selection, content enhancement, "
    "and final prototype-based classification."
)


def find_paragraph(doc: Document, predicate) -> int:
    for i, paragraph in enumerate(doc.paragraphs):
        if predicate(paragraph.text.strip()):
            return i
    raise RuntimeError("Could not find target paragraph.")


def insert_paragraph_after(paragraph, text: str = "", style=None):
    new_para = paragraph._parent.add_paragraph(text, style=style)
    paragraph._p.addnext(new_para._p)
    return new_para


def insert_picture_after(paragraph, image_path: Path, width_inches: float):
    pic_para = paragraph._parent.add_paragraph()
    pic_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = pic_para.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    paragraph._p.addnext(pic_para._p)
    return pic_para


def format_body(paragraph):
    paragraph.paragraph_format.first_line_indent = Inches(0.0)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.15
    for run in paragraph.runs:
        run.font.name = "SimSun"
        run.font.size = Pt(10.5)


def format_caption(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(9)
    paragraph.paragraph_format.keep_together = True
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(9)
        run.italic = False


def format_heading(paragraph):
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)
        run.bold = True
    paragraph.paragraph_format.space_before = Pt(12)
    paragraph.paragraph_format.space_after = Pt(6)


def ensure_not_already_inserted(doc: Document) -> None:
    existing = "\n".join(p.text for p in doc.paragraphs)
    if "Fig. 1. Overall framework of ZTFD." in existing or "Fig. 2. Qualitative visualization of multimodal prototype heatmaps." in existing:
        raise RuntimeError("Figure captions already exist in the DOCX; refusing to insert duplicates.")


def main() -> None:
    if not DOCX_PATH.exists():
        raise FileNotFoundError(DOCX_PATH)
    if not FRAMEWORK.exists():
        raise FileNotFoundError(FRAMEWORK)
    if not HEATMAP.exists():
        raise FileNotFoundError(HEATMAP)

    doc = Document(str(DOCX_PATH))
    ensure_not_already_inserted(doc)

    # Insert Fig. 1 after the framework overview paragraph in Section 3.2.
    overview_idx = find_paragraph(
        doc,
        lambda text: text.startswith("在 text-guided visual prototype stream 中")
        and "DINO 的 object queries" in text,
    )
    overview_para = doc.paragraphs[overview_idx]
    fig1 = insert_picture_after(overview_para, FRAMEWORK, width_inches=6.45)
    cap1 = insert_paragraph_after(fig1, FIG1_CAPTION)
    format_caption(cap1)

    # Insert qualitative visualization before References.
    ref_idx = find_paragraph(doc, lambda text: text == "References" or text == "## References")
    ref_para = doc.paragraphs[ref_idx]

    heading = ref_para.insert_paragraph_before(SECTION_44_TEXT)
    try:
        heading.style = "Heading 3"
    except Exception:
        pass
    format_heading(heading)

    body = ref_para.insert_paragraph_before(HEATMAP_TEXT)
    format_body(body)

    fig2 = ref_para.insert_paragraph_before("")
    fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fig2.add_run().add_picture(str(HEATMAP), width=Inches(6.2))

    cap2 = ref_para.insert_paragraph_before(FIG2_CAPTION)
    format_caption(cap2)

    doc.save(str(DOCX_PATH))
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
