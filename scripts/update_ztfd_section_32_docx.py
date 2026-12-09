from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"
FALLBACK_DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft_section32_updated.docx"

SECTION_32_PARAGRAPHS = [
    (
        "ZTFD 的整体框架如 Fig. 1 所示，主要由三个组成部分构成：prototype construction、prototype fusion 和 "
        "prototype-guided detection。该设计对应本文的核心思想：先分别构建可靠的视觉原型和文本原型，再利用文本语义对视觉证据"
        "进行筛选与融合，最后将融合原型作为主动类别先验注入 DINO 检测过程，而不是仅在末端分类阶段使用原型。"
    ),
    (
        "在 prototype construction 阶段，ZTFD 从 support set 和类别文本描述两条路径构建初始类别先验。视觉路径以 K-shot support images "
        "及其 ground-truth boxes 为输入，冻结的 DINOv2 backbone 提取 dense feature map 和 self-attention map，RoIAlign 将目标区域"
        "对齐为固定尺寸的 RoI features。随后，Z-Entropy visual purification 根据 attention-guided margin/core 区域和通道稳定性筛选"
        "前景相关、低冗余的视觉证据，并进一步聚合为视觉子原型集合和类别视觉原型 P_vis。文本路径则从 shape、parts、texture、"
        "surface detail、function 和 discriminative cues 等语义视角构建类别描述，经过冻结的 CLIP text encoder 编码后，通过 "
        "global de-centering 和 PCA component removal 去除通用文本方向，得到文本净化后的文本原型 P_txt。因此，prototype construction "
        "并不是简单地从 support images 中取均值特征，而是在视觉和文本两个模态上分别降低原型噪声。"
    ),
    (
        "在 prototype fusion 阶段，ZTFD 使用文本原型对同类视觉子原型进行语义打分。具体而言，P_txt 作为语义查询，与视觉子原型"
        "计算相似度并经过 softmax 得到 semantic scores，从而为不同视觉子原型分配权重。高权重子原型表示更符合类别文本描述的视觉模式，"
        "低权重子原型则通常对应弱相关姿态、背景干扰或偶然局部响应。随后，模型根据门控机制在原始视觉原型 Z_vis^n 和文本筛选后的视觉上下文 "
        "H_vis^{txt,n} 之间进行自适应平衡，得到文本指导的视觉融合原型 P_TGV^n。该过程保持了 support visual evidence 的主体地位，"
        "同时利用文本语义强化类别区分线索，使融合原型比单一视觉原型或直接文本-视觉平均更适合少样本检测。"
    ),
    (
        "在 prototype-guided detection 阶段，P_TGV 被用于引导 query image 的检测解码。查询图像经 DINO encoder 得到 encoder tokens 后，"
        "ZTFD 计算 tokens 与 P_TGV 的余弦相似度，并将该相似度作为 prototype-guided score 参与 top-k query selection，使候选 queries "
        "更倾向于覆盖 novel-class 相关区域。被选中的 queries 进入 decoder 前，P_TGV 进一步用于增强 content query，使解码过程从一开始"
        "就包含类别感知的原型先验。最终，decoder 输出的 object features 与 P_TGV 进行 query-prototype similarity classification，"
        "同时由检测头完成边界框回归。由此，ZTFD 将融合原型从静态分类中心扩展为贯穿 query selection、content enhancement 和 final classification "
        "的主动检测先验。"
    ),
]

FIG1_CAPTION = (
    "Fig. 1. Overall framework of ZTFD. The framework consists of three components: prototype construction, prototype fusion, "
    "and prototype-guided detection. Prototype construction builds purified visual subprototypes from K-shot support images "
    "using DINOv2, RoIAlign, and Z-Entropy visual purification, while constructing text-purified prototypes from multi-view "
    "category descriptions through CLIP encoding, de-centering, and PCA debiasing. Prototype fusion uses text semantics to "
    "score and gate visual subprototypes, producing the text-guided visual fused prototype P_TGV. Prototype-guided detection "
    "injects P_TGV into DINO query selection, content query enhancement, and query-prototype classification."
)


def set_paragraph_text(paragraph, text: str, font_name: str = "SimSun", size_pt: float = 10.5) -> None:
    style = paragraph.style
    paragraph.clear()
    paragraph.style = style
    run = paragraph.add_run(text)
    run.font.name = font_name
    run.font.size = Pt(size_pt)


def insert_after(paragraph, text: str):
    new_para = paragraph._parent.add_paragraph()
    paragraph._p.addnext(new_para._p)
    set_paragraph_text(new_para, text)
    return new_para


def main() -> None:
    doc = Document(str(DOCX_PATH))
    paragraphs = doc.paragraphs

    start = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "3.2 Overall framework of ZTFD")
    fig_caption_idx = next(i for i, p in enumerate(paragraphs) if p.text.strip().startswith("Fig. 1. Overall framework of ZTFD."))

    # Remove old 3.2 text paragraphs between heading and figure/caption area.
    old_text_indices = [
        i
        for i in range(start + 1, fig_caption_idx)
        if paragraphs[i].text.strip()
        and not paragraphs[i].text.strip().startswith("Fig. 1.")
    ]

    if not old_text_indices:
        raise RuntimeError("No old section 3.2 paragraphs found.")

    set_paragraph_text(paragraphs[old_text_indices[0]], SECTION_32_PARAGRAPHS[0])
    anchor = paragraphs[old_text_indices[0]]

    # Blank/delete remaining old text paragraphs by removing XML nodes.
    for idx in reversed(old_text_indices[1:]):
        p = paragraphs[idx]._element
        p.getparent().remove(p)

    for text in SECTION_32_PARAGRAPHS[1:]:
        anchor = insert_after(anchor, text)

    # Refresh document object after XML edits.
    save_path = DOCX_PATH
    try:
        doc.save(str(save_path))
    except PermissionError:
        save_path = FALLBACK_DOCX_PATH
        doc.save(str(save_path))

    doc = Document(str(save_path))
    cap = next(p for p in doc.paragraphs if p.text.strip().startswith("Fig. 1. Overall framework of ZTFD."))
    set_paragraph_text(cap, FIG1_CAPTION, font_name="Times New Roman", size_pt=9)
    doc.save(str(save_path))
    print(save_path)


if __name__ == "__main__":
    main()
