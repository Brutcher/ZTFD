from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"
FALLBACK_PATH = ROOT / "论文编写" / "ZTFD_paper_draft_intro_method_updated.docx"

NEW_PARAGRAPHS = [
    (
        "为克服上述限制，本文提出 ZTFD，即 Z-Entropy and Text-Purified Fused Prototypes for Few-Shot Object Detection。"
        "与将原型仅视为分类权重或后端匹配模板的做法不同，ZTFD 将原型建模为可贯穿检测流程的类别先验，并围绕“原型如何被可靠构建”和“原型如何参与检测解码”两个问题展开。"
        "具体而言，在视觉侧，ZTFD 基于 DINOv2 提取支持集目标区域的稠密 RoI 特征，并利用 attention-guided core、boundary 和 background 区域构建决策信息系统；"
        "随后通过多粒度 Z-Entropy 度量通道在空间区域、语义部件和实例层面的不确定性，以抑制背景响应、偶然激活和冗余通道。"
        "在文本侧，ZTFD 不再依赖单一类别名称或固定 prompt，而是从形状、部件、纹理、表面细节、功能语义和类别区分线索六个视角构建文本描述，"
        "并通过 CLIP 文本编码、全局去中心化和 PCA 主成分去偏削弱共享语言方向，从而形成更具判别性的文本原型。"
    ),
    (
        "在多模态原型交互过程中，ZTFD 并不对视觉原型和文本原型进行直接拼接或平均。"
        "相反，文本原型被用作语义查询，对同类视觉子原型进行选择、加权和校准，使最终原型仍以支持集视觉证据为主体，同时吸收文本描述所提供的类别结构和区分性线索。"
        "所得文本指导的视觉融合原型随后被注入 DINO 检测流程：在 encoder token ranking 中提供类别相关的 query selection 信号，"
        "在 decoder 中增强 content query 的类别感知能力，并在分类阶段通过 query feature 与融合原型之间的余弦相似度生成类别预测。"
        "因此，ZTFD 将原型从静态分类中心扩展为参与查询生成、解码初始化和分类决策的主动语义先验。"
    ),
    (
        "本文在 MS-COCO 少样本目标检测基准上系统评估 ZTFD。实验覆盖多个 shot 设置，并与近期少样本目标检测方法进行比较。"
        "结果表明，ZTFD 在低样本场景下取得稳定优势，验证了可靠视觉净化、文本原型去偏和文本指导视觉融合原型对 novel-class detection 的有效性。"
        "进一步的消融实验从 Z-Entropy visual purification、text purification、text-guided visual fusion、query guidance 和 prototype similarity classification 等方面分析各组件贡献，"
        "表明性能提升来自原型构建质量和原型引导解码机制的共同作用。"
    ),
]


def set_text(paragraph, text: str) -> None:
    style = paragraph.style
    paragraph.clear()
    paragraph.style = style
    run = paragraph.add_run(text)
    run.font.name = "SimSun"
    run.font.size = Pt(10.5)


def update(save_path: Path) -> None:
    doc = Document(str(DOCX_PATH))
    start = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "1. Introduction")
    # Paragraphs 4-6 inside the Introduction section are the selected method-summary block.
    for offset, text in zip((4, 5, 6), NEW_PARAGRAPHS):
        set_text(doc.paragraphs[start + offset], text)
    doc.save(str(save_path))


def main() -> None:
    try:
        update(DOCX_PATH)
        print(DOCX_PATH)
    except PermissionError:
        update(FALLBACK_PATH)
        print(FALLBACK_PATH)


if __name__ == "__main__":
    main()
