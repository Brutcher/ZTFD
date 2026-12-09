from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"
FALLBACK_PATH = ROOT / "论文编写" / "ZTFD_paper_draft_intro_citations.docx"

INTRO_PARAGRAPHS = [
    (
        "现实视觉系统需要在持续变化的开放环境中识别新类别目标，而这些类别往往缺少充足标注。例如，工业巡检、自动驾驶、遥感监测和医学影像分析中的目标类别会随场景、设备和任务需求不断变化，为每个新类别重新收集并标注大规模检测数据既昂贵又耗时。"
        "尽管现代检测器在充分监督设置下已经取得显著进展，DETR/DINO 类端到端检测器和实时检测器均表明，大规模标注数据、稳定的 query selection 以及高质量 decoder 表征对检测性能至关重要 [12,14,30]；当 novel classes 仅提供 1-shot、2-shot、5-shot 或少量标注实例时，模型需要从极少视觉证据中同时完成类别识别和精确定位。"
        "少样本目标检测（Few-Shot Object Detection, FSOD）正是面向这一低标注成本场景提出，其核心目标是在保留 base classes 检测能力的同时，利用少量 support examples 快速建立 novel classes 的检测能力 [2,3,4]。"
    ),
    (
        "现有少样本目标检测方法通常围绕“如何利用支持集信息”展开。一类方法通过元学习或微调策略，使检测器能够从少量样本中适应新类别；另一类方法则显式构建类别原型，将支持集图像中的目标特征压缩为类级表示，并利用原型指导查询图像中的候选目标分类。"
        "近期研究进一步说明，细粒度原型、测试时原型软标签和 foundation model 特征均能改善低样本类别适应，但它们对原型质量和 support-query 对齐关系仍然敏感 [1,2,5]。"
        "随着 CLIP、DINOv2 等 foundation model 展现出强大的视觉和语义表征能力，多模态原型方法进一步引入文本描述或类别名称，为新类别提供额外语义先验 [8,29]。相比单纯依赖视觉支持样本，视觉-文本原型能够在少样本条件下补充类别语义，缓解新类别样本不足带来的表示不稳定问题。"
    ),
    (
        "尽管如此，现有原型驱动的少样本检测方法仍存在三个关键不足。首先，视觉原型并不天然可靠。支持集样本数量极少，目标框内部仍可能包含背景、遮挡、边界噪声和域特有纹理，直接对 RoI 特征进行平均或聚类容易将无关通道写入类别原型，进而影响后续 query 匹配；近期关于鲁棒 FSOD 和细粒度原型蒸馏的研究也表明，类别混淆、局部外观变化和原型粒度不足会显著影响 novel 类检测稳定性 [3,4,5]。"
        "其次，文本原型也存在语义偏置。基于类别名或模板 prompt 得到的文本特征常常包含 “photo”“object”“shape”等通用语义方向，不同类别之间可能被公共文本成分拉近，降低细粒度区分能力；这一问题与词向量和句向量空间中的公共均值方向、主导方向现象一致 [27]。"
        "最后，许多方法仅在最终分类阶段使用原型，把原型视为后端分类器或相似度匹配对象，而没有让原型更早参与检测器的 query selection 与 decoder 内容初始化。已有 DETR 系列工作表明，query selection、匹配质量和 decoder 初始化会直接影响目标定位与分类质量 [12,14,30]，因此缺少类别先验的早期 queries 难以主动关注 novel 类目标区域。"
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
    heading_idx = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "1. Introduction")
    for offset, text in enumerate(INTRO_PARAGRAPHS, start=1):
        set_text(doc.paragraphs[heading_idx + offset], text)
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
