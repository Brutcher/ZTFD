from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"

NEW_ABSTRACT = (
    "少样本目标检测旨在利用极少量标注样本完成新类别目标的识别与定位，但支持集视觉特征容易受到背景、边界和类内偶然外观的污染，"
    "文本原型也常包含跨类别共享的通用语义方向；同时，现有原型方法多将原型作为最终分类中心，难以在查询生成和解码早期主动引导检测器。"
    "为此，本文提出 ZTFD，即一种面向少样本目标检测的 Z-Entropy and Text-Purified Fused Prototypes 框架。"
    "ZTFD 首先利用 DINOv2 提取支持集 RoI 特征，并将通道选择建模为基于区域、部件和实例一致性的 Z-Entropy 决策问题，"
    "以筛选稳定、前景相关且低冗余的视觉证据；随后，从形状、部件、纹理、表面细节、功能语义和类别区分线索六个视角构建文本描述，"
    "并通过 CLIP 编码、全局去中心化和 PCA 主成分去偏获得更具判别性的文本原型。"
    "在原型融合阶段，ZTFD 以文本原型作为语义 Query 对同类视觉子原型进行软选择和校准，形成以支持集视觉证据为主体的文本指导视觉融合原型，"
    "并将其注入 DINO 的 query selection、content query enhancement 和 query-prototype cosine classification。"
    "MS-COCO novel split 实验表明，ZTFD 在 1/2/5/10-shot 设置下分别取得 16.2、24.4、29.2 和 32.5 mAP，"
    "其中 1-shot 和 2-shot 较当前最强对比方法分别提升 3.3 和 6.9 个百分点；在 5-shot 消融实验中，完整模型达到 33.4 mAP、47.8 AP50 和 34.7 AP75，"
    "而移除 Z-Entropy 视觉净化、文本指导视觉融合和深层 query 引导后 mAP 分别降至 25.0、30.5 和 26.6。"
    "上述结果表明，可靠的视觉净化、文本去偏和原型驱动解码能够有效提升低样本新类别检测性能。"
)


def main() -> None:
    doc = Document(str(DOCX_PATH))
    if len(doc.paragraphs) < 3 or doc.paragraphs[1].text.strip() != "摘要":
        raise RuntimeError("Could not locate abstract paragraph at the expected position.")

    para = doc.paragraphs[2]
    style = para.style
    para.clear()
    para.style = style
    run = para.add_run(NEW_ABSTRACT)
    run.font.name = "SimSun"
    run.font.size = Pt(10.5)

    doc.save(str(DOCX_PATH))
    print(DOCX_PATH)
    print(f"abstract_length={len(NEW_ABSTRACT)}")


if __name__ == "__main__":
    main()
