from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "论文编写" / "ZTFD_paper_draft.docx"
FALLBACK_PATH = ROOT / "论文编写" / "ZTFD_paper_draft_abstract_checked.docx"

NEW_ABSTRACT = (
    "本文旨在提升少样本目标检测中新类别原型的可靠性和检测解码阶段的类别感知能力。"
    "现有方法通常从少量支持样本中直接构建视觉原型，容易受到背景、边界噪声和类内偶然外观影响；"
    "同时，类别文本原型中存在通用语义方向，且原型多被限制在最终分类阶段使用。"
    "为解决上述问题，本文提出 ZTFD（Z-Entropy and Text-Purified Fused Prototypes for Few-Shot Object Detection）。"
    "该方法首先利用 DINOv2 视觉基础模型提取支持集感兴趣区域（region of interest, RoI）特征，"
    "并将通道筛选建模为基于区域、部件和实例一致性的 Z-Entropy 决策问题，以获得稳定、前景相关且低冗余的视觉原型；"
    "随后，基于六个语义视角构建类别文本描述，并通过 Contrastive Language-Image Pre-training（CLIP）文本编码、"
    "全局去中心化和主成分去偏获得更具判别性的文本原型。"
    "在此基础上，ZTFD 以文本原型作为语义查询，对同类视觉子原型进行软选择和门控融合，形成文本指导的视觉融合原型，"
    "并将其用于查询选择、查询内容增强和原型相似度分类。"
    "Microsoft Common Objects in Context（MS-COCO）少样本新类别划分实验表明，ZTFD 在 1/2/5/10-shot 设置下分别取得 "
    "16.2、24.4、29.2 和 32.5 的平均精度（mean average precision, mAP），其中 1-shot 和 2-shot 相比当前最强对比方法分别提升 "
    "3.3 和 6.9 个百分点；在 5-shot 消融实验中，完整模型达到 33.4 mAP、47.8 AP50 和 34.7 AP75，其中 AP50 和 AP75 分别表示"
    "交并比阈值为 0.50 和 0.75 时的平均精度。"
    "去除 Z-Entropy 视觉净化、文本指导视觉融合和深层查询引导后，mAP 分别降至 25.0、30.5 和 26.6。"
    "实验结果表明，视觉原型净化、文本原型去偏和原型驱动解码能够共同提升少样本新类别检测性能，尤其在支持样本极少的场景下更为有效。"
)


def update(path: Path, save_path: Path) -> None:
    doc = Document(str(path))
    if len(doc.paragraphs) < 3 or doc.paragraphs[1].text.strip() != "摘要":
        raise RuntimeError("Could not locate abstract at the expected position.")
    paragraph = doc.paragraphs[2]
    style = paragraph.style
    paragraph.clear()
    paragraph.style = style
    run = paragraph.add_run(NEW_ABSTRACT)
    run.font.name = "SimSun"
    run.font.size = Pt(10.5)
    doc.save(str(save_path))


def main() -> None:
    try:
        update(DOCX_PATH, DOCX_PATH)
        print(DOCX_PATH)
    except PermissionError:
        update(DOCX_PATH, FALLBACK_PATH)
        print(FALLBACK_PATH)


if __name__ == "__main__":
    main()
