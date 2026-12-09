# DINOv2 精简保留说明

本目录来自 DINOv2 官方仓库。当前项目只需要使用 DINOv2 ViT-B/14 作为冻结视觉特征提取器，因此不需要保留官方训练、评估、notebook、文档示例、Cell-DINO、Xray-DINO、DINO-Txt 等扩展内容。

## 当前项目必须保留

```text
hubconf.py
LICENSE
README.md
pyproject.toml
setup.cfg
setup.py
dinov2/
  __init__.py
  hub/
    __init__.py
    backbones.py
    utils.py
  layers/
    __init__.py
    attention.py
    block.py
    drop_path.py
    layer_scale.py
    mlp.py
    patch_embed.py
    swiglu_ffn.py
  models/
    __init__.py
    vision_transformer.py
```

这些文件用于：

- `torch.hub.load(..., "dinov2_vitb14", source="local")`
- 构建 ViT-B/14 模型结构
- 加载本项目的 `weights/dinov2_vitb14.pth`
- 执行冻结前向，输出 patch tokens / feature map

## 已经完成的精简

`hubconf.py` 已改为只导入：

```python
from dinov2.hub.backbones import dinov2_vitb14
```

这样可以避免加载我们不用的：

- classifier heads
- depth heads
- Cell-DINO
- Xray-DINO
- DINO-Txt
- register-token variants

## 可以删除的内容

以下内容当前项目不会使用：

```text
.github/
docs/
notebooks/
scripts/
dinov2/configs/
dinov2/data/
dinov2/distributed/
dinov2/eval/
dinov2/fsdp/
dinov2/logging/
dinov2/loss/
dinov2/run/
dinov2/thirdparty/
dinov2/train/
dinov2/utils/
dinov2/hub/cell_dino/
dinov2/hub/depth/
dinov2/hub/text/
dinov2/hub/xray_dino/
dinov2/hub/classifiers.py
dinov2/hub/depthers.py
dinov2/hub/dinotxt.py
requirements.txt
requirements-dev.txt
requirements-extras.txt
CODE_OF_CONDUCT.md
CONTRIBUTING.md
MODEL_CARD.md
LICENSE_CELL_DINO_CODE
LICENSE_CELL_DINO_MODELS
LICENSE_XRAY_DINO_MODEL
```

## 手动清理命令

当前会话的安全策略阻止了递归删除操作。如果需要物理删除这些文件，可在项目根目录手动执行：

```powershell
$root = "C:\Users\11698\Desktop\CME-code\dinov2-main"
$paths = @(
  ".github",
  "docs",
  "notebooks",
  "scripts",
  "dinov2\configs",
  "dinov2\data",
  "dinov2\distributed",
  "dinov2\eval",
  "dinov2\fsdp",
  "dinov2\logging",
  "dinov2\loss",
  "dinov2\run",
  "dinov2\thirdparty",
  "dinov2\train",
  "dinov2\utils",
  "dinov2\hub\cell_dino",
  "dinov2\hub\depth",
  "dinov2\hub\text",
  "dinov2\hub\xray_dino",
  "dinov2\hub\classifiers.py",
  "dinov2\hub\depthers.py",
  "dinov2\hub\dinotxt.py",
  "requirements.txt",
  "requirements-dev.txt",
  "requirements-extras.txt",
  "CODE_OF_CONDUCT.md",
  "CONTRIBUTING.md",
  "MODEL_CARD.md",
  "LICENSE_CELL_DINO_CODE",
  "LICENSE_CELL_DINO_MODELS",
  "LICENSE_XRAY_DINO_MODEL"
)

foreach ($rel in $paths) {
  $path = Join-Path $root $rel
  if (Test-Path -LiteralPath $path) {
    Remove-Item -LiteralPath $path -Recurse -Force
  }
}
```

## 运行时路径

模块一测试时使用：

```powershell
python scripts/test_fish_visual_prototype.py `
  --shot 1 `
  --dinov2-repo-dir dinov2-main
```
