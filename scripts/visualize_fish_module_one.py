import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.fish_support import load_fish_support_batch
from models.prototypes.visual_prototype import VisualPrototypeModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize module-one outputs on FISH support data.")
    parser.add_argument("--fish-root", default="CDFSOD-benchmark/FISH")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--shot", type=int, default=1, choices=[1, 5, 10])
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="outputs/fish_module_one_vis")
    parser.add_argument("--topk-channels", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fish_root = _resolve_project_path(args.fish_root)
    output_dir = _resolve_project_path(args.output_dir) / f"{args.shot}_shot"
    output_dir.mkdir(parents=True, exist_ok=True)

    images, boxes, labels, metas = load_fish_support_batch(
        fish_root=str(fish_root),
        shot=args.shot,
        image_size=args.image_size,
    )

    module = VisualPrototypeModule(
        weights_path=str(_resolve_project_path(args.weights_path)),
        dinov2_repo_dir=str(_resolve_project_path(args.dinov2_repo_dir)),
        return_debug=True,
    ).to(args.device)
    module.eval()

    with torch.no_grad():
        prototypes, class_ids, debug_info = module(
            images.to(args.device),
            boxes.to(args.device),
            labels.to(args.device),
        )

    summary = {
        "shot": args.shot,
        "image_size": args.image_size,
        "dinov2_model_name": module.backbone.model_name,
        "prototypes_shape": list(prototypes.shape),
        "class_ids": class_ids.detach().cpu().tolist(),
        "decision_region_counts": debug_info["decision_region_counts"].detach().cpu().tolist(),
        "zentropy_debug_keys": sorted(debug_info.keys()),
        "spatial_zentropy_shape": _shape_or_none(debug_info, "spatial_zentropy"),
        "semantic_part_zentropy_shape": _shape_or_none(debug_info, "semantic_part_zentropy"),
        "instance_patch_zentropy_shape": _shape_or_none(debug_info, "instance_patch_zentropy"),
        "total_zentropy_shape": _shape_or_none(debug_info, "total_zentropy"),
        "semantic_part_labels_shape": _shape_or_none(debug_info, "semantic_part_labels"),
        "inner_importance_shape": _shape_or_none(debug_info, "inner_importance"),
        "outer_importance_shape": _shape_or_none(debug_info, "outer_importance"),
        "redundancy_penalty_shape": _shape_or_none(debug_info, "redundancy_penalty"),
        "output_dir": str(output_dir),
    }

    for index, meta in enumerate(metas):
        prefix = f"{index + 1:02d}_{Path(meta['image']['file_name']).stem}"
        original = Image.open(meta["path"]).convert("RGB")
        resized = original.resize((args.image_size, args.image_size))
        box = boxes[index].detach().cpu().tolist()

        _save_box_image(resized, box, output_dir / f"{prefix}_gt_box.jpg")
        _save_attention_overlay(
            resized,
            debug_info["attention_map"][index, 0].detach().cpu(),
            output_dir / f"{prefix}_attention_overlay.jpg",
        )
        _save_heatmap(
            debug_info["roi_attention"][index, 0].detach().cpu(),
            output_dir / f"{prefix}_roi_attention.png",
            scale=64,
        )
        _save_decision_regions(
            debug_info["attention_core_mask"][index, 0].detach().cpu(),
            debug_info["attention_boundary_mask"][index, 0].detach().cpu(),
            debug_info["attention_background_mask"][index, 0].detach().cpu(),
            output_dir / f"{prefix}_decision_regions.png",
            scale=64,
        )
        if "semantic_part_labels" in debug_info:
            _save_part_labels(
                debug_info["semantic_part_labels"][index].detach().cpu(),
                output_dir / f"{prefix}_semantic_parts.png",
                scale=64,
            )
        _save_channel_weights(
            debug_info["channel_weights"][index].detach().cpu(),
            output_dir / f"{prefix}_channel_weights.png",
        )
        _save_top_channel_maps(
            debug_info["roi_features"][index].detach().cpu(),
            debug_info["channel_weights"][index].detach().cpu(),
            output_dir,
            prefix,
            topk=args.topk_channels,
        )

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _resolve_project_path(path: str) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def _shape_or_none(debug_info: dict, key: str):
    value = debug_info.get(key)
    if value is None:
        return None
    return list(value.shape)


def _save_box_image(image: Image.Image, box, path: Path) -> None:
    draw = ImageDraw.Draw(image)
    draw.rectangle(box, outline=(255, 0, 0), width=4)
    draw.text((box[0], max(0, box[1] - 18)), "fish", fill=(255, 0, 0))
    image.save(path)


def _save_attention_overlay(image: Image.Image, attention: torch.Tensor, path: Path) -> None:
    heatmap = _tensor_to_heatmap(attention, image.size)
    overlay = Image.blend(image, heatmap, alpha=0.45)
    overlay.save(path)


def _save_heatmap(values: torch.Tensor, path: Path, scale: int = 32) -> None:
    height, width = values.shape
    image = _tensor_to_heatmap(values, (width * scale, height * scale))
    image.save(path)


def _save_decision_regions(
    core: torch.Tensor,
    boundary: torch.Tensor,
    background: torch.Tensor,
    path: Path,
    scale: int = 32,
) -> None:
    height, width = core.shape
    image = Image.new("RGB", (width, height), (0, 0, 0))
    pixels = image.load()
    for y in range(height):
        for x in range(width):
            if core[y, x] > 0:
                pixels[x, y] = (220, 30, 30)
            elif boundary[y, x] > 0:
                pixels[x, y] = (240, 190, 40)
            elif background[y, x] > 0:
                pixels[x, y] = (45, 95, 220)
    image = image.resize((width * scale, height * scale), Image.Resampling.NEAREST)
    image.save(path)


def _save_part_labels(labels: torch.Tensor, path: Path, scale: int = 32) -> None:
    palette = [
        (220, 60, 60),
        (60, 160, 220),
        (80, 190, 90),
        (230, 180, 50),
        (150, 90, 220),
    ]
    height, width = labels.shape
    image = Image.new("RGB", (width, height), (0, 0, 0))
    pixels = image.load()
    for y in range(height):
        for x in range(width):
            pixels[x, y] = palette[int(labels[y, x]) % len(palette)]
    image = image.resize((width * scale, height * scale), Image.Resampling.NEAREST)
    image.save(path)


def _save_channel_weights(weights: torch.Tensor, path: Path) -> None:
    width, height = 768, 220
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    weights = weights.clamp(0, 1)
    for x, weight in enumerate(weights.tolist()):
        bar_height = int(weight * (height - 30))
        color = (35, 110, 220) if weight < 0.5 else (220, 70, 45)
        draw.line([(x, height - 1), (x, height - 1 - bar_height)], fill=color)
    draw.text((8, 8), "channel weights: blue=low, red=high", fill=(0, 0, 0))
    image.save(path)


def _save_top_channel_maps(
    roi_features: torch.Tensor,
    weights: torch.Tensor,
    output_dir: Path,
    prefix: str,
    topk: int,
) -> None:
    top_indices = torch.topk(weights, k=min(topk, weights.numel())).indices.tolist()
    for rank, channel_index in enumerate(top_indices, start=1):
        channel_map = roi_features[channel_index]
        path = output_dir / f"{prefix}_top{rank:02d}_channel_{channel_index:03d}.png"
        _save_heatmap(channel_map, path, scale=64)


def _tensor_to_heatmap(values: torch.Tensor, size) -> Image.Image:
    values = values.float()
    values = (values - values.min()) / (values.max() - values.min() + 1e-6)
    values = values.clamp(0, 1)
    red = (values * 255).byte()
    green = ((1.0 - (values - 0.5).abs() * 2.0).clamp(0, 1) * 180).byte()
    blue = ((1.0 - values) * 255).byte()
    rgb = torch.stack([red, green, blue], dim=-1).numpy()
    image = Image.fromarray(rgb, mode="RGB")
    return image.resize(size, Image.Resampling.BILINEAR)


if __name__ == "__main__":
    main()
