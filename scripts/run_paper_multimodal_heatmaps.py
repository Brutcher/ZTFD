import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from PIL import Image, ImageDraw, ImageFont
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate paper-ready multimodal prototype heatmaps for multiple COCO classes. "
            "By default, it exports six classes with ten query images per class."
        )
    )
    parser.add_argument("--dataset-root", default="MS-COCO")
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument(
        "--variant-root",
        default="outputs/ztfd_final_ablation_5shot_seed8/full_ztfd",
        help="Directory containing checkpoints/, visual_prototypes/, and text_prototypes/ for the selected model.",
    )
    parser.add_argument("--visual-prototype", default=None)
    parser.add_argument("--text-prototype", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--category-ids", nargs="+", type=int, default=None)
    parser.add_argument("--category-names", nargs="+", default=None)
    parser.add_argument("--num-categories", type=int, default=6)
    parser.add_argument("--images-per-category", type=int, default=10)
    parser.add_argument("--query-split", default="novel_val")
    parser.add_argument("--query-annotation", default=None)
    parser.add_argument("--prototype-branch", choices=["fused", "visual_enhanced", "text_enhanced", "average"], default="fused")
    parser.add_argument(
        "--disable-text-guided-subprototypes",
        action="store_true",
        help="Disable text-guided role subprototype fusion when generating the heatmaps.",
    )
    parser.add_argument("--normalize", choices=["minmax", "positive"], default="minmax")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="outputs/paper_multimodal_heatmaps_5shot_seed8")
    parser.add_argument("--save-raw", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_project_path(args.dataset_root)
    output_root = resolve_project_path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    visual_path = resolve_optional_path(args.visual_prototype) or default_visual_path(args)
    text_path = resolve_optional_path(args.text_prototype) or default_text_path(args)
    checkpoint_path = resolve_optional_path(args.checkpoint) or default_checkpoint_path(args)
    query_annotation = resolve_query_annotation(dataset_root, args.query_split, args.query_annotation)

    require_path(dataset_root, "dataset root")
    require_path(visual_path, "visual prototype")
    require_path(text_path, "text prototype")
    require_path(checkpoint_path, "detector checkpoint")
    require_path(query_annotation, "query annotation")

    category_map = load_category_map(query_annotation)
    jobs = resolve_jobs(
        visual_path=visual_path,
        category_map=category_map,
        category_ids=args.category_ids,
        category_names=args.category_names,
        num_categories=args.num_categories,
    )
    if not jobs:
        raise ValueError("No categories selected for heatmap generation.")

    records = []
    for category_id, category_name in jobs:
        class_dir = output_root / f"{int(category_id):03d}_{sanitize_name(category_name)}"
        summary_path = class_dir / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"Skipping existing heatmaps for [{category_id}] {category_name}: {summary_path}")
        else:
            run_single_category(args, category_id, category_name, class_dir, visual_path, text_path, checkpoint_path, query_annotation)

        class_summary = load_class_summary(summary_path)
        contact_sheet = None
        if class_summary is not None and not args.dry_run:
            contact_sheet = build_contact_sheet(
                class_summary=class_summary,
                category_name=category_name,
                output_path=class_dir / f"{sanitize_name(category_name)}_contact_sheet.png",
                max_images=args.images_per_category,
            )
        records.append(
            {
                "category_id": int(category_id),
                "category_name": category_name,
                "output_dir": str(class_dir),
                "summary": str(summary_path),
                "contact_sheet": str(contact_sheet) if contact_sheet else None,
                "num_heatmaps": len(class_summary.get("heatmaps", [])) if class_summary else 0,
            }
        )

    payload = {
        "dataset_root": str(dataset_root),
        "query_annotation": str(query_annotation),
        "visual_prototype": str(visual_path),
        "text_prototype": str(text_path),
        "checkpoint": str(checkpoint_path),
        "prototype_branch": args.prototype_branch,
        "normalize": args.normalize,
        "alpha": args.alpha,
        "image_size": args.image_size,
        "num_categories": len(records),
        "images_per_category": args.images_per_category,
        "categories": records,
    }
    summary_path = output_root / "paper_multimodal_heatmaps_summary.json"
    index_path = output_root / "paper_multimodal_heatmaps_index.md"
    if not args.dry_run:
        summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        write_markdown_index(payload, index_path)
    print(json.dumps({"summary": str(summary_path), "index": str(index_path), "categories": records}, ensure_ascii=False, indent=2))


def run_single_category(
    args: argparse.Namespace,
    category_id: int,
    category_name: str,
    class_dir: Path,
    visual_path: Path,
    text_path: Path,
    checkpoint_path: Path,
    query_annotation: Path,
) -> None:
    command = [
        sys.executable,
        "scripts/multimodal_prototype_heatmap.py",
        "--dataset-root",
        args.dataset_root,
        "--visual-prototype",
        str(visual_path),
        "--text-prototype",
        str(text_path),
        "--checkpoint",
        str(checkpoint_path),
        "--category-id",
        str(category_id),
        "--query-split",
        args.query_split,
        "--query-annotation",
        str(query_annotation),
        "--max-query-images",
        str(args.images_per_category),
        "--weights-path",
        args.weights_path,
        "--dinov2-repo-dir",
        args.dinov2_repo_dir,
        "--image-size",
        str(args.image_size),
        "--prototype-branch",
        args.prototype_branch,
    ]
    if not args.disable_text_guided_subprototypes:
        command.append("--use-text-guided-subprototypes")
    command.extend(
        [
        "--alpha",
        str(args.alpha),
        "--normalize",
        args.normalize,
        "--output-dir",
        str(class_dir),
        "--device",
        args.device,
        ]
    )
    if args.save_raw:
        command.append("--save-raw")
    print(f"[{category_id}] {category_name}")
    print(" ".join(command))
    if not args.dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def resolve_jobs(
    visual_path: Path,
    category_map: dict[int, str],
    category_ids: Optional[Sequence[int]],
    category_names: Optional[Sequence[str]],
    num_categories: int,
) -> list[tuple[int, str]]:
    prototype_ids = load_prototype_class_ids(visual_path)
    available_ids = [category_id for category_id in prototype_ids if category_id in category_map]

    if category_ids:
        selected = [int(category_id) for category_id in category_ids]
    elif category_names:
        name_to_id = {name.lower(): category_id for category_id, name in category_map.items()}
        selected = []
        for name in category_names:
            key = name.lower()
            if key not in name_to_id:
                raise ValueError(f"Unknown category name {name!r}. Available names include: {list(category_map.values())[:20]}")
            selected.append(name_to_id[key])
    else:
        selected = available_ids[:num_categories]

    jobs = []
    seen = set()
    for category_id in selected:
        if category_id in seen:
            continue
        if category_id not in prototype_ids:
            raise ValueError(f"Category id {category_id} is not present in visual prototypes: {prototype_ids}")
        if category_id not in category_map:
            raise ValueError(f"Category id {category_id} is not present in query annotation categories.")
        seen.add(category_id)
        jobs.append((category_id, category_map[category_id]))
    return jobs


def load_prototype_class_ids(path: Path) -> list[int]:
    payload = load_checkpoint(path)
    if "class_ids" not in payload:
        raise KeyError(f"Prototype checkpoint has no class_ids: {path}")
    return [int(value) for value in payload["class_ids"].long().tolist()]


def build_contact_sheet(class_summary: dict, category_name: str, output_path: Path, max_images: int) -> Optional[Path]:
    heatmaps = class_summary.get("heatmaps", [])[:max_images]
    overlay_paths = [Path(item["overlay"]) for item in heatmaps if item.get("overlay")]
    overlay_paths = [path for path in overlay_paths if path.exists()]
    if not overlay_paths:
        return None

    thumb_size = 220
    label_h = 34
    cols = 5
    rows = (len(overlay_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_size, rows * (thumb_size + label_h) + label_h), "white")
    draw = ImageDraw.Draw(sheet)
    font = load_default_font()
    draw.text((8, 8), f"{category_name} - multimodal prototype heatmaps", fill=(0, 0, 0), font=font)

    for index, path in enumerate(overlay_paths):
        row = index // cols
        col = index % cols
        x = col * thumb_size
        y = label_h + row * (thumb_size + label_h)
        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_size, thumb_size), Image.BICUBIC)
        canvas = Image.new("RGB", (thumb_size, thumb_size), "white")
        paste_x = (thumb_size - image.width) // 2
        paste_y = (thumb_size - image.height) // 2
        canvas.paste(image, (paste_x, paste_y))
        sheet.paste(canvas, (x, y))
        draw.text((x + 6, y + thumb_size + 6), f"{index + 1:02d}", fill=(0, 0, 0), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def write_markdown_index(payload: dict, path: Path) -> None:
    lines = [
        "# Paper Multimodal Prototype Heatmaps",
        "",
        f"- Visual prototype: `{payload['visual_prototype']}`",
        f"- Text prototype: `{payload['text_prototype']}`",
        f"- Checkpoint: `{payload['checkpoint']}`",
        f"- Query annotation: `{payload['query_annotation']}`",
        f"- Prototype branch: `{payload['prototype_branch']}`",
        "",
    ]
    for item in payload["categories"]:
        lines.extend(
            [
                f"## {item['category_id']} - {item['category_name']}",
                "",
                f"- Output directory: `{item['output_dir']}`",
                f"- Summary: `{item['summary']}`",
                f"- Contact sheet: `{item['contact_sheet']}`",
                f"- Heatmaps: {item['num_heatmaps']}",
                "",
            ]
        )
        if item["contact_sheet"]:
            lines.extend([f"![{item['category_name']}]({item['contact_sheet']})", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def load_class_summary(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_category_map(annotation_path: Path) -> dict[int, str]:
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    return {int(item["id"]): item.get("name", str(item["id"])) for item in data.get("categories", [])}


def resolve_query_annotation(dataset_root: Path, query_split: str, explicit: Optional[str]) -> Path:
    if explicit:
        path = Path(explicit)
        return path if path.is_absolute() else resolve_project_path(path)
    aliases = {
        "novel_val": ["novel_val.json", "instances_val2017.json"],
        "val": ["instances_val2017.json", "novel_val.json"],
        "val2017": ["instances_val2017.json", "novel_val.json"],
        "train": ["instances_train2017.json"],
        "train2017": ["instances_train2017.json"],
    }
    for name in aliases.get(query_split.lower(), [f"{query_split}.json"]):
        path = dataset_root / "annotations" / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot resolve query annotation for split {query_split!r} under {dataset_root}")


def default_visual_path(args: argparse.Namespace) -> Path:
    root = resolve_project_path(args.variant_root)
    return root / "visual_prototypes" / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_visual_prototypes.pt"


def default_text_path(args: argparse.Namespace) -> Path:
    root = resolve_project_path(args.variant_root)
    return root / "text_prototypes" / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_text_prototypes.pt"


def default_checkpoint_path(args: argparse.Namespace) -> Path:
    root = resolve_project_path(args.variant_root)
    return root / "checkpoints" / f"dino_fsod_novel_{args.shot}shot_seed{args.seed}_epoch30.pt"


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_default_font():
    try:
        return ImageFont.truetype("arial.ttf", 18)
    except Exception:
        return ImageFont.load_default()


def sanitize_name(value: str) -> str:
    return value.lower().replace(" ", "_").replace("/", "_")


def resolve_optional_path(value: Optional[str]) -> Optional[Path]:
    if not value:
        return None
    return resolve_project_path(value)


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


if __name__ == "__main__":
    main()
