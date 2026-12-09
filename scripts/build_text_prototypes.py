import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cdfsod_support import CDFSODSupportSet
from models.prototypes.text_prototype import (
    InstanceDescriptions,
    QwenVLDescriptionGenerator,
    TextPrototypeModule,
    build_cdfsod_category_records,
    load_description_cache,
    normalize_category_name,
    save_description_cache,
    save_structured_description_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build module-two text prototypes from CDFSOD category names.")
    parser.add_argument("--dataset-root", default="CDFSOD-benchmark/FISH")
    parser.add_argument("--split", default="1_shot")
    parser.add_argument("--qwen-model-path", default="Qwen3-VL-4B-Instruct")
    parser.add_argument("--description-cache", default=None)
    parser.add_argument("--description-report", default=None)
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument(
        "--source",
        default="category",
        choices=["category", "support_crops"],
        help="category uses CDFSOD category/folder names; support_crops optionally calls QwenVL.",
    )
    parser.add_argument("--skip-vlm", action="store_true", help="Use class-name descriptions when source=support_crops.")
    parser.add_argument(
        "--description-style",
        choices=["six_view", "class_name"],
        default="six_view",
        help="six_view uses the multi-view visual descriptions; class_name uses a single simple category prompt.",
    )
    parser.add_argument("--clip-model-name", default="ViT-B-16")
    parser.add_argument(
        "--clip-pretrained",
        default="openclip/vit_base_patch16_clip_224.openai/open_clip_pytorch_model.bin",
    )
    parser.add_argument("--pca-components", type=int, default=1)
    parser.add_argument("--disable-global-decentering", action="store_true")
    parser.add_argument("--output", default="outputs/text_prototypes/fish_1shot_text_prototypes.pt")
    parser.add_argument("--summary", default=None)
    parser.add_argument("--crop-padding", type=float, default=0.08)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = _resolve_project_path(args.dataset_root)
    output_path = _resolve_project_path(args.output)
    clip_pretrained = _resolve_project_path(args.clip_pretrained)
    description_cache = _resolve_project_path(
        args.description_cache
        or f"outputs/text_prototypes/{dataset_root.name}_{args.split}_descriptions.json"
    )
    description_report = _resolve_project_path(
        args.description_report
        or f"outputs/text_descriptions/{dataset_root.name}_{args.split}_{args.source}_descriptions_by_sample.json"
    )
    summary_path = _resolve_project_path(
        args.summary
        or str(output_path.with_suffix(".summary.json"))
    )

    _require_path(dataset_root, "dataset root")

    if args.reuse_cache and description_cache.exists():
        records = load_description_cache(str(description_cache))
    else:
        records = generate_descriptions(args, dataset_root)
        save_description_cache(records, str(description_cache))
        save_structured_description_report(
            records,
            str(description_report),
            source=args.source,
            split=args.split,
            dataset_root=str(dataset_root),
        )

    module = TextPrototypeModule(
        clip_model_name=args.clip_model_name,
        clip_pretrained=str(clip_pretrained),
        pca_components=args.pca_components,
        use_global_decentering=not args.disable_global_decentering,
    )
    module.eval()

    with torch.no_grad():
        prototypes, class_ids, debug = module(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prototypes": prototypes.detach().cpu(),
            "class_ids": class_ids.detach().cpu(),
            "role_text_prototypes": debug.get("role_text_prototypes", torch.empty(0)).detach().cpu(),
            "role_text_class_ids": debug.get("role_text_class_ids", torch.empty(0, dtype=torch.long)).detach().cpu(),
            "description_cache": str(description_cache),
            "description_report": str(description_report),
            "clip_model_name": args.clip_model_name,
            "clip_pretrained": str(clip_pretrained),
            "pca_components": args.pca_components,
            "use_global_decentering": not args.disable_global_decentering,
            "description_style": args.description_style,
        },
        output_path,
    )

    summary = {
        "dataset_root": str(dataset_root),
        "split": args.split,
        "description_cache": str(description_cache),
        "description_report": str(description_report),
        "output": str(output_path),
        "clip_pretrained": str(clip_pretrained),
        "num_instances": len(records),
        "num_texts": len(debug["texts"]),
        "prototype_shape": list(prototypes.shape),
        "role_text_prototype_shape": list(debug.get("role_text_prototypes", torch.empty(0)).shape),
        "class_ids": class_ids.detach().cpu().tolist(),
        "source": args.source,
        "description_style": args.description_style,
        "use_global_decentering": not args.disable_global_decentering,
        "pca_components": args.pca_components,
        "categories": _category_summary(records),
        "sample_descriptions": [
            {
                "category": record.category_name,
                "file_name": record.file_name,
                "descriptions": record.descriptions,
            }
            for record in records[:3]
        ],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def generate_descriptions(args: argparse.Namespace, dataset_root: Path):
    if args.source == "category":
        records = build_cdfsod_category_records(str(dataset_root), split=args.split)
        return apply_description_style(records, args.description_style)

    support = CDFSODSupportSet(str(dataset_root), split=args.split)
    generator = None
    if not args.skip_vlm and args.description_style == "six_view":
        generator = QwenVLDescriptionGenerator(
            model_path=str(_resolve_project_path(args.qwen_model_path)),
            max_new_tokens=args.max_new_tokens,
        )

    records = []
    for instance, crop in support.iter_crops(padding=args.crop_padding):
        if args.description_style == "class_name":
            descriptions = class_name_descriptions(instance.category_name)
        elif generator is None:
            from models.prototypes.text_prototype import fallback_descriptions

            descriptions = fallback_descriptions(instance.category_name)
        else:
            descriptions = generator.generate(crop, instance.category_name)

        records.append(
            InstanceDescriptions(
                dataset=instance.dataset,
                image_id=instance.image_id,
                annotation_id=instance.annotation_id,
                category_id=instance.category_id,
                category_name=instance.category_name,
                file_name=instance.file_name,
                descriptions=descriptions,
            )
        )

    return records


def apply_description_style(records, description_style: str):
    if description_style == "six_view":
        return records
    if description_style != "class_name":
        raise ValueError("description_style must be 'six_view' or 'class_name'")
    return [
        InstanceDescriptions(
            dataset=record.dataset,
            image_id=record.image_id,
            annotation_id=record.annotation_id,
            category_id=record.category_id,
            category_name=record.category_name,
            file_name=record.file_name,
            descriptions=class_name_descriptions(record.category_name),
        )
        for record in records
    ]


def class_name_descriptions(category_name: str):
    return [f"a photo of a {normalize_category_name(category_name)}"]


def _category_summary(records):
    summary = {}
    for record in records:
        item = summary.setdefault(
            str(record.category_id),
            {"name": record.category_name, "instances": 0, "texts": 0},
        )
        item["instances"] += 1
        item["texts"] += len(record.descriptions)
    return summary


def _resolve_project_path(path: str) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def _require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


if __name__ == "__main__":
    main()
