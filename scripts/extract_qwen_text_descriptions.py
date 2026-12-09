import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cdfsod_support import CDFSODSupportSet
from models.prototypes.text_prototype import (
    InstanceDescriptions,
    QwenVLDescriptionGenerator,
    fallback_descriptions,
    save_description_cache,
    save_structured_description_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and save Qwen six-view text descriptions for CDFSOD support crops.")
    parser.add_argument("--dataset-root", default="CDFSOD-benchmark/FISH")
    parser.add_argument("--split", default="1_shot", choices=["1_shot", "5_shot", "10_shot", "train", "test"])
    parser.add_argument("--qwen-model-path", default="Qwen3-VL-4B-Instruct")
    parser.add_argument("--output", default=None)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--crop-padding", type=float, default=0.08)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--fallback-only", action="store_true", help="Save deterministic class-name descriptions without loading Qwen.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = _resolve_project_path(args.dataset_root)
    _require_path(dataset_root, "dataset root")

    output_path = _resolve_project_path(
        args.output
        or f"outputs/text_descriptions/{dataset_root.name}_{args.split}_qwen_descriptions_by_sample.json"
    )
    cache_path = _resolve_project_path(
        args.cache
        or f"outputs/text_descriptions/{dataset_root.name}_{args.split}_qwen_descriptions_cache.json"
    )

    support = CDFSODSupportSet(str(dataset_root), split=args.split)
    generator = None
    source = "fallback_class_name" if args.fallback_only else "qwen_support_crops"
    if not args.fallback_only:
        generator = QwenVLDescriptionGenerator(
            model_path=str(_resolve_project_path(args.qwen_model_path)),
            max_new_tokens=args.max_new_tokens,
        )

    records = []
    for instance, crop in support.iter_crops(padding=args.crop_padding):
        if generator is None:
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

    save_description_cache(records, str(cache_path))
    save_structured_description_report(
        records,
        str(output_path),
        source=source,
        split=args.split,
        dataset_root=str(dataset_root),
    )
    print(f"saved {len(records)} description records")
    print(f"structured report: {output_path}")
    print(f"cache: {cache_path}")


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
