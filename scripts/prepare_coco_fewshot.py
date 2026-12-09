import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

COCO_CATEGORY_PRESETS = {
    "common10": {
        "person": 1,
        "bicycle": 2,
        "car": 3,
        "bus": 6,
        "truck": 8,
        "cat": 17,
        "dog": 18,
        "bottle": 44,
        "cup": 47,
        "chair": 62,
    }
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MS-COCO 2017 into the current CDFSOD-style directory and K-shot support JSON files."
    )
    parser.add_argument("--coco-root", default="MS-COCO", help="Raw COCO root containing annotations/train2017/val2017.")
    parser.add_argument(
        "--output-root",
        default="MS-COCO",
        help="Prepared COCO root. Default writes train/test/shot annotations back into the standalone MS-COCO dataset.",
    )
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--category-ids",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of COCO category ids. Default uses all categories.",
    )
    parser.add_argument(
        "--category-preset",
        choices=sorted(COCO_CATEGORY_PRESETS),
        default=None,
        help="Named COCO subset. Use common10 for person/bicycle/car/bus/truck/dog/cat/chair/bottle/cup.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=1.0,
        help="Ignore annotations whose area is smaller than this value.",
    )
    parser.add_argument(
        "--keep-crowd",
        action="store_true",
        help="Keep iscrowd annotations when sampling support. Default filters them out.",
    )
    parser.add_argument(
        "--image-link-mode",
        choices=["symlink", "copy", "none"],
        default="symlink",
        help="How to expose train/test image folders under output-root.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    coco_root = resolve_project_path(args.coco_root)
    output_root = resolve_project_path(args.output_root)
    annotation_dir = output_root / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)

    train_src = coco_root / "annotations" / "instances_train2017.json"
    val_src = coco_root / "annotations" / "instances_val2017.json"
    require_path(train_src, "COCO train annotation")
    require_path(val_src, "COCO val annotation")
    require_path(coco_root / "train2017", "COCO train2017 image directory")
    require_path(coco_root / "val2017", "COCO val2017 image directory")

    train_data = load_coco_detection_json(train_src)
    val_data = load_coco_detection_json(val_src)

    selected_category_ids = resolve_category_selection(
        category_ids=args.category_ids,
        category_preset=args.category_preset,
        categories=train_data["categories"],
    )
    train_data = filter_detection_data(train_data, selected_category_ids, keep_crowd=True, min_area=0.0)
    val_data = filter_detection_data(val_data, selected_category_ids, keep_crowd=True, min_area=0.0)

    write_json(annotation_dir / "train.json", train_data)
    write_json(annotation_dir / "test.json", val_data)

    support_source = filter_detection_data(
        train_data,
        selected_category_ids,
        keep_crowd=args.keep_crowd,
        min_area=args.min_area,
    )
    shot_summaries = []
    for shot in sorted(set(args.shots)):
        support_data = build_kshot_support(support_source, shot=shot, rng=rng)
        support_path = annotation_dir / f"{shot}_shot.json"
        write_json(support_path, support_data)
        shot_summaries.append(summarize_detection_data(support_data, split=f"{shot}_shot"))

    expose_image_dirs(
        coco_root=coco_root,
        output_root=output_root,
        mode=args.image_link_mode,
    )

    summary = {
        "source": str(coco_root),
        "output_root": str(output_root),
        "seed": args.seed,
        "category_ids": selected_category_ids,
        "category_preset": args.category_preset,
        "category_names": category_names(train_data["categories"], selected_category_ids),
        "image_link_mode": args.image_link_mode,
        "train": summarize_detection_data(train_data, split="train"),
        "test": summarize_detection_data(val_data, split="test"),
        "shots": shot_summaries,
    }
    summary_path = annotation_dir / "prepare_coco_fewshot_summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_coco_detection_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "images": data.get("images", []),
        "annotations": data.get("annotations", []),
        "categories": data.get("categories", []),
    }


def resolve_category_selection(
    category_ids: Sequence[int] | None,
    category_preset: str | None,
    categories: Sequence[dict],
) -> List[int]:
    if category_ids is not None and category_preset is not None:
        raise ValueError("Use either --category-ids or --category-preset, not both.")
    if category_preset is not None:
        category_ids = list(COCO_CATEGORY_PRESETS[category_preset].values())
    return normalize_category_ids(category_ids, categories)


def normalize_category_ids(category_ids: Sequence[int] | None, categories: Sequence[dict]) -> List[int]:
    available = sorted(int(item["id"]) for item in categories)
    if category_ids is None:
        return available
    requested = sorted(set(int(item) for item in category_ids))
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(f"Requested category ids are not in COCO categories: {missing}")
    return requested


def category_names(categories: Sequence[dict], category_ids: Sequence[int]) -> Dict[str, str]:
    names = {int(item["id"]): item.get("name", str(item["id"])) for item in categories}
    return {str(category_id): names.get(int(category_id), str(category_id)) for category_id in category_ids}


def filter_detection_data(data: dict, category_ids: Sequence[int], keep_crowd: bool, min_area: float) -> dict:
    allowed = set(int(item) for item in category_ids)
    annotations = []
    image_ids = set()
    for annotation in data.get("annotations", []):
        category_id = int(annotation["category_id"])
        if category_id not in allowed:
            continue
        if not keep_crowd and int(annotation.get("iscrowd", 0)) == 1:
            continue
        if float(annotation.get("area", 0.0)) < min_area:
            continue
        x, y, width, height = [float(v) for v in annotation.get("bbox", [0, 0, 0, 0])]
        if width <= 0 or height <= 0:
            continue
        annotations.append(annotation)
        image_ids.add(annotation["image_id"])

    categories = [item for item in data.get("categories", []) if int(item["id"]) in allowed]
    images = [item for item in data.get("images", []) if item["id"] in image_ids]
    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def build_kshot_support(data: dict, shot: int, rng: random.Random) -> dict:
    if shot <= 0:
        raise ValueError("shot must be positive")

    annotations_by_category: Dict[int, List[dict]] = {}
    for annotation in data.get("annotations", []):
        annotations_by_category.setdefault(int(annotation["category_id"]), []).append(annotation)

    selected_annotations = []
    per_category_counts = {}
    for category in data.get("categories", []):
        category_id = int(category["id"])
        candidates = list(annotations_by_category.get(category_id, []))
        if not candidates:
            raise RuntimeError(f"No support candidates for category {category_id} ({category.get('name')})")
        rng.shuffle(candidates)
        selected = candidates[: min(shot, len(candidates))]
        per_category_counts[category_id] = len(selected)
        selected_annotations.extend(selected)

    image_ids = {annotation["image_id"] for annotation in selected_annotations}
    images_by_id = {item["id"]: item for item in data.get("images", [])}
    selected_images = [images_by_id[image_id] for image_id in image_ids if image_id in images_by_id]
    selected_images = sorted(selected_images, key=lambda item: item["id"])
    selected_annotations = sorted(selected_annotations, key=lambda item: item["id"])

    support_data = {
        "images": selected_images,
        "annotations": selected_annotations,
        "categories": data.get("categories", []),
        "info": {
            "description": f"COCO {shot}-shot support split generated from train2017 annotations.",
            "shot": shot,
            "per_category_counts": {str(k): v for k, v in sorted(per_category_counts.items())},
        },
    }
    return support_data


def expose_image_dirs(coco_root: Path, output_root: Path, mode: str) -> None:
    if mode == "none":
        return
    expose_one_image_dir(coco_root / "train2017", output_root / "train", mode=mode)
    expose_one_image_dir(coco_root / "val2017", output_root / "test", mode=mode)


def expose_one_image_dir(source: Path, target: Path, mode: str) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copytree(source, target)
        return
    try:
        os.symlink(source, target, target_is_directory=True)
    except OSError as exc:
        raise OSError(
            f"Failed to create symlink {target} -> {source}. "
            "Use --image-link-mode copy or --image-link-mode none if symlinks are not allowed."
        ) from exc


def summarize_detection_data(data: dict, split: str) -> dict:
    counts = {}
    for annotation in data.get("annotations", []):
        category_id = int(annotation["category_id"])
        counts[category_id] = counts.get(category_id, 0) + 1
    return {
        "split": split,
        "num_images": len(data.get("images", [])),
        "num_annotations": len(data.get("annotations", [])),
        "num_categories": len(data.get("categories", [])),
        "min_annotations_per_category": min(counts.values()) if counts else 0,
        "max_annotations_per_category": max(counts.values()) if counts else 0,
        "category_annotation_counts": {str(k): v for k, v in sorted(counts.items())},
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
