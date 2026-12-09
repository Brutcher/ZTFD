import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-generate COCO visual prototype heatmaps for multiple classes.")
    parser.add_argument("--dataset-root", default="MS-COCO")
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--support-seed", type=int, default=0)
    parser.add_argument("--query-split", default="val2017")
    parser.add_argument("--max-query-images", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--output-dir", default="outputs/prototype_heatmaps_batch")
    parser.add_argument("--category-ids", nargs="+", type=int, default=None)
    parser.add_argument("--category-names", nargs="+", default=None)
    parser.add_argument(
        "--all-support-categories",
        action="store_true",
        help="Run all categories found in the support annotation, or train annotation when --build-support-from-train is used.",
    )
    parser.add_argument(
        "--support-annotation",
        default=None,
        help="Optional support annotation JSON, e.g. MS-COCO/annotations/novel_5_shot_seed0.json.",
    )
    parser.add_argument("--query-annotation", default=None)
    parser.add_argument(
        "--build-support-from-train",
        action="store_true",
        help="Sample each class support from instances_train2017.json when no few-shot support JSON is available.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-raw", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_project_path(args.dataset_root)
    categories = load_categories(dataset_root, args.support_annotation, args.build_support_from_train)
    jobs = resolve_jobs(
        categories=categories,
        category_ids=args.category_ids,
        category_names=args.category_names,
        all_support_categories=args.all_support_categories,
    )
    if not jobs:
        raise ValueError("No categories selected. Use --category-names, --category-ids, or --all-support-categories.")

    output_root = resolve_project_path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    for category_id, category_name in jobs:
        class_dir = output_root / f"coco_{sanitize_name(category_name)}_{args.shot}shot_seed{args.support_seed}"
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "region_contrast_visual_prototype.py"),
            "--dataset-root",
            str(dataset_root),
            "--shot",
            str(args.shot),
            "--support-seed",
            str(args.support_seed),
            "--category-id",
            str(category_id),
            "--query-split",
            args.query_split,
            "--max-query-images",
            str(args.max_query_images),
            "--image-size",
            str(args.image_size),
            "--device",
            args.device,
            "--weights-path",
            args.weights_path,
            "--dinov2-repo-dir",
            args.dinov2_repo_dir,
            "--output-dir",
            str(class_dir),
        ]
        if args.support_annotation:
            command.extend(["--support-annotation", args.support_annotation])
        if args.query_annotation:
            command.extend(["--query-annotation", args.query_annotation])
        if args.build_support_from_train:
            command.append("--build-support-from-train")
            command.extend(["--seed", str(args.seed)])
        if args.save_raw:
            command.append("--save-raw")

        print(f"[{category_id}] {category_name} -> {class_dir}")
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def resolve_jobs(
    categories: Dict[int, str],
    category_ids: Optional[Sequence[int]],
    category_names: Optional[Sequence[str]],
    all_support_categories: bool,
) -> List[tuple[int, str]]:
    if all_support_categories:
        return sorted(categories.items())

    jobs: List[tuple[int, str]] = []
    if category_ids:
        for category_id in category_ids:
            if int(category_id) not in categories:
                raise ValueError(f"Category id {category_id} is not available in the selected annotation.")
            jobs.append((int(category_id), categories[int(category_id)]))

    if category_names:
        name_to_id = {name.lower(): category_id for category_id, name in categories.items()}
        for category_name in category_names:
            key = category_name.lower()
            if key not in name_to_id:
                raise ValueError(f"Category name {category_name!r} is not available in the selected annotation.")
            category_id = name_to_id[key]
            jobs.append((category_id, categories[category_id]))

    seen = set()
    unique_jobs = []
    for category_id, category_name in jobs:
        if category_id in seen:
            continue
        seen.add(category_id)
        unique_jobs.append((category_id, category_name))
    return unique_jobs


def load_categories(dataset_root: Path, support_annotation: Optional[str], build_support_from_train: bool) -> Dict[int, str]:
    if support_annotation:
        annotation_path = resolve_project_path(support_annotation)
    elif build_support_from_train:
        annotation_path = dataset_root / "annotations" / "instances_train2017.json"
    else:
        candidates = [
            dataset_root / "annotations" / "novel_5_shot_seed0.json",
            dataset_root / "annotations" / "5_shot.json",
            dataset_root / "annotations" / "instances_val2017.json",
        ]
        annotation_path = next((path for path in candidates if path.exists()), candidates[-1])

    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found for category lookup: {annotation_path}")
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    return {int(item["id"]): item.get("name", str(item["id"])) for item in data.get("categories", [])}


def sanitize_name(value: str) -> str:
    return value.lower().replace(" ", "_").replace("/", "_")


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
