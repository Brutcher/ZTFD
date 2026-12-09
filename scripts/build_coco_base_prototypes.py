import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.prototypes.visual_prototype import PROTOTYPE_METHODS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build visual/text prototypes for COCO base classes.")
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--support-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source", choices=["category", "support_crops"], default="category")
    parser.add_argument("--visual-batch-size", type=int, default=1)
    parser.add_argument("--num-subprototypes", type=int, default=10)
    parser.add_argument("--subprototype-epochs", type=int, default=10)
    parser.add_argument("--subprototype-momentum", type=float, default=0.5)
    parser.add_argument("--subprototype-temperature", type=float, default=0.1)
    parser.add_argument("--sinkhorn-iters", type=int, default=3)
    parser.add_argument("--prototype-method", choices=sorted(PROTOTYPE_METHODS), default="zentropy")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_root = resolve_project_path(args.coco_root)
    annotation_dir = coco_root / "annotations"
    base_train_path = annotation_dir / "base_train.json"
    if not base_train_path.exists():
        raise FileNotFoundError(
            f"Missing {base_train_path}. Run scripts/prepare_coco_fsod_splits.py first."
        )

    support_split = f"base_support_{args.support_per_class}_seed{args.seed}"
    support_path = annotation_dir / f"{support_split}.json"
    build_base_support(
        base_train_path=base_train_path,
        output_path=support_path,
        support_per_class=args.support_per_class,
        seed=args.seed,
    )

    visual_output = (
        PROJECT_ROOT
        / "outputs"
        / "visual_prototypes"
        / f"MS-COCO_base_{args.support_per_class}shot_seed{args.seed}_visual_prototypes.pt"
    )
    text_output = (
        PROJECT_ROOT
        / "outputs"
        / "text_prototypes"
        / f"MS-COCO_base_{args.support_per_class}shot_seed{args.seed}_text_prototypes.pt"
    )
    run_python(
        [
            "scripts/build_visual_prototypes.py",
            "--dataset-root",
            str(coco_root),
            "--shot",
            str(args.support_per_class),
            "--split",
            support_split,
            "--batch-size",
            str(args.visual_batch_size),
            "--num-subprototypes",
            str(args.num_subprototypes),
            "--subprototype-epochs",
            str(args.subprototype_epochs),
            "--subprototype-momentum",
            str(args.subprototype_momentum),
            "--subprototype-temperature",
            str(args.subprototype_temperature),
            "--sinkhorn-iters",
            str(args.sinkhorn_iters),
            "--prototype-method",
            args.prototype_method,
            "--output",
            str(visual_output),
        ]
        + (["--device", args.device] if args.device else [])
    )
    run_python(
        [
            "scripts/build_text_prototypes.py",
            "--dataset-root",
            str(coco_root),
            "--split",
            support_split,
            "--source",
            args.source,
            "--output",
            str(text_output),
        ]
    )
    print(
        json.dumps(
            {
                "support_split": str(support_path),
                "visual_output": str(visual_output),
                "text_output": str(text_output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def build_base_support(base_train_path: Path, output_path: Path, support_per_class: int, seed: int) -> None:
    if support_per_class <= 0:
        raise ValueError("support_per_class must be positive")
    data = json.loads(base_train_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    grouped = {}
    for annotation in data.get("annotations", []):
        grouped.setdefault(int(annotation["category_id"]), []).append(annotation)

    selected = []
    counts = {}
    for category in data.get("categories", []):
        category_id = int(category["id"])
        candidates = list(grouped.get(category_id, []))
        if len(candidates) < support_per_class:
            raise RuntimeError(
                f"Category {category_id} has only {len(candidates)} base candidates for {support_per_class}-shot support."
            )
        rng.shuffle(candidates)
        chosen = candidates[:support_per_class]
        counts[str(category_id)] = len(chosen)
        selected.extend(chosen)

    image_ids = {item["image_id"] for item in selected}
    images_by_id = {item["id"]: item for item in data.get("images", [])}
    support = {
        "images": sorted([images_by_id[item] for item in image_ids], key=lambda item: item["id"]),
        "annotations": sorted(selected, key=lambda item: item["id"]),
        "categories": data.get("categories", []),
        "info": {
            "support_per_class": support_per_class,
            "seed": seed,
            "per_category_counts": counts,
            "description": "COCO FSOD base support split for prototype construction.",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(support, ensure_ascii=False, indent=2), encoding="utf-8")


def run_python(args):
    command = [sys.executable] + args
    print(" ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
