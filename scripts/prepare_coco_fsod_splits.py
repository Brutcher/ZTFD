import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.coco_fsod import prepare_coco_fsod_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Zhang-style COCO FSOD base/novel splits.")
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 2, 3, 5, 10, 30])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--min-area", type=float, default=1.0)
    parser.add_argument("--keep-crowd", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_coco_fsod_splits(
        coco_root=resolve_project_path(args.coco_root),
        shots=args.shots,
        seeds=args.seeds,
        min_area=args.min_area,
        keep_crowd=args.keep_crowd,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
