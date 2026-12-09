import argparse
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.coco_fsod import prepare_coco_fsod_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Zhang-style base training with the official DINO training entry. "
            "This script prepares a base-class-only COCO view, then launches DINO-main/main.py."
        )
    )
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--prepared-coco-root", default="outputs/official_dino_base_coco")
    parser.add_argument("--dino-repo-dir", default="DINO-main")
    parser.add_argument("--dino-config", default="DINO-main/config/DINO/DINO_4scale.py")
    parser.add_argument("--pretrain-model-path", "--dino-checkpoint", dest="pretrain_model_path", default=None)
    parser.add_argument("--output-dir", default="outputs/checkpoints_dino_official_base")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr-drop", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default="")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Use an already prepared base-only COCO directory.",
    )
    parser.add_argument(
        "--save-all-checkpoints",
        action="store_true",
        help="Keep official DINO per-epoch and best checkpoints. By default only checkpoint.pth is kept.",
    )
    parser.add_argument(
        "--options",
        nargs="*",
        default=[],
        help="Extra official DINO config overrides, for example lr=0.00005 weight_decay=0.0001.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_root = resolve_project_path(args.coco_root)
    prepared_root = resolve_project_path(args.prepared_coco_root)
    dino_repo_dir = resolve_project_path(args.dino_repo_dir)
    dino_config = resolve_project_path(args.dino_config)
    output_dir = resolve_project_path(args.output_dir)
    pretrain_model_path = resolve_pretrain_model_path(args.pretrain_model_path)

    if not args.skip_prepare:
        prepare_base_only_coco(coco_root, prepared_root)

    dino_main = dino_repo_dir / "main.py"
    if not dino_main.exists():
        raise FileNotFoundError(f"Missing official DINO entry: {dino_main}")
    if not dino_config.exists():
        raise FileNotFoundError(f"Missing DINO config: {dino_config}")

    options = [
        f"epochs={args.epochs}",
        f"lr_drop={args.lr_drop}",
        f"batch_size={args.batch_size}",
        "use_dn=True",
        "dn_number=100",
    ]
    options.extend(args.options)

    command = [
        sys.executable,
        str(dino_main),
        "-c",
        str(dino_config),
        "--coco_path",
        str(prepared_root),
        "--output_dir",
        str(output_dir),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--num_workers",
        str(args.num_workers),
        "--options",
        *options,
    ]
    if pretrain_model_path is not None:
        command.extend(["--pretrain_model_path", str(pretrain_model_path)])
    if args.resume:
        command.extend(["--resume", str(resolve_project_path(args.resume))])
    if args.amp:
        command.append("--amp")
    if not args.save_all_checkpoints:
        command.append("--keep_only_latest_checkpoint")

    print("Launching official DINO base training:")
    print(" ".join(command))
    subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)


def prepare_base_only_coco(coco_root: Path, prepared_root: Path) -> None:
    annotation_dir = coco_root / "annotations"
    base_train = annotation_dir / "base_train.json"
    base_val = annotation_dir / "base_val.json"
    if not base_train.exists() or not base_val.exists():
        print("Missing base_train.json or base_val.json; preparing COCO FSOD base/novel splits now.")
        prepare_coco_fsod_splits(
            coco_root=coco_root,
            shots=(1, 2, 3, 5, 10, 30),
            seeds=tuple(range(10)),
            min_area=1.0,
            keep_crowd=False,
        )
    if not base_train.exists() or not base_val.exists():
        raise FileNotFoundError(f"Could not prepare required base split files under: {annotation_dir}")

    prepared_ann_dir = prepared_root / "annotations"
    prepared_ann_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_train, prepared_ann_dir / "instances_train2017.json")
    shutil.copy2(base_val, prepared_ann_dir / "instances_val2017.json")

    link_or_validate_dir(coco_root / "train2017", prepared_root / "train2017")
    link_or_validate_dir(coco_root / "val2017", prepared_root / "val2017")
    print(f"Prepared base-only COCO view at: {prepared_root}")


def link_or_validate_dir(source: Path, target: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Missing COCO image directory: {source}")
    if target.exists():
        if target.is_dir():
            return
        raise FileExistsError(f"Target exists but is not a directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.symlink_to(source.resolve(), target_is_directory=True)
    except OSError as exc:
        raise OSError(
            f"Could not create symlink {target} -> {source}. On Linux/AutoDL this should work. "
            "You can manually create the link and rerun with --skip-prepare."
        ) from exc


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def resolve_pretrain_model_path(path: str | None) -> Path | None:
    if path:
        candidate = resolve_project_path(path)
        if not candidate.exists():
            raise FileNotFoundError(f"Missing pretrain model: {candidate}")
        return candidate

    candidates = [
        PROJECT_ROOT / "DINO_models" / "checkpoint0033_4scale.pth",
        PROJECT_ROOT / "DINO_models" / "checkpoint0023_4scale.pth",
        PROJECT_ROOT / "DINO_models" / "checkpoint0011_4scale.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            print(f"No --pretrain-model-path provided; using default official DINO checkpoint: {candidate}")
            return candidate
    return None


if __name__ == "__main__":
    main()
