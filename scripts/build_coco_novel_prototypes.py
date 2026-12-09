import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.prototypes.visual_prototype import PROTOTYPE_METHODS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build visual/text prototypes for COCO novel K-shot support splits.")
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 2, 3, 5, 10, 30])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--source", choices=["category", "support_crops"], default="category")
    parser.add_argument("--visual-batch-size", type=int, default=1)
    parser.add_argument("--visual-output-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-output-dir", default="outputs/text_prototypes")
    parser.add_argument("--num-subprototypes", type=int, default=10)
    parser.add_argument("--subprototype-epochs", type=int, default=10)
    parser.add_argument("--subprototype-momentum", type=float, default=0.5)
    parser.add_argument("--subprototype-temperature", type=float, default=0.1)
    parser.add_argument("--sinkhorn-iters", type=int, default=3)
    parser.add_argument("--prototype-method", choices=sorted(PROTOTYPE_METHODS), default="zentropy")
    parser.add_argument("--zentropy-entropy-strength", type=float, default=2.0)
    parser.add_argument("--zentropy-stability-temperature", type=float, default=1.0)
    parser.add_argument("--zentropy-background-quantile", type=float, default=0.30)
    parser.add_argument("--zentropy-core-quantile", type=float, default=0.70)
    parser.add_argument("--zentropy-spatial-weight", type=float, default=0.45)
    parser.add_argument("--zentropy-semantic-weight", type=float, default=0.25)
    parser.add_argument("--zentropy-instance-weight", type=float, default=0.30)
    parser.add_argument("--zentropy-redundancy-strength", type=float, default=0.25)
    parser.add_argument("--masked-zentropy-alpha", type=float, default=None)
    parser.add_argument("--description-style", choices=["six_view", "class_name"], default="six_view")
    parser.add_argument("--pca-components", type=int, default=1)
    parser.add_argument("--disable-global-decentering", action="store_true")
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_root = resolve_project_path(args.coco_root)
    for shot in args.shots:
        for seed in args.seeds:
            support_name = f"novel_{shot}_shot_seed{seed}"
            support_path = coco_root / "annotations" / f"{support_name}.json"
            if not support_path.exists():
                raise FileNotFoundError(f"Support split not found: {support_path}")
            temp_path = coco_root / "annotations" / f"{shot}_shot.json"
            shutil.copyfile(support_path, temp_path)
            visual_output = resolve_project_path(args.visual_output_dir) / f"MS-COCO_novel_{shot}shot_seed{seed}_visual_prototypes.pt"
            text_output = resolve_project_path(args.text_output_dir) / f"MS-COCO_novel_{shot}shot_seed{seed}_text_prototypes.pt"
            run_python(
                [
                    "scripts/build_visual_prototypes.py",
                    "--dataset-root",
                    str(coco_root),
                    "--shot",
                    str(shot),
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
                    "--zentropy-entropy-strength",
                    str(args.zentropy_entropy_strength),
                    "--zentropy-stability-temperature",
                    str(args.zentropy_stability_temperature),
                    "--zentropy-background-quantile",
                    str(args.zentropy_background_quantile),
                    "--zentropy-core-quantile",
                    str(args.zentropy_core_quantile),
                    "--zentropy-spatial-weight",
                    str(args.zentropy_spatial_weight),
                    "--zentropy-semantic-weight",
                    str(args.zentropy_semantic_weight),
                    "--zentropy-instance-weight",
                    str(args.zentropy_instance_weight),
                    "--zentropy-redundancy-strength",
                    str(args.zentropy_redundancy_strength),
                    "--output",
                    str(visual_output),
                ]
                + (
                    ["--masked-zentropy-alpha", str(args.masked_zentropy_alpha)]
                    if args.masked_zentropy_alpha is not None
                    else []
                )
                + (["--device", args.device] if args.device else [])
            )
            build_text_prototype(
                coco_root=coco_root,
                shot=shot,
                source=args.source,
                output=text_output,
                description_style=args.description_style,
                pca_components=args.pca_components,
                use_global_decentering=not args.disable_global_decentering,
                skip_vlm=args.skip_vlm,
            )


def run_python(args):
    command = [sys.executable] + args
    print(" ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def build_text_prototype(
    coco_root: Path,
    shot: int,
    source: str,
    output: Path,
    description_style: str,
    pca_components: int,
    use_global_decentering: bool,
    skip_vlm: bool,
) -> None:
    command = [
        "scripts/build_text_prototypes.py",
        "--dataset-root",
        str(coco_root),
        "--split",
        f"{shot}_shot",
        "--source",
        source,
        "--description-style",
        description_style,
        "--pca-components",
        str(pca_components),
        "--output",
        str(output),
    ]
    if not use_global_decentering:
        command.append("--disable-global-decentering")
    if skip_vlm:
        command.append("--skip-vlm")
    run_python(command)


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
