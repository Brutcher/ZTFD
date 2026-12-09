import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AblationVariant:
    name: str
    prototype_method: str = "zentropy"
    zentropy_entropy_strength: float = 2.0
    zentropy_stability_temperature: float = 1.0
    zentropy_background_quantile: float = 0.30
    zentropy_core_quantile: float = 0.70
    zentropy_spatial_weight: float = 0.45
    zentropy_semantic_weight: float = 0.25
    zentropy_instance_weight: float = 0.30
    zentropy_redundancy_strength: float = 0.25
    masked_zentropy_alpha: float | None = None
    description_style: str = "six_view"
    pca_components: int = 1
    use_global_decentering: bool = True
    use_text_guided_subprototype_fusion: bool = True
    use_prototype_deep_query_guidance: bool = True
    use_prototype_feature_residual: bool = True
    classification_output: str = "zhang"
    num_subprototypes: int | None = None
    subprototype_epochs: int | None = None
    subprototype_momentum: float | None = None
    subprototype_temperature: float | None = None


FINAL_ZTFD_KWARGS = {
    "prototype_method": "masked_zentropy",
    "masked_zentropy_alpha": 0.10,
    "zentropy_entropy_strength": 0.50,
    "zentropy_spatial_weight": 0.60,
    "zentropy_semantic_weight": 0.35,
    "zentropy_instance_weight": 0.05,
    "zentropy_redundancy_strength": 0.00,
}


def final_ztfd_variant(name: str, **overrides) -> AblationVariant:
    kwargs = dict(FINAL_ZTFD_KWARGS)
    kwargs.update(overrides)
    return AblationVariant(name, **kwargs)


ZENTROPY_SWEEP_VARIANTS = {
    "zentropy_z1": AblationVariant(
        "zentropy_z1",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
    ),
    "zentropy_z2": AblationVariant(
        "zentropy_z2",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.25,
    ),
    "zentropy_z3": AblationVariant(
        "zentropy_z3",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.50,
        zentropy_semantic_weight=0.40,
        zentropy_instance_weight=0.10,
    ),
    "zentropy_z4": AblationVariant(
        "zentropy_z4",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.60,
        zentropy_semantic_weight=0.35,
        zentropy_instance_weight=0.05,
        zentropy_redundancy_strength=0.10,
    ),
    "zentropy_z5": AblationVariant(
        "zentropy_z5",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.60,
        zentropy_semantic_weight=0.35,
        zentropy_instance_weight=0.05,
        zentropy_redundancy_strength=0.00,
    ),
    "zentropy_z6": AblationVariant(
        "zentropy_z6",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.60,
        zentropy_semantic_weight=0.35,
        zentropy_instance_weight=0.05,
        zentropy_redundancy_strength=0.00,
        zentropy_background_quantile=0.15,
        zentropy_core_quantile=0.75,
    ),
}


ZENTROPY_COMPONENT_VARIANTS = {
    "zentropy_spatial_only": AblationVariant(
        "zentropy_spatial_only",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=1.00,
        zentropy_semantic_weight=0.00,
        zentropy_instance_weight=0.00,
        zentropy_redundancy_strength=0.00,
    ),
    "zentropy_semantic_only": AblationVariant(
        "zentropy_semantic_only",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.00,
        zentropy_semantic_weight=1.00,
        zentropy_instance_weight=0.00,
        zentropy_redundancy_strength=0.00,
    ),
    "zentropy_instance_only": AblationVariant(
        "zentropy_instance_only",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.00,
        zentropy_semantic_weight=0.00,
        zentropy_instance_weight=1.00,
        zentropy_redundancy_strength=0.00,
    ),
    "zentropy_spatial_semantic": AblationVariant(
        "zentropy_spatial_semantic",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.60,
        zentropy_semantic_weight=0.40,
        zentropy_instance_weight=0.00,
        zentropy_redundancy_strength=0.00,
    ),
    "zentropy_spatial_semantic_weak_instance": AblationVariant(
        "zentropy_spatial_semantic_weak_instance",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.60,
        zentropy_semantic_weight=0.35,
        zentropy_instance_weight=0.05,
        zentropy_redundancy_strength=0.00,
    ),
    "zentropy_spatial_semantic_weak_instance_redundancy": AblationVariant(
        "zentropy_spatial_semantic_weak_instance_redundancy",
        prototype_method="masked_zentropy",
        masked_zentropy_alpha=0.10,
        zentropy_entropy_strength=0.50,
        zentropy_spatial_weight=0.60,
        zentropy_semantic_weight=0.35,
        zentropy_instance_weight=0.05,
        zentropy_redundancy_strength=0.25,
    ),
}


VARIANTS = {
    "full_ztfd": final_ztfd_variant("full_ztfd"),
    "final_ztfd": final_ztfd_variant("final_ztfd"),
    "legacy_zentropy": AblationVariant("legacy_zentropy"),
    "without_zentropy": AblationVariant("without_zentropy", prototype_method="zhang"),
    "roi_no_zentropy": AblationVariant("roi_no_zentropy", prototype_method="roi_no_zentropy"),
    "zentropy_residual": AblationVariant("zentropy_residual", prototype_method="zentropy_residual"),
    "masked_zentropy": AblationVariant("masked_zentropy", prototype_method="masked_zentropy"),
    **ZENTROPY_SWEEP_VARIANTS,
    **ZENTROPY_COMPONENT_VARIANTS,
    "without_text_purification": final_ztfd_variant(
        "without_text_purification",
        pca_components=0,
        use_global_decentering=False,
    ),
    "without_global_decentering": final_ztfd_variant(
        "without_global_decentering",
        use_global_decentering=False,
    ),
    "without_pca_removal": final_ztfd_variant(
        "without_pca_removal",
        pca_components=0,
    ),
    "without_six_view_text": final_ztfd_variant(
        "without_six_view_text",
        description_style="class_name",
    ),
    "without_text_guided_fusion": final_ztfd_variant(
        "without_text_guided_fusion",
        use_text_guided_subprototype_fusion=False,
    ),
    "without_deep_query_guidance": final_ztfd_variant(
        "without_deep_query_guidance",
        use_prototype_deep_query_guidance=False,
    ),
    "without_feature_residual": final_ztfd_variant(
        "without_feature_residual",
        use_prototype_feature_residual=False,
    ),
    "classifier_objectness_calibrated": final_ztfd_variant(
        "classifier_objectness_calibrated",
        classification_output="ours",
    ),
    "subproto_1": final_ztfd_variant("subproto_1", num_subprototypes=1),
    "subproto_3": final_ztfd_variant("subproto_3", num_subprototypes=3),
    "subproto_5": final_ztfd_variant("subproto_5", num_subprototypes=5),
    "subproto_10": final_ztfd_variant("subproto_10", num_subprototypes=10),
    "subproto_15": final_ztfd_variant("subproto_15", num_subprototypes=15),
    "text_pca_0": final_ztfd_variant("text_pca_0", pca_components=0),
    "text_pca_1": final_ztfd_variant("text_pca_1", pca_components=1),
    "text_pca_2": final_ztfd_variant("text_pca_2", pca_components=2),
    "text_pca_3": final_ztfd_variant("text_pca_3", pca_components=3),
}


VARIANT_GROUPS = {
    "final_ablation": [
        "full_ztfd",
        "without_zentropy",
        "without_text_purification",
        "without_text_guided_fusion",
        "without_deep_query_guidance",
        "without_feature_residual",
        "classifier_objectness_calibrated",
    ],
    "text_purification": [
        "full_ztfd",
        "without_six_view_text",
        "without_global_decentering",
        "without_pca_removal",
        "without_text_purification",
    ],
    "zentropy_components": [
        "without_zentropy",
        "zentropy_spatial_only",
        "zentropy_semantic_only",
        "zentropy_instance_only",
        "zentropy_spatial_semantic",
        "zentropy_spatial_semantic_weak_instance",
        "zentropy_spatial_semantic_weak_instance_redundancy",
    ],
    "zentropy_sweep": [
        "without_zentropy",
        "zentropy_z1",
        "zentropy_z2",
        "zentropy_z3",
        "zentropy_z4",
        "zentropy_z5",
        "zentropy_z6",
    ],
    "subprototype_count": [
        "subproto_1",
        "subproto_3",
        "subproto_5",
        "subproto_10",
        "subproto_15",
    ],
    "text_pca_sweep": [
        "text_pca_0",
        "text_pca_1",
        "text_pca_2",
        "text_pca_3",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ZTFD ablation experiments on one COCO few-shot setting."
    )
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variants", nargs="+", default=None, choices=sorted(VARIANTS))
    parser.add_argument("--variant-group", choices=sorted(VARIANT_GROUPS), default=None)
    parser.add_argument("--text-source", choices=["category", "support_crops"], default="category")
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument("--dino-repo-dir", default="DINO-main")
    parser.add_argument("--dino-config", default="DINO-main/config/DINO/DINO_4scale.py")
    parser.add_argument("--dino-checkpoint", default="DINO_models/checkpoint0033_4scale.pth")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--loss-pgcl-weight", type=float, default=0.1)
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--num-subprototypes", type=int, default=10)
    parser.add_argument("--subprototype-epochs", type=int, default=10)
    parser.add_argument("--subprototype-momentum", type=float, default=0.5)
    parser.add_argument("--subprototype-temperature", type=float, default=0.1)
    parser.add_argument("--sinkhorn-iters", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output-root", default="outputs/ztfd_ablation_5shot_seed0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-prototypes", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing prototypes, checkpoints, and evaluation summaries when they are present.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = resolve_project_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_prepare:
        run_command(
            [
                sys.executable,
                "scripts/prepare_coco_fsod_splits.py",
                "--coco-root",
                args.coco_root,
            ],
            dry_run=args.dry_run,
        )

    selected_variants = resolve_variants(args)
    results = []
    for variant_name in selected_variants:
        variant = VARIANTS[variant_name]
        variant_dirs = make_variant_dirs(output_root, variant.name)

        if not args.skip_prototypes and not should_skip_prototypes(args, variant_dirs):
            build_prototypes(args, variant, variant_dirs, dry_run=args.dry_run)
        if not args.skip_train and not should_skip_training(args, variant_dirs):
            train_variant(args, variant, variant_dirs, dry_run=args.dry_run)
        if not args.skip_eval:
            summary = evaluate_variant(args, variant, variant_dirs, dry_run=args.dry_run)
            if summary is not None:
                results.append(
                    {
                        "variant": variant.name,
                        "prototype_method": variant.prototype_method,
                        "zentropy_config": json.dumps(zentropy_config(variant), ensure_ascii=False, sort_keys=True),
                        "description_style": variant.description_style,
                        "pca_components": variant.pca_components,
                        "use_global_decentering": variant.use_global_decentering,
                        "use_text_guided_subprototype_fusion": variant.use_text_guided_subprototype_fusion,
                        "use_prototype_deep_query_guidance": variant.use_prototype_deep_query_guidance,
                        "use_prototype_feature_residual": variant.use_prototype_feature_residual,
                        "num_subprototypes": variant_value(variant.num_subprototypes, args.num_subprototypes),
                        "subprototype_epochs": variant_value(variant.subprototype_epochs, args.subprototype_epochs),
                        "subprototype_momentum": variant_value(variant.subprototype_momentum, args.subprototype_momentum),
                        "subprototype_temperature": variant_value(
                            variant.subprototype_temperature, args.subprototype_temperature
                        ),
                        **summary,
                    }
                )

    if results and not args.dry_run:
        write_summary(output_root, args, results)


def make_variant_dirs(output_root: Path, variant_name: str) -> dict[str, Path]:
    root = output_root / variant_name
    dirs = {
        "root": root,
        "visual": root / "visual_prototypes",
        "text": root / "text_prototypes",
        "checkpoint": root / "checkpoints",
        "eval": root / "eval",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def resolve_variants(args: argparse.Namespace) -> list[str]:
    if args.variants is not None:
        return args.variants
    if args.variant_group is not None:
        return VARIANT_GROUPS[args.variant_group]
    return list(VARIANTS.keys())


def visual_prototype_path(args: argparse.Namespace, dirs: dict[str, Path]) -> Path:
    return dirs["visual"] / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_visual_prototypes.pt"


def text_prototype_path(args: argparse.Namespace, dirs: dict[str, Path]) -> Path:
    return dirs["text"] / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_text_prototypes.pt"


def checkpoint_path(args: argparse.Namespace, dirs: dict[str, Path]) -> Path:
    return dirs["checkpoint"] / f"dino_fsod_novel_{args.shot}shot_seed{args.seed}_epoch{args.epochs}.pt"


def eval_summary_path(args: argparse.Namespace, dirs: dict[str, Path]) -> Path:
    return dirs["eval"] / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_summary.json"


def should_skip_prototypes(args: argparse.Namespace, dirs: dict[str, Path]) -> bool:
    if not args.skip_existing:
        return False
    visual_path = visual_prototype_path(args, dirs)
    text_path = text_prototype_path(args, dirs)
    if visual_path.exists() and text_path.exists():
        print(f"Skipping prototypes; found {visual_path} and {text_path}")
        return True
    return False


def should_skip_training(args: argparse.Namespace, dirs: dict[str, Path]) -> bool:
    if not args.skip_existing:
        return False
    path = checkpoint_path(args, dirs)
    if path.exists():
        print(f"Skipping training; found {path}")
        return True
    return False


def build_prototypes(args: argparse.Namespace, variant: AblationVariant, dirs: dict[str, Path], dry_run: bool) -> None:
    num_subprototypes = variant_value(variant.num_subprototypes, args.num_subprototypes)
    subprototype_epochs = variant_value(variant.subprototype_epochs, args.subprototype_epochs)
    subprototype_momentum = variant_value(variant.subprototype_momentum, args.subprototype_momentum)
    subprototype_temperature = variant_value(variant.subprototype_temperature, args.subprototype_temperature)
    command = [
        sys.executable,
        "scripts/build_coco_novel_prototypes.py",
        "--coco-root",
        args.coco_root,
        "--shots",
        str(args.shot),
        "--seeds",
        str(args.seed),
        "--source",
        args.text_source,
        "--visual-output-dir",
        str(dirs["visual"]),
        "--text-output-dir",
        str(dirs["text"]),
        "--visual-batch-size",
        str(args.batch_size),
        "--num-subprototypes",
        str(num_subprototypes),
        "--subprototype-epochs",
        str(subprototype_epochs),
        "--subprototype-momentum",
        str(subprototype_momentum),
        "--subprototype-temperature",
        str(subprototype_temperature),
        "--sinkhorn-iters",
        str(args.sinkhorn_iters),
        "--prototype-method",
        variant.prototype_method,
        "--zentropy-entropy-strength",
        str(variant.zentropy_entropy_strength),
        "--zentropy-stability-temperature",
        str(variant.zentropy_stability_temperature),
        "--zentropy-background-quantile",
        str(variant.zentropy_background_quantile),
        "--zentropy-core-quantile",
        str(variant.zentropy_core_quantile),
        "--zentropy-spatial-weight",
        str(variant.zentropy_spatial_weight),
        "--zentropy-semantic-weight",
        str(variant.zentropy_semantic_weight),
        "--zentropy-instance-weight",
        str(variant.zentropy_instance_weight),
        "--zentropy-redundancy-strength",
        str(variant.zentropy_redundancy_strength),
        "--description-style",
        variant.description_style,
        "--pca-components",
        str(variant.pca_components),
        "--device",
        args.device,
    ]
    if not variant.use_global_decentering:
        command.append("--disable-global-decentering")
    if variant.masked_zentropy_alpha is not None:
        command.extend(["--masked-zentropy-alpha", str(variant.masked_zentropy_alpha)])
    if args.skip_vlm:
        command.append("--skip-vlm")
    run_command(command, dry_run=dry_run)


def train_variant(args: argparse.Namespace, variant: AblationVariant, dirs: dict[str, Path], dry_run: bool) -> None:
    command = [
        sys.executable,
        "scripts/finetune_dino_fsod_novel.py",
        "--coco-root",
        args.coco_root,
        "--backend",
        "external",
        "--dino-repo-dir",
        args.dino_repo_dir,
        "--dino-config",
        args.dino_config,
        "--dino-checkpoint",
        args.dino_checkpoint,
        "--shot",
        str(args.shot),
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--max-iters",
        str(args.max_iters),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--num-queries",
        str(args.num_queries),
        "--loss-pgcl-weight",
        str(args.loss_pgcl_weight),
        "--visual-prototype-dir",
        str(dirs["visual"]),
        "--text-prototype-dir",
        str(dirs["text"]),
        "--checkpoint-dir",
        str(dirs["checkpoint"]),
        "--save-final-only",
        "--device",
        args.device,
    ]
    if variant.use_prototype_feature_residual:
        command.append("--use-prototype-feature-residual")
    if variant.use_prototype_deep_query_guidance:
        command.append("--use-prototype-deep-query-guidance")
    if not variant.use_text_guided_subprototype_fusion:
        command.append("--disable-text-guided-subprototype-fusion")
    run_command(command, dry_run=dry_run)


def evaluate_variant(args: argparse.Namespace, variant: AblationVariant, dirs: dict[str, Path], dry_run: bool):
    summary_path = eval_summary_path(args, dirs)
    if args.skip_existing and summary_path.exists() and not dry_run:
        print(f"Skipping evaluation; found {summary_path}")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    checkpoint = checkpoint_path(args, dirs)
    command = [
        sys.executable,
        "scripts/evaluate_dino_fsod_coco.py",
        "--coco-root",
        args.coco_root,
        "--backend",
        "external",
        "--dino-repo-dir",
        args.dino_repo_dir,
        "--dino-config",
        args.dino_config,
        "--dino-checkpoint",
        args.dino_checkpoint,
        "--shot",
        str(args.shot),
        "--seed",
        str(args.seed),
        "--checkpoint",
        str(checkpoint),
        "--visual-prototype-dir",
        str(dirs["visual"]),
        "--text-prototype-dir",
        str(dirs["text"]),
        "--weights-path",
        args.weights_path,
        "--dinov2-repo-dir",
        args.dinov2_repo_dir,
        "--num-queries",
        str(args.num_queries),
        "--classification-output",
        variant.classification_output,
        "--image-size",
        str(args.image_size),
        "--score-threshold",
        str(args.score_threshold),
        "--nms-threshold",
        str(args.nms_threshold),
        "--topk",
        str(args.topk),
        "--output-dir",
        str(dirs["eval"]),
        "--device",
        args.device,
    ]
    if variant.use_prototype_feature_residual:
        command.append("--use-prototype-feature-residual")
    if variant.use_prototype_deep_query_guidance:
        command.append("--use-prototype-deep-query-guidance")
    if not variant.use_text_guided_subprototype_fusion:
        command.append("--disable-text-guided-subprototype-fusion")
    if args.max_images is not None:
        command.extend(["--max-images", str(args.max_images)])
    run_command(command, dry_run=dry_run)

    if dry_run:
        return None
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing evaluation summary: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def write_summary(output_root: Path, args: argparse.Namespace, results: list[dict]) -> None:
    summary_json = output_root / f"ablation_{args.shot}shot_seed{args.seed}_summary.json"
    summary_csv = output_root / f"ablation_{args.shot}shot_seed{args.seed}_summary.csv"
    summary_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = [
        "variant",
        "prototype_method",
        "zentropy_config",
        "description_style",
        "pca_components",
        "use_global_decentering",
        "use_text_guided_subprototype_fusion",
        "use_prototype_deep_query_guidance",
        "use_prototype_feature_residual",
        "num_subprototypes",
        "subprototype_epochs",
        "subprototype_momentum",
        "subprototype_temperature",
        "shot",
        "seed",
        "classification_output",
        "num_predictions",
        "mAP",
        "AP50",
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "checkpoint",
        "prediction_json",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({field: row.get(field, "") for field in fields})
    print(json.dumps({"summary_json": str(summary_json), "summary_csv": str(summary_csv)}, ensure_ascii=False))


def zentropy_config(variant: AblationVariant) -> dict[str, float | None]:
    return {
        "entropy_strength": variant.zentropy_entropy_strength,
        "stability_temperature": variant.zentropy_stability_temperature,
        "background_quantile": variant.zentropy_background_quantile,
        "core_quantile": variant.zentropy_core_quantile,
        "spatial_weight": variant.zentropy_spatial_weight,
        "semantic_weight": variant.zentropy_semantic_weight,
        "instance_weight": variant.zentropy_instance_weight,
        "redundancy_strength": variant.zentropy_redundancy_strength,
        "masked_zentropy_alpha": variant.masked_zentropy_alpha,
    }


def variant_value(value, fallback):
    return fallback if value is None else value


def run_command(command: list[str], dry_run: bool) -> None:
    printable = " ".join(command)
    print(printable)
    if dry_run:
        return
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
