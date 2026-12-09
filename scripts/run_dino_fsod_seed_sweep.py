import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROTOTYPE_METHODS = {"zhang", "zentropy", "roi_no_zentropy", "zentropy_residual", "masked_zentropy"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate DINO prototype FSOD across multiple seeds."
    )
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-iters", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--loss-pgcl-weight", type=float, default=0.1)
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--dino-repo-dir", default="DINO-main")
    parser.add_argument("--dino-config", default="DINO-main/config/DINO/DINO_4scale.py")
    parser.add_argument("--dino-checkpoint", default="DINO_models/checkpoint0033_4scale.pth")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--visual-prototype-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-prototype-dir", default="outputs/text_prototypes")
    parser.add_argument("--prototype-source", choices=["category", "support_crops"], default="support_crops")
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
    parser.add_argument(
        "--final-ztfd-preset",
        action="store_true",
        help="Use the final calibrated ZTFD prototype setting selected by component ablation.",
    )
    parser.add_argument("--description-style", choices=["six_view", "class_name"], default="six_view")
    parser.add_argument("--pca-components", type=int, default=1)
    parser.add_argument("--disable-global-decentering", action="store_true")
    parser.add_argument("--classification-output", choices=["ours", "zhang"], default="zhang")
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--run-name", default="zhang_like_no_base")
    parser.add_argument("--checkpoint-root", default="outputs/checkpoints_seed_sweeps")
    parser.add_argument("--eval-root", default="outputs/eval_seed_sweeps")
    parser.add_argument("--summary-dir", default="outputs/seed_sweep_summaries")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_final_ztfd_preset(args)
    summaries = []
    for seed in args.seeds:
        print(f"\n===== shot={args.shot} seed={seed} =====", flush=True)
        ensure_prototypes(args, seed)
        checkpoint_dir = resolve_project_path(args.checkpoint_root) / (
            f"{args.run_name}_{args.shot}shot_seed{seed}"
        )
        checkpoint_path = checkpoint_dir / f"dino_fsod_novel_{args.shot}shot_seed{seed}_epoch{args.epochs}.pt"
        if args.skip_existing and checkpoint_path.exists():
            print(f"Skipping training; checkpoint exists: {checkpoint_path}", flush=True)
        else:
            train_seed(args, seed, checkpoint_dir)

        eval_dir = resolve_project_path(args.eval_root) / (
            f"{args.run_name}_{args.shot}shot_seed{seed}_{args.classification_output}"
        )
        summary_path = eval_dir / f"MS-COCO_novel_{args.shot}shot_seed{seed}_summary.json"
        if args.skip_existing and summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            print(f"Loaded existing evaluation summary: {summary_path}", flush=True)
        else:
            evaluate_seed(args, seed, checkpoint_path, eval_dir)
            if args.dry_run:
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summaries.append(summary)

    if summaries:
        write_sweep_summary(args, summaries)


def ensure_prototypes(args: argparse.Namespace, seed: int) -> None:
    visual_path = (
        resolve_project_path(args.visual_prototype_dir)
        / f"MS-COCO_novel_{args.shot}shot_seed{seed}_visual_prototypes.pt"
    )
    text_path = (
        resolve_project_path(args.text_prototype_dir)
        / f"MS-COCO_novel_{args.shot}shot_seed{seed}_text_prototypes.pt"
    )
    if visual_path.exists() and text_path.exists():
        print(f"Found prototypes for seed={seed}", flush=True)
        return
    build_command = [
        "scripts/build_coco_novel_prototypes.py",
        "--coco-root",
        args.coco_root,
        "--shots",
        str(args.shot),
        "--seeds",
        str(seed),
        "--source",
        args.prototype_source,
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
        "--description-style",
        args.description_style,
        "--pca-components",
        str(args.pca_components),
        "--device",
        args.device,
    ]
    if args.masked_zentropy_alpha is not None:
        build_command.extend(["--masked-zentropy-alpha", str(args.masked_zentropy_alpha)])
    if args.disable_global_decentering:
        build_command.append("--disable-global-decentering")
    run_command(build_command, dry_run=args.dry_run)


def train_seed(args: argparse.Namespace, seed: int, checkpoint_dir: Path) -> None:
    run_command(
        [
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
            str(seed),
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
            "--use-prototype-feature-residual",
            "--use-prototype-deep-query-guidance",
            "--visual-prototype-dir",
            args.visual_prototype_dir,
            "--text-prototype-dir",
            args.text_prototype_dir,
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--save-final-only",
            "--device",
            args.device,
        ],
        dry_run=args.dry_run,
    )


def evaluate_seed(args: argparse.Namespace, seed: int, checkpoint_path: Path, eval_dir: Path) -> None:
    run_command(
        [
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
            str(seed),
            "--checkpoint",
            str(checkpoint_path),
            "--visual-prototype-dir",
            args.visual_prototype_dir,
            "--text-prototype-dir",
            args.text_prototype_dir,
            "--weights-path",
            args.weights_path,
            "--dinov2-repo-dir",
            args.dinov2_repo_dir,
            "--num-queries",
            str(args.num_queries),
            "--classification-output",
            args.classification_output,
            "--use-prototype-feature-residual",
            "--use-prototype-deep-query-guidance",
            "--image-size",
            str(args.image_size),
            "--score-threshold",
            str(args.score_threshold),
            "--nms-threshold",
            str(args.nms_threshold),
            "--topk",
            str(args.topk),
            "--output-dir",
            str(eval_dir),
            "--device",
            args.device,
        ],
        dry_run=args.dry_run,
    )


def write_sweep_summary(args: argparse.Namespace, summaries: list[dict]) -> None:
    output_dir = resolve_project_path(args.summary_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.run_name}_{args.shot}shot_{args.classification_output}_seeds_{min(args.seeds)}_{max(args.seeds)}"
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"
    aggregate = compute_aggregate(summaries)
    payload = {
        "shot": args.shot,
        "seeds": args.seeds,
        "classification_output": args.classification_output,
        "prototype_method": args.prototype_method,
        "zentropy_config": {
            "entropy_strength": args.zentropy_entropy_strength,
            "stability_temperature": args.zentropy_stability_temperature,
            "background_quantile": args.zentropy_background_quantile,
            "core_quantile": args.zentropy_core_quantile,
            "spatial_weight": args.zentropy_spatial_weight,
            "semantic_weight": args.zentropy_semantic_weight,
            "instance_weight": args.zentropy_instance_weight,
            "redundancy_strength": args.zentropy_redundancy_strength,
            "masked_zentropy_alpha": args.masked_zentropy_alpha,
        },
        "description_style": args.description_style,
        "pca_components": args.pca_components,
        "use_global_decentering": not args.disable_global_decentering,
        "summaries": summaries,
        "aggregate": aggregate,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    fieldnames = [
        "seed",
        "mAP",
        "AP50",
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "num_predictions",
        "checkpoint",
        "prediction_json",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary.get(key) for key in fieldnames})
    print(f"\nSaved sweep summary JSON: {json_path}", flush=True)
    print(f"Saved sweep summary CSV: {csv_path}", flush=True)
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)


def compute_aggregate(summaries: list[dict]) -> dict:
    metrics = ["mAP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    aggregate = {}
    for metric in metrics:
        values = [float(summary[metric]) for summary in summaries if metric in summary]
        if not values:
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
        aggregate[f"{metric}_mean"] = mean
        aggregate[f"{metric}_std"] = variance ** 0.5
    return aggregate


def apply_final_ztfd_preset(args: argparse.Namespace) -> None:
    if not args.final_ztfd_preset:
        return
    args.prototype_method = "masked_zentropy"
    args.masked_zentropy_alpha = 0.10
    args.zentropy_entropy_strength = 0.50
    args.zentropy_spatial_weight = 0.60
    args.zentropy_semantic_weight = 0.35
    args.zentropy_instance_weight = 0.05
    args.zentropy_redundancy_strength = 0.00
    if args.run_name == "zhang_like_no_base":
        args.run_name = "final_ztfd"
    if args.prototype_source == "support_crops":
        args.prototype_source = "category"
    if args.visual_prototype_dir == "outputs/visual_prototypes":
        args.visual_prototype_dir = "outputs/final_ztfd_visual_prototypes"
    if args.text_prototype_dir == "outputs/text_prototypes":
        args.text_prototype_dir = "outputs/final_ztfd_text_prototypes"


def run_command(args: list[str], dry_run: bool = False) -> None:
    command = [sys.executable] + args
    print(" ".join(command), flush=True)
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
