import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.detectors import DINOPrototypeFSODDetector
from scripts.evaluate_cdfsod_nap import predictions_to_coco, resolve_image_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DINO prototype FSOD checkpoints on COCO novel val.")
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--backend", choices=["external", "lightweight"], default="external")
    parser.add_argument("--dino-repo-dir", default="DINO-main")
    parser.add_argument("--dino-config", default="DINO-main/config/DINO/DINO_4scale.py")
    parser.add_argument("--dino-checkpoint", default=None)
    parser.add_argument("--dino-checkpoint-load-mode", choices=["full", "visual"], default="full")
    parser.add_argument("--dino-visual-transfer-checkpoint", default=None)
    parser.add_argument("--shot", type=int, default=5, choices=[1, 2, 3, 5, 10, 30])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--visual-prototype-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-prototype-dir", default="outputs/text_prototypes")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--prototype-classifier-style", choices=["softmax_bg", "sigmoid_focal"], default="softmax_bg")
    parser.add_argument("--classification-output", choices=["ours", "zhang"], default="ours")
    parser.add_argument("--use-dino-dn", action="store_true")
    parser.add_argument("--train-dino-decoder-layers", type=int, default=0)
    parser.add_argument(
        "--use-safe-prototype-guidance",
        action="store_true",
        help="Enable DINO objectness prior, prototype box residual, and safe prototype feature residual.",
    )
    parser.add_argument("--use-dino-objectness-prior", action="store_true")
    parser.add_argument("--use-prototype-query-prior", action="store_true")
    parser.add_argument("--use-small-object-prototype-query-prior", action="store_true")
    parser.add_argument("--use-prototype-topk-query-selection", action="store_true")
    parser.add_argument("--use-prototype-deep-query-guidance", action="store_true")
    parser.add_argument("--disable-text-guided-subprototype-fusion", action="store_true")
    parser.add_argument("--use-subprototype-context-fusion", action="store_true")
    parser.add_argument("--use-prototype-box-residual", action="store_true")
    parser.add_argument("--use-prototype-feature-residual", action="store_true")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/eval_dino_fsod_coco")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_ablation_preset(args)
    coco_root = resolve_project_path(args.coco_root)
    dino_checkpoint = resolve_default_dino_checkpoint(args)
    annotation_path = coco_root / "annotations" / "novel_val.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Missing COCO novel val annotation: {annotation_path}")

    visual_path = resolve_project_path(args.visual_prototype_dir) / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_visual_prototypes.pt"
    text_path = resolve_project_path(args.text_prototype_dir) / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_text_prototypes.pt"
    visual_payload = load_checkpoint(visual_path)
    text_payload = load_checkpoint(text_path)
    class_ids = visual_payload["class_ids"].long()
    text_ids = text_payload["class_ids"].long()
    if class_ids.tolist() != text_ids.tolist():
        raise ValueError(f"class_ids mismatch: {class_ids.tolist()} vs {text_ids.tolist()}")

    model = DINOPrototypeFSODDetector(
        backend=args.backend,
        dino_repo_dir=str(resolve_project_path(args.dino_repo_dir)),
        dino_config=str(resolve_project_path(args.dino_config)),
        dino_checkpoint=str(dino_checkpoint) if dino_checkpoint else None,
        dino_checkpoint_load_mode=args.dino_checkpoint_load_mode,
        dino_visual_transfer_checkpoint=(
            str(resolve_project_path(args.dino_visual_transfer_checkpoint))
            if args.dino_visual_transfer_checkpoint
            else None
        ),
        weights_path=str(resolve_project_path(args.weights_path)),
        dinov2_repo_dir=str(resolve_project_path(args.dinov2_repo_dir)),
        num_queries=args.num_queries,
        use_dino_objectness_prior=args.use_dino_objectness_prior,
        use_prototype_query_prior=args.use_prototype_query_prior,
        use_small_object_prototype_query_prior=args.use_small_object_prototype_query_prior,
        use_prototype_topk_query_selection=args.use_prototype_topk_query_selection,
        use_prototype_deep_query_guidance=args.use_prototype_deep_query_guidance,
        use_text_guided_subprototype_fusion=not args.disable_text_guided_subprototype_fusion,
        use_subprototype_context_fusion=args.use_subprototype_context_fusion,
        use_prototype_box_residual=args.use_prototype_box_residual,
        use_prototype_feature_residual=args.use_prototype_feature_residual,
        prototype_classifier_style=args.prototype_classifier_style,
        use_dino_dn=args.use_dino_dn,
        train_dino_decoder_layers=args.train_dino_decoder_layers,
    ).to(args.device)
    checkpoint = load_checkpoint(resolve_project_path(args.checkpoint))
    load_model_checkpoint(model, checkpoint)
    model.eval()

    visual_prototypes = visual_payload["prototypes"].float().to(args.device)
    text_prototypes = text_payload["prototypes"].float().to(args.device)
    visual_role_subprototypes = visual_payload.get("role_subprototypes")
    if visual_role_subprototypes is not None:
        visual_role_subprototypes = visual_role_subprototypes.float().to(args.device)
    coco_gt = COCO(str(annotation_path))
    image_ids = coco_gt.getImgIds()
    if args.max_images is not None:
        image_ids = image_ids[: args.max_images]

    predictions = []
    with torch.no_grad():
        for image_id in image_ids:
            image_meta = coco_gt.loadImgs([image_id])[0]
            image_path = resolve_image_path(coco_root, image_meta["file_name"])
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess_image(image, args.image_size).unsqueeze(0).to(args.device)
            outputs = model(tensor, visual_prototypes, text_prototypes, visual_role_subprototypes)
            class_logits = select_class_logits(outputs, args.classification_output)
            predictions.extend(
                predictions_to_coco(
                    image_id=image_id,
                    class_ids=class_ids.tolist(),
                    class_logits=class_logits[0].detach().cpu(),
                    pred_boxes=outputs["pred_boxes"][0].detach().cpu(),
                    image_size=image.size,
                    score_threshold=args.score_threshold,
                    nms_threshold=args.nms_threshold,
                    topk=args.topk,
                )
            )

    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_predictions.json"
    pred_path.write_text(json.dumps(predictions), encoding="utf-8")
    coco_dt = coco_gt.loadRes(str(pred_path)) if predictions else coco_gt.loadRes([])
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = class_ids.tolist()
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.stats.tolist()
    summary = {
        "shot": args.shot,
        "seed": args.seed,
        "checkpoint": str(resolve_project_path(args.checkpoint)),
        "classification_output": args.classification_output,
        "num_images": len(image_ids),
        "num_predictions": len(predictions),
        "prediction_json": str(pred_path),
        "mAP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "AP_small": float(stats[3]),
        "AP_medium": float(stats[4]),
        "AP_large": float(stats[5]),
    }
    summary_path = output_dir / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def select_class_logits(outputs: dict, classification_output: str) -> torch.Tensor:
    if classification_output == "ours":
        return outputs.get("class_logits_ours", outputs["class_logits"])
    if classification_output == "zhang":
        return outputs.get("class_logits_zhang", outputs["class_logits"])
    raise ValueError("classification_output must be 'ours' or 'zhang'")


def preprocess_image(image: Image.Image, image_size: int) -> torch.Tensor:
    resized = TF.resize(image, [image_size, image_size], antialias=True)
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def apply_ablation_preset(args: argparse.Namespace) -> None:
    if args.use_safe_prototype_guidance:
        args.use_dino_objectness_prior = True
        args.use_prototype_box_residual = True
        args.use_prototype_feature_residual = True


def resolve_default_dino_checkpoint(args: argparse.Namespace) -> Path | None:
    if args.backend != "external":
        return None
    if args.dino_checkpoint:
        return resolve_project_path(args.dino_checkpoint)

    candidates = [
        PROJECT_ROOT / "DINO_models" / "checkpoint0033_4scale.pth",
        PROJECT_ROOT / "DINO_models" / "checkpoint0023_4scale.pth",
        PROJECT_ROOT / "DINO_models" / "checkpoint0011_4scale.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            print(f"No --dino-checkpoint provided; using default external DINO checkpoint: {candidate}")
            return candidate
    raise FileNotFoundError(
        "External DINO backend needs a pretrained DINO checkpoint. "
        "Pass --dino-checkpoint, for example DINO_models/checkpoint0033_4scale.pth."
    )


def load_checkpoint(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint/prototype not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model_checkpoint(model: torch.nn.Module, checkpoint: dict) -> None:
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint architecture does not match evaluation flags. "
            "Use the same ablation flags for training and evaluation. "
            f"Missing keys: {missing[:10]}; unexpected keys: {unexpected[:10]}"
        )


if __name__ == "__main__":
    main()
