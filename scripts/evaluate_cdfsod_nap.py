import argparse
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import nms
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from losses.box_ops import box_cxcywh_to_xyxy
from models.detectors import MultimodalFSODDetector


DEFAULT_DOMAINS = ["ArTaxOr", "clipart1k", "DIOR", "FISH", "NEU-DET", "UODD"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CDFSOD nAP for 1/5/10-shot checkpoints.")
    parser.add_argument("--dataset-root", default="CDFSOD-benchmark")
    parser.add_argument("--domains", nargs="+", default=DEFAULT_DOMAINS)
    parser.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10], choices=[1, 5, 10])
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint used for all requested shots.")
    parser.add_argument("--visual-prototype-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-prototype-dir", default="outputs/text_prototypes")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/eval_nap")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = _resolve_project_path(args.dataset_root)
    checkpoint_dir = _resolve_project_path(args.checkpoint_dir)
    output_dir = _resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for shot in args.shots:
        checkpoint_path = _resolve_project_path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(checkpoint_dir, shot)
        print(f"Evaluating shot={shot} checkpoint={checkpoint_path}")
        shot_rows = []
        for domain in args.domains:
            row = evaluate_domain(args, dataset_root, checkpoint_path, domain, shot, output_dir)
            shot_rows.append(row)
            print(
                f"shot={shot} domain={domain} "
                f"nAP={row['nAP']:.4f} AP50={row['AP50']:.4f} AP75={row['AP75']:.4f}"
            )

        valid_rows = [row for row in shot_rows if row["nAP"] >= 0]
        avg_nap = sum(row["nAP"] for row in valid_rows) / max(len(valid_rows), 1)
        all_results[str(shot)] = {
            "checkpoint": str(checkpoint_path),
            "Avg_nAP": avg_nap,
            "domains": shot_rows,
        }

    summary = {
        "metric": "nAP is COCO AP@[0.50:0.95] over each target domain's novel categories.",
        "shots": all_results,
    }
    summary_path = output_dir / "cdfsod_nap_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved summary: {summary_path}")


def evaluate_domain(args, dataset_root: Path, checkpoint_path: Path, domain: str, shot: int, output_dir: Path) -> dict:
    domain_root = dataset_root / domain
    annotation_path = domain_root / "annotations" / "test.json"
    _require_path(annotation_path, f"{domain} test annotation")

    visual_path = find_visual_prototype(_resolve_project_path(args.visual_prototype_dir), domain, shot)
    text_path = find_text_prototype(_resolve_project_path(args.text_prototype_dir), domain, shot)
    visual_payload = _load_checkpoint(visual_path)
    text_payload = _load_checkpoint(text_path)
    class_ids = visual_payload["class_ids"].long()
    text_class_ids = text_payload["class_ids"].long()
    if class_ids.tolist() != text_class_ids.tolist():
        raise ValueError(f"class_ids mismatch for {domain}: {class_ids.tolist()} vs {text_class_ids.tolist()}")

    visual_prototypes = visual_payload["prototypes"].to(args.device)
    text_prototypes = text_payload["prototypes"].to(args.device)
    model = build_model(args, checkpoint_path)
    coco_gt = COCO(str(annotation_path))
    image_ids = coco_gt.getImgIds()
    if args.max_images is not None:
        image_ids = image_ids[: args.max_images]

    predictions = []
    with torch.no_grad():
        for image_id in image_ids:
            image_meta = coco_gt.loadImgs([image_id])[0]
            image_path = resolve_image_path(domain_root, image_meta["file_name"])
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess_image(image, args.image_size).unsqueeze(0).to(args.device)
            outputs = model(tensor, visual_prototypes, text_prototypes)
            predictions.extend(
                predictions_to_coco(
                    image_id=image_id,
                    class_ids=class_ids.tolist(),
                    class_logits=outputs["class_logits"][0].detach().cpu(),
                    pred_boxes=outputs["pred_boxes"][0].detach().cpu(),
                    image_size=image.size,
                    score_threshold=args.score_threshold,
                    nms_threshold=args.nms_threshold,
                    topk=args.topk,
                )
            )

    pred_path = output_dir / f"{domain}_{shot}shot_predictions.json"
    pred_path.write_text(json.dumps(predictions), encoding="utf-8")
    if predictions:
        coco_dt = coco_gt.loadRes(str(pred_path))
    else:
        coco_dt = coco_gt.loadRes([])

    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = class_ids.tolist()
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats.tolist()
    return {
        "domain": domain,
        "shot": shot,
        "num_images": len(image_ids),
        "num_predictions": len(predictions),
        "visual_prototype": str(visual_path),
        "text_prototype": str(text_path),
        "prediction_json": str(pred_path),
        "nAP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "AP_small": float(stats[3]),
        "AP_medium": float(stats[4]),
        "AP_large": float(stats[5]),
    }


def build_model(args, checkpoint_path: Path):
    model = MultimodalFSODDetector(
        weights_path=str(_resolve_project_path(args.weights_path)),
        dinov2_repo_dir=str(_resolve_project_path(args.dinov2_repo_dir)),
        num_queries=args.num_queries,
    ).to(args.device)
    checkpoint = _load_checkpoint(checkpoint_path)
    load_model_checkpoint(model, checkpoint)
    model.eval()
    return model


def load_model_checkpoint(model, checkpoint: dict) -> None:
    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"], strict=True)
        return
    if "trainable_model" in checkpoint:
        missing, unexpected = model.load_state_dict(checkpoint["trainable_model"], strict=False)
        unexpected = [name for name in unexpected if not name.startswith("query_extractor.backbone")]
        if unexpected:
            raise RuntimeError(f"Unexpected checkpoint keys: {unexpected[:10]}")
        trainable_missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name in missing
        ]
        if trainable_missing:
            raise RuntimeError(f"Missing trainable checkpoint keys: {trainable_missing[:10]}")
        return
    raise KeyError("Checkpoint must contain either 'model' or 'trainable_model'")


def predictions_to_coco(
    image_id,
    class_ids,
    class_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    image_size,
    score_threshold: float,
    nms_threshold: float,
    topk: int,
):
    if class_logits.shape[-1] == len(class_ids):
        foreground_probs = class_logits.sigmoid()
    else:
        probs = class_logits.softmax(dim=-1)
        foreground_probs = probs[:, :-1]
    scores, labels = foreground_probs.max(dim=-1)
    keep = scores >= score_threshold
    if keep.sum() == 0:
        return []

    boxes = pred_boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    boxes_xyxy = box_cxcywh_to_xyxy(boxes).clamp(0.0, 1.0)
    width, height = image_size
    scale = boxes_xyxy.new_tensor([width, height, width, height])
    boxes_xyxy = boxes_xyxy * scale

    keep_indices = batched_class_nms(boxes_xyxy, scores, labels, nms_threshold)[:topk]
    boxes_xyxy = boxes_xyxy[keep_indices]
    scores = scores[keep_indices]
    labels = labels[keep_indices]

    predictions = []
    for box, score, label in zip(boxes_xyxy.tolist(), scores.tolist(), labels.tolist()):
        x1, y1, x2, y2 = box
        predictions.append(
            {
                "image_id": image_id,
                "category_id": int(class_ids[int(label)]),
                "bbox": [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))],
                "score": float(score),
            }
        )
    return predictions


def batched_class_nms(boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, threshold: float) -> torch.Tensor:
    keep_all = []
    for label in torch.unique(labels):
        label_indices = torch.nonzero(labels == label, as_tuple=False).flatten()
        kept = nms(boxes[label_indices], scores[label_indices], threshold)
        keep_all.append(label_indices[kept])
    if not keep_all:
        return torch.empty(0, dtype=torch.long)
    keep = torch.cat(keep_all)
    order = scores[keep].argsort(descending=True)
    return keep[order]


def preprocess_image(image: Image.Image, image_size: int) -> torch.Tensor:
    resized = TF.resize(image, [image_size, image_size], antialias=True)
    tensor = TF.to_tensor(resized)
    return TF.normalize(
        tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )


def find_latest_checkpoint(checkpoint_dir: Path, shot: int) -> Path:
    candidates = list(checkpoint_dir.glob(f"cdfsod_shot{shot}_epoch*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found for shot={shot} under {checkpoint_dir}")

    def epoch_number(path: Path) -> int:
        match = re.search(r"epoch(\d+)", path.stem)
        return int(match.group(1)) if match else -1

    return sorted(candidates, key=epoch_number)[-1]


def find_visual_prototype(visual_dir: Path, domain: str, shot: int) -> Path:
    candidates = [
        visual_dir / f"{domain}_{shot}shot_visual_prototypes.pt",
        visual_dir / f"{domain.lower()}_{shot}shot_visual_prototypes.pt",
        visual_dir / f"{domain}_visual_prototypes_{shot}shot.pt",
        visual_dir / f"{domain.lower()}_visual_prototypes_{shot}shot.pt",
    ]
    return first_existing(candidates, f"visual prototype for {domain} {shot}-shot")


def find_text_prototype(text_dir: Path, domain: str, shot: int) -> Path:
    candidates = [
        text_dir / f"{domain}_{shot}shot_text_prototypes.pt",
        text_dir / f"{domain.lower()}_{shot}shot_text_prototypes.pt",
        text_dir / f"{domain}_text_prototypes_{shot}shot.pt",
        text_dir / f"{domain.lower()}_text_prototypes_{shot}shot.pt",
        text_dir / f"{domain}_text_prototypes.pt",
        text_dir / f"{domain.lower()}_text_prototypes.pt",
        text_dir / f"{domain}_text_prototype_smoke.pt",
        text_dir / f"{domain.lower()}_text_prototype_smoke.pt",
    ]
    return first_existing(candidates, f"text prototype for {domain} ({shot}-shot preferred)")


def first_existing(candidates, label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing {label}. Tried:\n" + "\n".join(str(path) for path in candidates))


def resolve_image_path(root: Path, file_name: str) -> Path:
    candidates = [
        root / "test" / file_name,
        root / "train" / file_name,
        root / "val2017" / file_name,
        root / "train2017" / file_name,
        root / "test" / "new_test" / file_name,
        root / "train" / "new_train" / file_name,
        root / file_name,
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = list(root.rglob(file_name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Image not found under {root}: {file_name}")


def _resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def _require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    main()
