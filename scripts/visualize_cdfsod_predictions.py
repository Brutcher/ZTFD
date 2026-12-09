import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import nms
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from losses.box_ops import box_cxcywh_to_xyxy
from models.detectors import MultimodalFSODDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize CDFSOD detector predictions on test images.")
    parser.add_argument("--dataset-root", required=True, help="Path to one CDFSOD domain, e.g. CDFSOD-benchmark/DIOR")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--shot", type=int, default=5, choices=[1, 5, 10])
    parser.add_argument("--visual-prototype", default=None)
    parser.add_argument("--text-prototype", default=None)
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--num-images", type=int, default=10)
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = _resolve_project_path(args.dataset_root)
    domain = dataset_root.name
    checkpoint_path = _resolve_project_path(args.checkpoint)
    visual_path = _resolve_project_path(
        args.visual_prototype or f"outputs/visual_prototypes/{domain}_{args.shot}shot_visual_prototypes.pt"
    )
    text_path = _resolve_project_path(
        args.text_prototype or f"outputs/text_prototypes/{domain}_text_prototypes.pt"
    )
    output_dir = _resolve_project_path(args.output_dir or f"outputs/prediction_vis/{domain}")
    weights_path = _resolve_project_path(args.weights_path)
    dinov2_repo_dir = _resolve_project_path(args.dinov2_repo_dir)

    for path, label in [
        (dataset_root, "CDFSOD domain root"),
        (checkpoint_path, "checkpoint"),
        (visual_path, "visual prototype"),
        (text_path, "text prototype"),
        (weights_path, "DINOv2 weights"),
        (dinov2_repo_dir / "hubconf.py", "DINOv2 local hubconf.py"),
    ]:
        _require_path(path, label)

    visual_payload = _load_checkpoint(visual_path)
    text_payload = _load_checkpoint(text_path)
    visual_prototypes = visual_payload["prototypes"].to(args.device)
    text_prototypes = text_payload["prototypes"].to(args.device)
    class_ids = visual_payload["class_ids"].long()
    text_class_ids = text_payload["class_ids"].long()
    if class_ids.tolist() != text_class_ids.tolist():
        raise ValueError(f"class_ids mismatch: {class_ids.tolist()} vs {text_class_ids.tolist()}")

    annotation = load_annotation(dataset_root, split="test")
    category_names = category_names_for_class_ids(annotation, class_ids.tolist())
    test_images = annotation.get("images", [])[: args.num_images]

    model = MultimodalFSODDetector(
        weights_path=str(weights_path),
        dinov2_repo_dir=str(dinov2_repo_dir),
        num_queries=args.num_queries,
    ).to(args.device)
    checkpoint = _load_checkpoint(checkpoint_path)
    load_model_checkpoint(model, checkpoint)
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for image_meta in test_images:
            image_path = resolve_image_path(dataset_root, image_meta["file_name"])
            image = Image.open(image_path).convert("RGB")
            tensor = preprocess_image(image, image_size=args.image_size).unsqueeze(0).to(args.device)
            outputs = model(tensor, visual_prototypes, text_prototypes)

            boxes, scores, labels = postprocess_predictions(
                outputs["class_logits"][0].detach().cpu(),
                outputs["pred_boxes"][0].detach().cpu(),
                image_size=image.size,
                score_threshold=args.score_threshold,
                nms_threshold=args.nms_threshold,
                topk=args.topk,
            )
            drawn = draw_predictions(image, boxes, scores, labels, category_names)
            output_path = output_dir / image_meta["file_name"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            drawn.save(output_path)

            rows.append(
                {
                    "image_id": image_meta["id"],
                    "file_name": image_meta["file_name"],
                    "image_path": str(image_path),
                    "output_path": str(output_path),
                    "num_predictions": int(scores.numel()),
                    "scores": [float(v) for v in scores.tolist()],
                    "labels": [int(v) for v in labels.tolist()],
                }
            )
            print(f"{domain}: {image_meta['file_name']} -> {scores.numel()} predictions")

    summary = {
        "dataset": domain,
        "checkpoint": str(checkpoint_path),
        "visual_prototype": str(visual_path),
        "text_prototype": str(text_path),
        "score_threshold": args.score_threshold,
        "nms_threshold": args.nms_threshold,
        "topk": args.topk,
        "rows": rows,
    }
    summary_path = output_dir / "prediction_vis_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "summary": str(summary_path)}, ensure_ascii=False, indent=2))


def load_annotation(dataset_root: Path, split: str) -> dict:
    annotation_path = dataset_root / "annotations" / f"{split}.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation not found: {annotation_path}")
    return json.loads(annotation_path.read_text(encoding="utf-8"))


def category_names_for_class_ids(annotation: dict, class_ids):
    categories = {int(item["id"]): item.get("name", str(item["id"])) for item in annotation.get("categories", [])}
    return {idx: categories.get(int(class_id), str(class_id)) for idx, class_id in enumerate(class_ids)}


def preprocess_image(image: Image.Image, image_size: int) -> torch.Tensor:
    resized = TF.resize(image, [image_size, image_size], antialias=True)
    tensor = TF.to_tensor(resized)
    return TF.normalize(
        tensor,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )


def postprocess_predictions(
    class_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    image_size,
    score_threshold: float,
    nms_threshold: float,
    topk: int,
):
    probs = class_logits.softmax(dim=-1)
    foreground_probs = probs[:, :-1]
    scores, labels = foreground_probs.max(dim=-1)
    keep = scores >= score_threshold
    if keep.sum() == 0:
        return pred_boxes.new_zeros((0, 4)), scores.new_zeros((0,)), labels.new_zeros((0,), dtype=torch.long)

    boxes = pred_boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    boxes_xyxy = box_cxcywh_to_xyxy(boxes).clamp(0.0, 1.0)
    width, height = image_size
    scale = boxes_xyxy.new_tensor([width, height, width, height])
    boxes_xyxy = boxes_xyxy * scale

    keep_indices = batched_class_nms(boxes_xyxy, scores, labels, nms_threshold)
    keep_indices = keep_indices[:topk]
    return boxes_xyxy[keep_indices], scores[keep_indices], labels[keep_indices]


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


def draw_predictions(image: Image.Image, boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, category_names: dict) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        x1, y1, x2, y2 = box
        name = category_names.get(int(label), str(label))
        text = f"{name}: {score:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        text_bbox = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle(text_bbox, fill="red")
        draw.text((x1, y1), text, fill="white", font=font)
    return canvas


def resolve_image_path(root: Path, file_name: str) -> Path:
    candidates = [
        root / "test" / file_name,
        root / "train" / file_name,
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
