import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.prototypes.visual_prototype import PROTOTYPE_METHODS, VisualPrototypeModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build visual prototypes for a CDFSOD domain support split.")
    parser.add_argument("--dataset-root", required=True, help="Path to one CDFSOD domain, e.g. CDFSOD-benchmark/DIOR")
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--split", default=None, help="Annotation split name under annotations/, overriding --shot.")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--image-size", type=int, default=518)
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
    parser.add_argument("--output", default=None)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Support instances per DINOv2 forward pass. Lower this if CUDA memory is insufficient.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = _resolve_project_path(args.dataset_root)
    weights_path = _resolve_project_path(args.weights_path)
    dinov2_repo_dir = _resolve_project_path(args.dinov2_repo_dir)
    domain = dataset_root.name
    prototype_output = _resolve_project_path(
        args.output or f"outputs/visual_prototypes/{domain}_{args.shot}shot_visual_prototypes.pt"
    )
    summary_output = _resolve_project_path(
        args.summary_output or f"outputs/visual_prototypes/{domain}_{args.shot}shot_visual_prototypes.json"
    )

    _require_path(dataset_root, "CDFSOD domain root")
    _require_path(weights_path, "DINOv2 weights")
    _require_path(dinov2_repo_dir / "hubconf.py", "DINOv2 local hubconf.py")

    images, boxes, labels, metas, categories = load_cdfsod_support_batch(
        dataset_root=dataset_root,
        shot=args.shot,
        split=args.split,
        image_size=args.image_size,
    )
    module = VisualPrototypeModule(
        weights_path=str(weights_path),
        dinov2_repo_dir=str(dinov2_repo_dir),
        num_subprototypes=args.num_subprototypes,
        subprototype_epochs=args.subprototype_epochs,
        subprototype_momentum=args.subprototype_momentum,
        subprototype_temperature=args.subprototype_temperature,
        sinkhorn_iters=args.sinkhorn_iters,
        prototype_method=args.prototype_method,
        zentropy_entropy_strength=args.zentropy_entropy_strength,
        zentropy_stability_temperature=args.zentropy_stability_temperature,
        zentropy_background_quantile=args.zentropy_background_quantile,
        zentropy_core_quantile=args.zentropy_core_quantile,
        zentropy_spatial_weight=args.zentropy_spatial_weight,
        zentropy_semantic_weight=args.zentropy_semantic_weight,
        zentropy_instance_weight=args.zentropy_instance_weight,
        zentropy_redundancy_strength=args.zentropy_redundancy_strength,
        masked_zentropy_alpha=args.masked_zentropy_alpha,
        return_debug=False,
    ).to(args.device)
    module.eval()

    with torch.no_grad():
        prototypes, class_ids, batch_summaries, builder_debug = build_prototypes_in_batches(
            module=module,
            images=images,
            boxes=boxes,
            labels=labels,
            device=args.device,
            batch_size=args.batch_size,
        )

    prototype_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prototypes": prototypes.detach().cpu(),
            "class_ids": class_ids.detach().cpu(),
            "role_subprototypes": builder_debug["role_subprototypes"].detach().cpu(),
            "role_weights": builder_debug["role_weights"].detach().cpu(),
            "subprototype_type": builder_debug["subprototype_type"],
            "num_subprototypes": int(builder_debug["num_subprototypes"].item()),
            "subprototype_epochs": args.subprototype_epochs,
            "subprototype_momentum": args.subprototype_momentum,
            "subprototype_temperature": args.subprototype_temperature,
            "sinkhorn_iters": args.sinkhorn_iters,
            "prototype_method": args.prototype_method,
            "zentropy_config": zentropy_config_from_args(args),
            "shot": args.shot,
            "split": args.split or f"{args.shot}_shot",
            "dataset": domain,
            "categories": categories,
            "support_files": [meta["image"]["file_name"] for meta in metas],
        },
        prototype_output,
    )

    result = {
        "dataset": domain,
        "shot": args.shot,
        "split": args.split or f"{args.shot}_shot",
        "device": args.device,
        "dataset_root": str(dataset_root),
        "weights_path": str(weights_path),
        "dinov2_repo_dir": str(dinov2_repo_dir),
        "dinov2_model_name": module.backbone.model_name,
        "images_shape": list(images.shape),
        "boxes_shape": list(boxes.shape),
        "labels": labels.detach().cpu().tolist(),
        "batch_size": args.batch_size,
        "num_batches": len(batch_summaries),
        "batch_summaries": batch_summaries,
        "class_ids": class_ids.detach().cpu().tolist(),
        "category_names": {
            str(item["id"]): item.get("name", str(item["id"]))
            for item in categories
        },
        "prototypes_shape": list(prototypes.shape),
        "role_subprototypes_shape": list(builder_debug["role_subprototypes"].shape),
        "role_weights": builder_debug["role_weights"].tolist(),
        "subprototype_type": builder_debug["subprototype_type"],
        "num_subprototypes": int(builder_debug["num_subprototypes"].item()),
        "subprototype_epochs": args.subprototype_epochs,
        "subprototype_momentum": args.subprototype_momentum,
        "subprototype_temperature": args.subprototype_temperature,
        "sinkhorn_iters": args.sinkhorn_iters,
        "prototype_method": args.prototype_method,
        "zentropy_config": zentropy_config_from_args(args),
        "prototype_output": str(prototype_output),
        "support_files": [meta["image"]["file_name"] for meta in metas],
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def zentropy_config_from_args(args: argparse.Namespace) -> dict[str, float | None]:
    return {
        "entropy_strength": args.zentropy_entropy_strength,
        "stability_temperature": args.zentropy_stability_temperature,
        "background_quantile": args.zentropy_background_quantile,
        "core_quantile": args.zentropy_core_quantile,
        "spatial_weight": args.zentropy_spatial_weight,
        "semantic_weight": args.zentropy_semantic_weight,
        "instance_weight": args.zentropy_instance_weight,
        "redundancy_strength": args.zentropy_redundancy_strength,
        "masked_zentropy_alpha": args.masked_zentropy_alpha,
    }


def build_prototypes_in_batches(
    module: VisualPrototypeModule,
    images: torch.Tensor,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    device: str,
    batch_size: int,
):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    instance_vectors = []
    instance_labels = []
    quality_values = {"area_ratio": [], "concentration": [], "detail": []}
    batch_summaries = []
    total = images.shape[0]

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_images = images[start:end].to(device)
        batch_boxes = boxes[start:end].to(device)
        batch_labels = labels[start:end].to(device)

        vectors, quality, _ = module.extract_instance_vectors(batch_images, batch_boxes, batch_labels)
        instance_vectors.append(vectors.detach().cpu())
        instance_labels.append(batch_labels.detach().cpu())
        for key, value in quality.items():
            quality_values[key].append(value.detach().cpu())

        batch_summaries.append(
            {
                "start": start,
                "end": end,
                "size": end - start,
                "class_ids": sorted(set(batch_labels.detach().cpu().tolist())),
            }
        )

        del batch_images, batch_boxes, batch_labels
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    all_vectors = torch.cat(instance_vectors, dim=0)
    all_labels = torch.cat(instance_labels, dim=0)
    all_quality = {key: torch.cat(values, dim=0) for key, values in quality_values.items()}
    prototypes, class_ids, builder_debug = module.prototype_builder.build_from_instances(
        all_vectors,
        all_labels,
        all_quality,
    )
    batch_summaries.append(
        {
            "role_subprototypes_shape": list(builder_debug["role_subprototypes"].shape),
            "role_weights": builder_debug["role_weights"].tolist(),
            "subprototype_type": builder_debug["subprototype_type"],
            "num_subprototypes": int(builder_debug["num_subprototypes"].item()),
            "prototype_method": module.prototype_method,
        }
    )
    return prototypes, class_ids, batch_summaries, builder_debug


def load_cdfsod_support_batch(dataset_root: Path, shot: int, image_size: int, split: str | None = None):
    split_name = split or f"{shot}_shot"
    annotation_path = dataset_root / "annotations" / f"{split_name}.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"Support annotation not found: {annotation_path}")

    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    images_by_id = {item["id"]: item for item in data.get("images", [])}
    categories = data.get("categories", [])

    tensors = []
    boxes = []
    labels = []
    metas = []
    for annotation in data.get("annotations", []):
        image_meta = images_by_id[annotation["image_id"]]
        image_path = resolve_image_path(dataset_root, image_meta["file_name"])
        image = Image.open(image_path).convert("RGB")
        original_w, original_h = image.size

        x, y, width, height = [float(v) for v in annotation["bbox"]]
        if width <= 0 or height <= 0:
            continue
        scale_x = image_size / float(original_w)
        scale_y = image_size / float(original_h)
        box = [
            x * scale_x,
            y * scale_y,
            (x + width) * scale_x,
            (y + height) * scale_y,
        ]

        resized = TF.resize(image, [image_size, image_size], antialias=True)
        tensor = TF.to_tensor(resized)
        tensor = TF.normalize(
            tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        tensors.append(tensor)
        boxes.append(box)
        labels.append(int(annotation["category_id"]))
        metas.append({"image": image_meta, "annotation": annotation, "path": str(image_path)})

    if not tensors:
        raise RuntimeError(f"No valid support instances found in {annotation_path}")
    return (
        torch.stack(tensors, dim=0),
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
        metas,
        categories,
    )


def resolve_image_path(root: Path, file_name: str) -> Path:
    candidates = [
        root / "train" / file_name,
        root / "test" / file_name,
        root / "train2017" / file_name,
        root / "val2017" / file_name,
        root / "train" / "new_train" / file_name,
        root / "test" / "new_test" / file_name,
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


if __name__ == "__main__":
    main()
