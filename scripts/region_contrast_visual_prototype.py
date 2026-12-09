import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.prototypes.visual_prototype import VisualPrototypeModule


Box = Tuple[float, float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate prototype-to-image similarity heatmaps for one visual prototype class."
    )
    parser.add_argument(
        "--dataset-root",
        default="MS-COCO",
        help="Path to MS-COCO root containing annotations/train2017/val2017.",
    )
    parser.add_argument("--shot", type=int, default=5, help="Support shot count.")
    parser.add_argument(
        "--support-seed",
        type=int,
        default=0,
        help="Seed id for COCO FSOD support file, e.g. novel_5_shot_seed0.json.",
    )
    parser.add_argument(
        "--support-annotation",
        default=None,
        help=(
            "Optional support annotation JSON. Defaults to "
            "annotations/novel_{shot}_shot_seed{support_seed}.json, then annotations/{shot}_shot.json."
        ),
    )
    parser.add_argument(
        "--query-annotation",
        default=None,
        help="Optional query annotation JSON. Defaults to COCO instances_val2017.json.",
    )
    parser.add_argument(
        "--build-support-from-train",
        action="store_true",
        help="If no few-shot support JSON exists, sample this category's support instances from instances_train2017.json.",
    )
    parser.add_argument("--category-id", type=int, default=None, help="Target COCO category id.")
    parser.add_argument("--category-name", default=None, help="Target category name. Used when --category-id is absent.")
    parser.add_argument("--query-split", default="val2017", help="Query split alias: val2017, train2017, val, train, test.")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--max-query-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="Random seed used by --build-support-from-train.")
    parser.add_argument("--alpha", type=float, default=0.45, help="Heatmap overlay opacity.")
    parser.add_argument(
        "--normalize",
        choices=["minmax", "positive"],
        default="minmax",
        help="Heatmap normalization. minmax shows relative activation; positive clamps negative similarity to 0.",
    )
    parser.add_argument("--save-raw", action="store_true", help="Also save raw similarity maps as .pt files.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_root = resolve_project_path(args.dataset_root)
    weights_path = resolve_project_path(args.weights_path)
    dinov2_repo_dir = resolve_project_path(args.dinov2_repo_dir)
    require_path(dataset_root, "MS-COCO dataset root")
    require_path(weights_path, "DINOv2 weights")
    require_path(dinov2_repo_dir / "hubconf.py", "DINOv2 local hubconf.py")

    query_annotation = resolve_query_annotation(
        dataset_root=dataset_root,
        query_split=args.query_split,
        explicit=args.query_annotation,
    )
    query_data = load_coco_json(query_annotation)
    support_annotation = resolve_support_annotation_or_none(
        dataset_root=dataset_root,
        shot=args.shot,
        support_seed=args.support_seed,
        explicit=args.support_annotation,
    )
    support_data = load_coco_json(support_annotation) if support_annotation is not None else None
    categories = category_maps(query_data, support_data or {})
    category_id = resolve_category_id(args.category_id, args.category_name, categories)
    category_name = categories.get(category_id, str(category_id))
    if support_data is None:
        if not args.build_support_from_train:
            raise FileNotFoundError(
                "No COCO few-shot support annotation was found. "
                "Pass --support-annotation, prepare novel_{shot}_shot_seed{seed}.json, "
                "or add --build-support-from-train to sample support from instances_train2017.json."
            )
        train_annotation = resolve_query_annotation(dataset_root, "train2017", explicit=None)
        support_annotation = train_annotation
        support_data = build_single_category_support(
            data=load_coco_json(train_annotation),
            category_id=category_id,
            shot=args.shot,
            seed=args.seed,
        )

    output_dir = resolve_project_path(
        args.output_dir
        or f"outputs/prototype_heatmaps/{dataset_root.name}_{args.shot}shot_{category_id}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    module = VisualPrototypeModule(
        weights_path=str(weights_path),
        dinov2_repo_dir=str(dinov2_repo_dir),
        return_debug=True,
    ).to(args.device)
    module.eval()

    support_images, support_boxes, support_labels, support_records = load_support_tensors(
        dataset_root=dataset_root,
        data=support_data,
        category_id=category_id,
        image_size=args.image_size,
    )
    if support_images.numel() == 0:
        raise RuntimeError(f"No support instances found for category {category_id} ({category_name})")

    with torch.no_grad():
        prototypes, class_ids, support_debug = module(
            support_images.to(args.device),
            support_boxes.to(args.device),
            support_labels.to(args.device),
        )
        prototype = prototypes[0].detach()

    if class_ids.numel() != 1 or int(class_ids[0].item()) != category_id:
        raise RuntimeError(f"Unexpected prototype classes: {class_ids.detach().cpu().tolist()}")

    query_records = select_query_records(
        dataset_root=dataset_root,
        data=query_data,
        category_id=category_id,
        image_size=args.image_size,
        max_images=args.max_query_images,
    )
    if not query_records:
        raise RuntimeError(f"No query images with category {category_id} found in split {args.query_split}")

    heatmap_records = []
    with torch.no_grad():
        for index, record in enumerate(query_records):
            image_tensor = load_image_tensor(record["image_path"], args.image_size).to(args.device)
            backbone_output = module.backbone(image_tensor[None])
            feature_map = backbone_output["feature_map"] if isinstance(backbone_output, dict) else backbone_output
            similarity_map = prototype_similarity_map(feature_map, prototype)
            heatmap_record = save_heatmap_outputs(
                similarity_map=similarity_map,
                image_path=record["image_path"],
                image_size=args.image_size,
                target_boxes=record["target_boxes"],
                other_boxes=record["other_boxes"],
                output_dir=output_dir,
                index=index,
                file_name=record["file_name"],
                alpha=args.alpha,
                normalize=args.normalize,
                save_raw=args.save_raw,
            )
            heatmap_records.append(heatmap_record)

    summary = build_summary(
        dataset=dataset_root.name,
        shot=args.shot,
        query_split=args.query_split,
        category_id=category_id,
        category_name=category_name,
        support_annotation=support_annotation,
        query_annotation=query_annotation,
        support_records=support_records,
        query_records=query_records,
        support_debug=support_debug,
        heatmap_records=heatmap_records,
        output_dir=output_dir,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_support_tensors(dataset_root: Path, data: dict, category_id: int, image_size: int):
    images_by_id = {item["id"]: item for item in data.get("images", [])}
    tensors = []
    boxes = []
    labels = []
    records = []
    for annotation in data.get("annotations", []):
        if int(annotation["category_id"]) != category_id:
            continue
        image_meta = images_by_id[annotation["image_id"]]
        image_path = resolve_image_path(dataset_root, image_meta["file_name"])
        original_w, original_h = image_size_from_meta_or_file(image_meta, image_path)
        box = scale_xywh_to_xyxy(annotation["bbox"], original_w, original_h, image_size)
        if box_area(box) <= 0:
            continue
        tensors.append(load_image_tensor(image_path, image_size))
        boxes.append(box)
        labels.append(category_id)
        records.append(
            {
                "file_name": image_meta["file_name"],
                "image_id": image_meta["id"],
                "annotation_id": annotation.get("id"),
                "bbox_xyxy_resized": list(box),
            }
        )
    if not tensors:
        return torch.empty(0), torch.empty(0, 4), torch.empty(0, dtype=torch.long), records
    return (
        torch.stack(tensors, dim=0),
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
        records,
    )


def select_query_records(
    dataset_root: Path,
    data: dict,
    category_id: int,
    image_size: int,
    max_images: int,
) -> List[dict]:
    images_by_id = {item["id"]: item for item in data.get("images", [])}
    anns_by_image: Dict[object, List[dict]] = {}
    for annotation in data.get("annotations", []):
        anns_by_image.setdefault(annotation["image_id"], []).append(annotation)

    records = []
    for image_id, annotations in anns_by_image.items():
        if not any(int(item["category_id"]) == category_id for item in annotations):
            continue
        image_meta = images_by_id[image_id]
        image_path = resolve_image_path(dataset_root, image_meta["file_name"])
        original_w, original_h = image_size_from_meta_or_file(image_meta, image_path)
        target_boxes = []
        other_boxes = []
        for annotation in annotations:
            box = scale_xywh_to_xyxy(annotation["bbox"], original_w, original_h, image_size)
            if box_area(box) <= 0:
                continue
            if int(annotation["category_id"]) == category_id:
                target_boxes.append(box)
            else:
                other_boxes.append(box)
        records.append(
            {
                "image_id": image_id,
                "file_name": image_meta["file_name"],
                "image_path": image_path,
                "target_boxes": target_boxes,
                "other_boxes": other_boxes,
            }
        )
        if len(records) >= max_images:
            break
    return records


def prototype_similarity_map(feature_map: torch.Tensor, prototype: torch.Tensor) -> torch.Tensor:
    if feature_map.dim() != 4 or feature_map.shape[0] != 1:
        raise ValueError("feature_map must be [1, C, H, W]")
    feature = F.normalize(feature_map[0].float(), dim=0)
    proto = F.normalize(prototype.float().to(feature.device), dim=0)
    return torch.einsum("chw,c->hw", feature, proto).detach().cpu()


def save_heatmap_outputs(
    similarity_map: torch.Tensor,
    image_path: Path,
    image_size: int,
    target_boxes: Sequence[Box],
    other_boxes: Sequence[Box],
    output_dir: Path,
    index: int,
    file_name: str,
    alpha: float,
    normalize: str,
    save_raw: bool,
) -> dict:
    stem = f"{index:03d}_{Path(file_name).stem}"
    heatmap = normalize_heatmap(similarity_map, mode=normalize)
    heatmap = F.interpolate(
        heatmap[None, None],
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )[0, 0]

    resized_image = Image.open(image_path).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    heatmap_image = colorize_heatmap(heatmap)
    overlay = Image.blend(resized_image, heatmap_image, alpha=max(0.0, min(1.0, alpha)))
    draw_boxes(overlay, target_boxes=target_boxes, other_boxes=other_boxes)

    heatmap_path = output_dir / f"{stem}_heatmap.png"
    overlay_path = output_dir / f"{stem}_overlay.png"
    raw_path = output_dir / f"{stem}_raw_similarity.pt"
    heatmap_image.save(heatmap_path)
    overlay.save(overlay_path)
    if save_raw:
        torch.save(similarity_map, raw_path)

    return {
        "image_file": file_name,
        "target_boxes": [list(box) for box in target_boxes],
        "other_boxes": [list(box) for box in other_boxes],
        "heatmap": str(heatmap_path),
        "overlay": str(overlay_path),
        "raw_similarity": str(raw_path) if save_raw else None,
    }


def normalize_heatmap(similarity_map: torch.Tensor, mode: str) -> torch.Tensor:
    values = similarity_map.float()
    if mode == "positive":
        values = values.clamp_min(0.0)
    low = values.min()
    high = values.max()
    if float((high - low).abs().item()) < 1e-8:
        return torch.zeros_like(values)
    return (values - low) / (high - low)


def colorize_heatmap(heatmap: torch.Tensor) -> Image.Image:
    values = heatmap.clamp(0.0, 1.0)
    red = (255.0 * values).byte()
    green = (255.0 * (1.0 - (values - 0.5).abs() * 2.0).clamp(0.0, 1.0)).byte()
    blue = (255.0 * (1.0 - values)).byte()
    rgb = torch.stack([red, green, blue], dim=-1).contiguous().numpy()
    return Image.fromarray(rgb, mode="RGB")


def draw_boxes(image: Image.Image, target_boxes: Sequence[Box], other_boxes: Sequence[Box]) -> None:
    draw = ImageDraw.Draw(image)
    for box in other_boxes:
        draw.rectangle([float(v) for v in box], outline=(70, 160, 255), width=2)
    for box in target_boxes:
        draw.rectangle([float(v) for v in box], outline=(255, 40, 40), width=3)


def build_summary(
    dataset: str,
    shot: int,
    query_split: str,
    category_id: int,
    category_name: str,
    support_annotation: Path,
    query_annotation: Path,
    support_records: Sequence[dict],
    query_records: Sequence[dict],
    support_debug: dict,
    heatmap_records: Sequence[dict],
    output_dir: Path,
) -> dict:
    return {
        "dataset": dataset,
        "shot": shot,
        "query_split": query_split,
        "category_id": category_id,
        "category_name": category_name,
        "support_annotation": str(support_annotation),
        "query_annotation": str(query_annotation),
        "num_support_instances": len(support_records),
        "num_query_images": len(query_records),
        "support_attention_region_counts_mean": tensor_mean_list(support_debug.get("decision_region_counts")),
        "heatmaps": list(heatmap_records),
        "outputs": {
            "summary": str(output_dir / "summary.json"),
            "output_dir": str(output_dir),
        },
    }


def load_image_tensor(image_path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    image = TF.resize(image, [image_size, image_size], antialias=True)
    tensor = TF.to_tensor(image)
    return TF.normalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def scale_xywh_to_xyxy(bbox_xywh: Sequence[float], original_w: int, original_h: int, image_size: int) -> Box:
    x, y, width, height = [float(v) for v in bbox_xywh]
    scale_x = image_size / float(original_w)
    scale_y = image_size / float(original_h)
    return (
        max(0.0, x * scale_x),
        max(0.0, y * scale_y),
        min(float(image_size), (x + width) * scale_x),
        min(float(image_size), (y + height) * scale_y),
    )


def box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def category_maps(*datasets: dict) -> Dict[int, str]:
    output = {}
    for data in datasets:
        for item in data.get("categories", []):
            output[int(item["id"])] = item.get("name", str(item["id"]))
    return output


def resolve_category_id(category_id: Optional[int], category_name: Optional[str], categories: Dict[int, str]) -> int:
    if category_id is not None:
        return int(category_id)
    if category_name:
        normalized = category_name.lower()
        matches = [cid for cid, name in categories.items() if name.lower() == normalized]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(f"Unknown category name: {category_name}")
        raise ValueError(f"Ambiguous category name: {category_name}, matches {matches}")
    raise ValueError("Please provide --category-id or --category-name")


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


def image_size_from_meta_or_file(image_meta: dict, image_path: Path) -> Tuple[int, int]:
    width = int(image_meta.get("width", 0) or 0)
    height = int(image_meta.get("height", 0) or 0)
    if width > 0 and height > 0:
        return width, height
    with Image.open(image_path) as image:
        return image.size


def load_coco_json(path: Path) -> dict:
    require_path(path, "annotation file")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_support_annotation(dataset_root: Path, shot: int, support_seed: int, explicit: Optional[str]) -> Path:
    if explicit:
        path = resolve_annotation_path(dataset_root, explicit)
        require_path(path, "support annotation file")
        return path

    candidates = [
        dataset_root / "annotations" / f"novel_{shot}_shot_seed{support_seed}.json",
        dataset_root / "annotations" / f"{shot}_shot.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find COCO support annotation. Expected one of: "
        + ", ".join(str(path) for path in candidates)
        + ". Run scripts/prepare_coco_fsod_splits.py or pass --support-annotation."
    )


def resolve_support_annotation_or_none(
    dataset_root: Path,
    shot: int,
    support_seed: int,
    explicit: Optional[str],
) -> Optional[Path]:
    try:
        return resolve_support_annotation(dataset_root, shot, support_seed, explicit)
    except FileNotFoundError:
        if explicit:
            raise
        return None


def build_single_category_support(data: dict, category_id: int, shot: int, seed: int) -> dict:
    rng = random.Random(seed)
    candidates = []
    image_ids = set()
    for annotation in data.get("annotations", []):
        if int(annotation.get("category_id", -1)) != category_id:
            continue
        if int(annotation.get("iscrowd", 0)) == 1:
            continue
        x, y, width, height = [float(v) for v in annotation.get("bbox", [0, 0, 0, 0])]
        if width <= 0 or height <= 0:
            continue
        candidates.append(annotation)
    if len(candidates) < shot:
        raise RuntimeError(f"Category {category_id} has only {len(candidates)} valid train annotations for {shot}-shot.")
    rng.shuffle(candidates)
    selected = sorted(candidates[:shot], key=lambda item: item["id"])
    for annotation in selected:
        image_ids.add(annotation["image_id"])
    images = [item for item in data.get("images", []) if item["id"] in image_ids]
    categories = [item for item in data.get("categories", []) if int(item["id"]) == category_id]
    return {
        "images": images,
        "annotations": selected,
        "categories": categories,
        "info": {
            "description": "Single-category support sampled from COCO train2017 by region_contrast_visual_prototype.py.",
            "shot": shot,
            "seed": seed,
        },
    }


def resolve_query_annotation(dataset_root: Path, query_split: str, explicit: Optional[str]) -> Path:
    if explicit:
        path = resolve_annotation_path(dataset_root, explicit)
        require_path(path, "query annotation file")
        return path

    split = query_split.lower()
    aliases = {
        "train": ["train.json", "instances_train2017.json"],
        "train2017": ["instances_train2017.json", "train.json"],
        "val": ["instances_val2017.json", "test.json", "novel_val.json"],
        "val2017": ["instances_val2017.json", "test.json", "novel_val.json"],
        "test": ["test.json", "instances_val2017.json", "novel_val.json"],
        "novel_val": ["novel_val.json", "instances_val2017.json"],
    }
    names = aliases.get(split, [f"{query_split}.json"])
    candidates = [dataset_root / "annotations" / name for name in names]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find query annotation. Expected one of: "
        + ", ".join(str(path) for path in candidates)
        + ". Pass --query-annotation to use a custom COCO-format file."
    )


def resolve_annotation_path(dataset_root: Path, value: str) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        return raw
    project_path = resolve_project_path(raw)
    if project_path.exists():
        return project_path
    return dataset_root / raw


def tensor_mean_list(value):
    if value is None:
        return None
    tensor = value.detach().float().cpu()
    if tensor.numel() == 0:
        return None
    return [float(item) for item in tensor.mean(dim=0).tolist()]


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


if __name__ == "__main__":
    main()
