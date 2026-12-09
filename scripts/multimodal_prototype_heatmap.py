import argparse
import json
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

from models.backbones import DINOv2Backbone
from models.detectors.dino_prototype_fsod import zhang_text_guided_subprototype_alignment
from models.modules import MultimodalPrototypeFusion, PrototypeInteractionModule, TextGuidedSubprototypeCrossAttention


Box = Tuple[float, float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate heatmaps from multimodal prototypes and COCO image features.")
    parser.add_argument("--dataset-root", default="MS-COCO")
    parser.add_argument("--visual-prototype", required=True, help="Visual prototype checkpoint .pt")
    parser.add_argument("--text-prototype", required=True, help="Text prototype checkpoint .pt")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Trained detector checkpoint. Loads prototype_interaction and prototype_fusion weights from it.",
    )
    parser.add_argument("--category-id", type=int, default=None)
    parser.add_argument("--category-name", default=None)
    parser.add_argument("--query-split", default="val2017")
    parser.add_argument("--query-annotation", default=None)
    parser.add_argument("--max-query-images", type=int, default=20)
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument(
        "--prototype-branch",
        choices=["fused", "visual_enhanced", "text_enhanced", "average"],
        default="fused",
        help="Which multimodal prototype vector to compare with image patches.",
    )
    parser.add_argument(
        "--use-text-guided-subprototypes",
        action="store_true",
        help="Build fused prototypes through text-guided visual role subprototype selection when available.",
    )
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument(
        "--normalize",
        choices=["minmax", "positive"],
        default="minmax",
        help="Heatmap normalization. minmax shows relative activation; positive clamps negative similarity to 0.",
    )
    parser.add_argument("--save-raw", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_project_path(args.dataset_root)
    visual_path = resolve_project_path(args.visual_prototype)
    text_path = resolve_project_path(args.text_prototype)
    checkpoint_path = resolve_project_path(args.checkpoint) if args.checkpoint else None
    weights_path = resolve_project_path(args.weights_path)
    dinov2_repo_dir = resolve_project_path(args.dinov2_repo_dir)
    require_path(dataset_root, "MS-COCO dataset root")
    require_path(visual_path, "visual prototype checkpoint")
    require_path(text_path, "text prototype checkpoint")
    if checkpoint_path is not None:
        require_path(checkpoint_path, "trained detector checkpoint")
    require_path(weights_path, "DINOv2 weights")
    require_path(dinov2_repo_dir / "hubconf.py", "DINOv2 local hubconf.py")

    query_annotation = resolve_query_annotation(dataset_root, args.query_split, args.query_annotation)
    query_data = load_coco_json(query_annotation)
    categories = category_maps(query_data)
    category_id = resolve_category_id(args.category_id, args.category_name, categories)
    category_name = categories.get(category_id, str(category_id))

    visual_payload = load_checkpoint(visual_path)
    text_payload = load_checkpoint(text_path)
    visual_proto, text_proto, visual_role_subprototypes, shared_class_ids = align_prototype_payloads(visual_payload, text_payload)
    class_index = class_index_for(shared_class_ids, category_id)

    interaction = PrototypeInteractionModule(
        visual_dim=visual_proto.shape[-1],
        text_dim=text_proto.shape[-1],
        out_dim=512,
    ).to(args.device)
    fusion = MultimodalPrototypeFusion(d_model=512, hidden_dim=512).to(args.device)
    text_guided_attention = TextGuidedSubprototypeCrossAttention(d_model=512).to(args.device)
    checkpoint_load_info = None
    if checkpoint_path is not None:
        checkpoint_load_info = load_trained_multimodal_weights(
            checkpoint_path=checkpoint_path,
            interaction=interaction,
            fusion=fusion,
            text_guided_attention=text_guided_attention,
        )
    interaction.eval()
    fusion.eval()
    text_guided_attention.eval()

    backbone = DINOv2Backbone(
        weights_path=str(weights_path),
        repo_dir=str(dinov2_repo_dir),
        feature_dim=visual_proto.shape[-1],
    ).to(args.device)
    backbone.eval()

    with torch.no_grad():
        visual_tensor = visual_proto.to(args.device)
        text_tensor = text_proto.to(args.device)
        role_tensor = visual_role_subprototypes.to(args.device) if visual_role_subprototypes is not None else None
        if args.use_text_guided_subprototypes and role_tensor is not None:
            visual_enhanced, text_enhanced, _, _, loss_rel, debug = zhang_text_guided_subprototype_alignment(
                visual_role_subprototypes=role_tensor,
                text_prototypes=text_tensor,
                prototype_interaction=interaction,
                text_guided_attention=text_guided_attention,
            )
            visual_aligned = visual_enhanced
            text_aligned = text_enhanced
        else:
            visual_aligned, text_aligned, visual_enhanced, text_enhanced, loss_rel, debug = interaction(
                visual_tensor,
                text_tensor,
            )
        fused_prototypes, fusion_gate = fusion(visual_enhanced, text_enhanced)
        multimodal_prototypes = select_multimodal_branch(
            visual_enhanced=visual_enhanced,
            text_enhanced=text_enhanced,
            fused=fused_prototypes,
            branch=args.prototype_branch,
        )
        target_prototype = multimodal_prototypes[class_index].detach()

    output_dir = resolve_project_path(
        args.output_dir
        or f"outputs/multimodal_prototype_heatmaps/coco_{sanitize_name(category_name)}_{args.prototype_branch}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    query_records = select_query_records(
        dataset_root=dataset_root,
        data=query_data,
        category_id=category_id,
        image_size=args.image_size,
        max_images=args.max_query_images,
    )
    if not query_records:
        raise RuntimeError(f"No query images with category {category_id} found in {query_annotation}")

    heatmap_records = []
    with torch.no_grad():
        for index, record in enumerate(query_records):
            image_tensor = load_image_tensor(record["image_path"], args.image_size).to(args.device)
            backbone_output = backbone(image_tensor[None])
            feature_map = backbone_output["feature_map"] if isinstance(backbone_output, dict) else backbone_output
            aligned_feature_map = project_feature_map_to_multimodal_space(feature_map, interaction)
            similarity_map = prototype_similarity_map(aligned_feature_map, target_prototype)
            heatmap_records.append(
                save_heatmap_outputs(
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
            )

    summary = {
        "dataset_root": str(dataset_root),
        "query_annotation": str(query_annotation),
        "visual_prototype": str(visual_path),
        "text_prototype": str(text_path),
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_load_info": checkpoint_load_info,
        "category_id": category_id,
        "category_name": category_name,
        "prototype_branch": args.prototype_branch,
        "use_text_guided_subprototypes": bool(args.use_text_guided_subprototypes),
        "role_subprototypes_available": visual_role_subprototypes is not None,
        "shared_class_ids": shared_class_ids.detach().cpu().tolist(),
        "relational_loss": float(loss_rel.detach().cpu().item()),
        "relational_valid": bool(debug["relational_valid"]),
        "fusion_gate_shape": list(fusion_gate.shape),
        "num_query_images": len(query_records),
        "heatmaps": heatmap_records,
        "outputs": {
            "summary": str(output_dir / "summary.json"),
            "output_dir": str(output_dir),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def align_prototype_payloads(visual_payload: dict, text_payload: dict):
    visual_proto = visual_payload["prototypes"].float()
    text_proto = text_payload["prototypes"].float()
    visual_class_ids = visual_payload["class_ids"].long()
    text_class_ids = text_payload["class_ids"].long()

    text_by_id = {int(class_id): index for index, class_id in enumerate(text_class_ids.tolist())}
    visual_indices = []
    text_indices = []
    shared_ids = []
    for visual_index, class_id in enumerate(visual_class_ids.tolist()):
        if int(class_id) not in text_by_id:
            continue
        visual_indices.append(visual_index)
        text_indices.append(text_by_id[int(class_id)])
        shared_ids.append(int(class_id))

    if not shared_ids:
        raise RuntimeError("No shared class ids between visual and text prototype checkpoints.")
    role_subprototypes = visual_payload.get("role_subprototypes")
    aligned_roles = role_subprototypes[visual_indices].float() if role_subprototypes is not None else None
    return (
        visual_proto[visual_indices],
        text_proto[text_indices],
        aligned_roles,
        torch.tensor(shared_ids, dtype=torch.long),
    )


def class_index_for(class_ids: torch.Tensor, category_id: int) -> int:
    matches = (class_ids == int(category_id)).nonzero(as_tuple=False).flatten()
    if matches.numel() != 1:
        raise ValueError(f"Category id {category_id} is not available in shared prototypes: {class_ids.tolist()}")
    return int(matches[0].item())


def select_multimodal_branch(
    visual_enhanced: torch.Tensor,
    text_enhanced: torch.Tensor,
    fused: torch.Tensor,
    branch: str,
) -> torch.Tensor:
    if branch == "fused":
        return F.normalize(fused, dim=-1)
    if branch == "visual_enhanced":
        return F.normalize(visual_enhanced, dim=-1)
    if branch == "text_enhanced":
        return F.normalize(text_enhanced, dim=-1)
    return F.normalize(0.5 * (visual_enhanced + text_enhanced), dim=-1)


def load_trained_multimodal_weights(
    checkpoint_path: Path,
    interaction: PrototypeInteractionModule,
    fusion: MultimodalPrototypeFusion,
    text_guided_attention: TextGuidedSubprototypeCrossAttention | None = None,
) -> dict:
    checkpoint = load_checkpoint(checkpoint_path)
    state_dict = checkpoint.get("model", checkpoint)
    interaction_state = extract_prefixed_state(
        state_dict,
        suffix=".prototype_interaction.",
        fallback_prefixes=[
            "detector.prototype_interaction.",
            "detector.detector.prototype_interaction.",
            "prototype_interaction.",
        ],
    )
    fusion_state = extract_prefixed_state(
        state_dict,
        suffix=".prototype_fusion.",
        fallback_prefixes=[
            "detector.prototype_fusion.",
            "detector.detector.prototype_fusion.",
            "prototype_fusion.",
        ],
    )
    text_guided_attention_state = {}
    if text_guided_attention is not None:
        text_guided_attention_state = extract_prefixed_state(
            state_dict,
            suffix=".text_guided_subprototype_attention.",
            fallback_prefixes=[
                "detector.text_guided_subprototype_attention.",
                "detector.detector.text_guided_subprototype_attention.",
                "text_guided_subprototype_attention.",
            ],
        )
    if not interaction_state:
        raise RuntimeError(f"No prototype_interaction weights found in checkpoint: {checkpoint_path}")
    if not fusion_state:
        raise RuntimeError(f"No prototype_fusion weights found in checkpoint: {checkpoint_path}")

    interaction_missing, interaction_unexpected = interaction.load_state_dict(interaction_state, strict=False)
    fusion_missing, fusion_unexpected = fusion.load_state_dict(fusion_state, strict=False)
    attention_missing = []
    attention_unexpected = []
    if text_guided_attention is not None and text_guided_attention_state:
        attention_missing, attention_unexpected = text_guided_attention.load_state_dict(text_guided_attention_state, strict=False)
    if interaction_unexpected:
        raise RuntimeError(f"Unexpected prototype_interaction keys: {interaction_unexpected[:10]}")
    if fusion_unexpected:
        raise RuntimeError(f"Unexpected prototype_fusion keys: {fusion_unexpected[:10]}")
    if attention_unexpected:
        raise RuntimeError(f"Unexpected text_guided_subprototype_attention keys: {attention_unexpected[:10]}")
    return {
        "interaction_keys": len(interaction_state),
        "fusion_keys": len(fusion_state),
        "text_guided_attention_keys": len(text_guided_attention_state),
        "interaction_missing": list(interaction_missing),
        "fusion_missing": list(fusion_missing),
        "text_guided_attention_missing": list(attention_missing),
    }


def extract_prefixed_state(
    state_dict: dict,
    suffix: str,
    fallback_prefixes: Sequence[str],
) -> dict:
    extracted = {}
    for key, value in state_dict.items():
        if suffix in key:
            new_key = key.split(suffix, 1)[1]
            extracted[new_key] = value
    if extracted:
        return extracted

    for prefix in fallback_prefixes:
        extracted = {}
        for key, value in state_dict.items():
            if key.startswith(prefix):
                extracted[key[len(prefix):]] = value
        if extracted:
            return extracted
    return {}


def project_feature_map_to_multimodal_space(feature_map: torch.Tensor, interaction: PrototypeInteractionModule) -> torch.Tensor:
    if feature_map.dim() != 4 or feature_map.shape[0] != 1:
        raise ValueError("feature_map must be [1, C, H, W]")
    batch, channels, height, width = feature_map.shape
    tokens = feature_map.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
    projected = interaction.alignment.aligner.visual_proj(tokens.float())
    projected = F.normalize(projected, dim=-1)
    return projected.reshape(batch, height, width, -1).permute(0, 3, 1, 2)


def prototype_similarity_map(feature_map: torch.Tensor, prototype: torch.Tensor) -> torch.Tensor:
    feature = F.normalize(feature_map[0].float(), dim=0)
    proto = F.normalize(prototype.float().to(feature.device), dim=0)
    return torch.einsum("chw,c->hw", feature, proto).detach().cpu()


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


def resolve_query_annotation(dataset_root: Path, query_split: str, explicit: Optional[str]) -> Path:
    if explicit:
        path = resolve_annotation_path(dataset_root, explicit)
        require_path(path, "query annotation file")
        return path
    aliases = {
        "train": ["train.json", "instances_train2017.json"],
        "train2017": ["instances_train2017.json", "train.json"],
        "val": ["instances_val2017.json", "test.json", "novel_val.json"],
        "val2017": ["instances_val2017.json", "test.json", "novel_val.json"],
        "test": ["test.json", "instances_val2017.json", "novel_val.json"],
        "novel_val": ["novel_val.json", "instances_val2017.json"],
    }
    names = aliases.get(query_split.lower(), [f"{query_split}.json"])
    candidates = [dataset_root / "annotations" / name for name in names]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find query annotation: " + ", ".join(str(path) for path in candidates))


def resolve_annotation_path(dataset_root: Path, value: str) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        return raw
    project_path = resolve_project_path(raw)
    if project_path.exists():
        return project_path
    return dataset_root / raw


def resolve_image_path(root: Path, file_name: str) -> Path:
    candidates = [
        root / "train" / file_name,
        root / "test" / file_name,
        root / "train2017" / file_name,
        root / "val2017" / file_name,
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


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def sanitize_name(value: str) -> str:
    return value.lower().replace(" ", "_").replace("/", "_")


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
