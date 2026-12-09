import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cdfsod_query import CDFSODQueryDataset
from losses.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from losses.matcher import HungarianMatcher
from models.detectors import DINOPrototypeFSODDetector
from scripts.evaluate_dino_fsod_coco import load_checkpoint, resolve_default_dino_checkpoint, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze matched query to prototype/subprototype similarity.")
    parser.add_argument("--coco-root", default="MS-COCO")
    parser.add_argument("--backend", choices=["external", "lightweight"], default="external")
    parser.add_argument("--dino-repo-dir", default="DINO-main")
    parser.add_argument("--dino-config", default="DINO-main/config/DINO/DINO_4scale.py")
    parser.add_argument("--dino-checkpoint", default=None)
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Run spec as name=path. Can be passed multiple times.",
    )
    parser.add_argument("--visual-prototype-dir", default="outputs/visual_prototypes")
    parser.add_argument("--text-prototype-dir", default="outputs/text_prototypes")
    parser.add_argument("--weights-path", default="weights/dinov2_vitb14.pth")
    parser.add_argument("--dinov2-repo-dir", default="dinov2-main")
    parser.add_argument("--num-queries", type=int, default=900)
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--max-images", type=int, default=300)
    parser.add_argument("--use-prototype-feature-residual", action="store_true")
    parser.add_argument("--use-dino-objectness-prior", action="store_true")
    parser.add_argument("--use-prototype-query-prior", action="store_true")
    parser.add_argument("--use-small-object-prototype-query-prior", action="store_true")
    parser.add_argument("--use-prototype-topk-query-selection", action="store_true")
    parser.add_argument("--use-prototype-deep-query-guidance", action="store_true")
    parser.add_argument("--use-subprototype-context-fusion", action="store_true")
    parser.add_argument("--use-prototype-box-residual", action="store_true")
    parser.add_argument("--output", default="outputs/diagnostics/query_subprototype_alignment_summary.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_root = resolve_project_path(args.coco_root)
    dino_checkpoint = resolve_default_dino_checkpoint(args)
    visual_path = (
        resolve_project_path(args.visual_prototype_dir)
        / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_visual_prototypes.pt"
    )
    text_path = (
        resolve_project_path(args.text_prototype_dir)
        / f"MS-COCO_novel_{args.shot}shot_seed{args.seed}_text_prototypes.pt"
    )
    visual_payload = load_checkpoint(visual_path)
    text_payload = load_checkpoint(text_path)
    class_ids = visual_payload["class_ids"].long()
    text_ids = text_payload["class_ids"].long()
    if class_ids.tolist() != text_ids.tolist():
        raise ValueError(f"class_ids mismatch: {class_ids.tolist()} vs {text_ids.tolist()}")
    if "role_subprototypes" not in visual_payload:
        raise ValueError(f"Missing role_subprototypes in {visual_path}")

    dataset = CDFSODQueryDataset(
        coco_root,
        split="novel_val",
        image_size=args.image_size,
        class_ids=class_ids.tolist(),
    )
    visual_prototypes = visual_payload["prototypes"].float().to(args.device)
    text_prototypes = text_payload["prototypes"].float().to(args.device)
    visual_role_subprototypes = visual_payload["role_subprototypes"].float().to(args.device)

    matcher = HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0)
    results = {}
    for run_name, checkpoint_path in parse_checkpoint_specs(args.checkpoint).items():
        model = build_model(args, dino_checkpoint, checkpoint_path)
        rows = collect_rows(
            model=model,
            dataset=dataset,
            visual_prototypes=visual_prototypes,
            text_prototypes=text_prototypes,
            visual_role_subprototypes=visual_role_subprototypes,
            matcher=matcher,
            max_images=args.max_images,
            device=args.device,
        )
        results[run_name] = summarize_rows(rows)
        results[run_name]["checkpoint"] = str(resolve_project_path(checkpoint_path))
        results[run_name]["num_matches"] = len(rows)
        results[run_name]["area_buckets"] = summarize_by_bucket(rows)
        print(json.dumps({run_name: results[run_name]}, ensure_ascii=False, indent=2))

    output_path = resolve_project_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved query-subprototype diagnostics: {output_path}")


def parse_checkpoint_specs(specs: List[str]) -> Dict[str, str]:
    parsed = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError("--checkpoint must be name=path")
        name, path = spec.split("=", 1)
        parsed[name] = path
    return parsed


def build_model(args: argparse.Namespace, dino_checkpoint: Path | None, checkpoint_path: str):
    model = DINOPrototypeFSODDetector(
        backend=args.backend,
        dino_repo_dir=str(resolve_project_path(args.dino_repo_dir)),
        dino_config=str(resolve_project_path(args.dino_config)),
        dino_checkpoint=str(dino_checkpoint) if dino_checkpoint else None,
        weights_path=str(resolve_project_path(args.weights_path)),
        dinov2_repo_dir=str(resolve_project_path(args.dinov2_repo_dir)),
        num_queries=args.num_queries,
        use_dino_objectness_prior=args.use_dino_objectness_prior,
        use_prototype_query_prior=args.use_prototype_query_prior,
        use_small_object_prototype_query_prior=args.use_small_object_prototype_query_prior,
        use_prototype_topk_query_selection=args.use_prototype_topk_query_selection,
        use_prototype_deep_query_guidance=args.use_prototype_deep_query_guidance,
        use_subprototype_context_fusion=args.use_subprototype_context_fusion,
        use_prototype_box_residual=args.use_prototype_box_residual,
        use_prototype_feature_residual=args.use_prototype_feature_residual,
    ).to(args.device)
    checkpoint = load_checkpoint(resolve_project_path(checkpoint_path))
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint architecture does not match analysis flags. "
            f"Missing keys: {missing[:10]}; unexpected keys: {unexpected[:10]}"
        )
    model.eval()
    return model


def collect_rows(
    model,
    dataset,
    visual_prototypes,
    text_prototypes,
    visual_role_subprototypes,
    matcher,
    max_images: int,
    device: str,
) -> List[dict]:
    rows = []
    limit = min(max_images, len(dataset))
    with torch.no_grad():
        for index in range(limit):
            image, target = dataset[index]
            image = image.unsqueeze(0).to(device)
            target = move_target_to_device(target, device)
            outputs = model(image, visual_prototypes, text_prototypes, visual_role_subprototypes)
            indices = matcher(outputs, [target])
            src_idx, tgt_idx = indices[0]
            if src_idx.numel() == 0:
                continue

            debug = outputs["debug_info"]
            object_features = F.normalize(debug["object_features"][0, src_idx].float(), dim=-1)
            class_prototypes = F.normalize(debug["multimodal_prototypes"].float(), dim=-1)
            role_prototypes = F.normalize(debug["prototype_role_subprototypes"].float(), dim=-1)
            class_logits = outputs["class_logits"][0, src_idx, :-1]
            pred_labels = class_logits.argmax(dim=-1)
            gt_labels = target["labels"][tgt_idx]
            pred_boxes = outputs["pred_boxes"][0, src_idx]
            gt_boxes = target["boxes"][tgt_idx]
            ious = torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(gt_boxes)))

            class_scores = object_features @ class_prototypes.t()
            role_scores = torch.einsum("md,nrd->mnr", object_features, role_prototypes)
            role_class_scores = role_scores.amax(dim=-1)
            for row_idx, gt_label in enumerate(gt_labels.tolist()):
                positive_class_sim = class_scores[row_idx, gt_label]
                positive_subproto_sim = role_class_scores[row_idx, gt_label]
                negative_mask = torch.ones(role_class_scores.shape[1], dtype=torch.bool, device=device)
                negative_mask[gt_label] = False
                best_negative_subproto_sim = role_class_scores[row_idx, negative_mask].max()
                role_winner = role_scores[row_idx, gt_label].argmax()
                area = target_box_pixel_area(target, int(tgt_idx[row_idx].item()))
                rows.append(
                    {
                        "image_index": index,
                        "gt_label": int(gt_label),
                        "pred_label": int(pred_labels[row_idx].item()),
                        "correct_class": int(pred_labels[row_idx].item()) == int(gt_label),
                        "giou": float(ious[row_idx].detach().cpu()),
                        "area": float(area),
                        "area_bucket": area_bucket(area),
                        "positive_class_sim": float(positive_class_sim.detach().cpu()),
                        "positive_subproto_sim": float(positive_subproto_sim.detach().cpu()),
                        "best_negative_subproto_sim": float(best_negative_subproto_sim.detach().cpu()),
                        "subproto_margin": float((positive_subproto_sim - best_negative_subproto_sim).detach().cpu()),
                        "winning_role": int(role_winner.item()),
                    }
                )
    return rows


def summarize_rows(rows: List[dict]) -> Dict[str, float]:
    if not rows:
        return {}
    numeric_keys = [
        "giou",
        "positive_class_sim",
        "positive_subproto_sim",
        "best_negative_subproto_sim",
        "subproto_margin",
    ]
    summary = {key: mean(row[key] for row in rows) for key in numeric_keys}
    summary["class_accuracy_on_matched_queries"] = mean(float(row["correct_class"]) for row in rows)
    max_center = max(int(row["winning_role"]) for row in rows)
    summary["winning_center_rates"] = {
        str(center_idx): mean(float(row["winning_role"] == center_idx) for row in rows)
        for center_idx in range(max_center + 1)
    }
    summary["positive_margin_rate"] = mean(float(row["subproto_margin"] > 0.0) for row in rows)
    return summary


def summarize_by_bucket(rows: List[dict]) -> Dict[str, Dict[str, float]]:
    output = {}
    for bucket in ["small", "medium", "large"]:
        bucket_rows = [row for row in rows if row["area_bucket"] == bucket]
        if bucket_rows:
            output[bucket] = summarize_rows(bucket_rows)
            output[bucket]["num_matches"] = len(bucket_rows)
    return output


def target_box_pixel_area(target: dict, index: int) -> float:
    box = target["boxes"][index]
    height, width = target["orig_size"].tolist()
    return float(box[2].item() * width * box[3].item() * height)


def area_bucket(area: float) -> str:
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def move_target_to_device(target: dict, device: str) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}


def mean(values) -> float:
    values = list(values)
    return float(sum(values) / max(len(values), 1))


if __name__ == "__main__":
    main()
