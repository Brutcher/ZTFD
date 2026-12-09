import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.prototypes.text_prototype import (
    CLIPTextEncoder,
    TEXT_VIEWS,
    TextPrototypeBuilder,
    load_description_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize module-two text prototype construction.")
    parser.add_argument("--description-cache", default="outputs/text_descriptions/FISH_1_shot_qwen_descriptions_cache.json")
    parser.add_argument("--output-dir", default="outputs/text_prototype_vis/FISH_1_shot")
    parser.add_argument("--clip-model-name", default="ViT-B-16")
    parser.add_argument(
        "--clip-pretrained",
        default="openclip/vit_base_patch16_clip_224.openai/open_clip_pytorch_model.bin",
    )
    parser.add_argument("--pca-components", type=int, default=1)
    parser.add_argument("--max-label-chars", type=int, default=26)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    description_cache = _resolve_project_path(args.description_cache)
    output_dir = _resolve_project_path(args.output_dir)
    clip_pretrained = _resolve_project_path(args.clip_pretrained)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_description_cache(str(description_cache))
    if not records:
        raise ValueError(f"No description records found in {description_cache}")

    texts, labels, rows = flatten_records(records)
    encoder = CLIPTextEncoder(
        model_name=args.clip_model_name,
        pretrained=str(clip_pretrained),
    )
    builder = TextPrototypeBuilder(
        input_dim=encoder.output_dim,
        output_dim=encoder.output_dim,
        pca_components=args.pca_components,
    )
    encoder.eval()
    builder.eval()

    with torch.no_grad():
        raw_features = encoder(texts)
        labels_tensor = torch.tensor(labels, dtype=torch.long, device=raw_features.device)
        global_center = raw_features.mean(dim=0, keepdim=True)
        centered_features = raw_features - global_center
        pca_features = builder._remove_top_components(centered_features, args.pca_components)
        projected_features = builder.projection.to(raw_features.device)(pca_features)
        projected_features = F.normalize(projected_features, dim=-1)
        prototypes, class_ids, debug = builder(raw_features, labels_tensor, global_center=global_center)

    raw_features_cpu = raw_features.detach().cpu()
    centered_cpu = centered_features.detach().cpu()
    pca_cpu = pca_features.detach().cpu()
    projected_cpu = projected_features.detach().cpu()
    prototypes_cpu = prototypes.detach().cpu()
    class_ids_cpu = class_ids.detach().cpu().tolist()

    raw_sim = cosine_matrix(raw_features_cpu)
    centered_sim = cosine_matrix(centered_cpu)
    pca_sim = cosine_matrix(pca_cpu)
    proto_to_text = prototype_text_similarity(prototypes_cpu, class_ids_cpu, projected_cpu, labels)

    write_description_table(rows, output_dir / "text_descriptions_table.csv")
    write_matrix_csv(raw_sim, output_dir / "clip_similarity_raw.csv", rows)
    write_matrix_csv(centered_sim, output_dir / "clip_similarity_centered.csv", rows)
    write_matrix_csv(pca_sim, output_dir / "clip_similarity_after_pca.csv", rows)
    write_proto_similarity_csv(proto_to_text, output_dir / "prototype_to_view_similarity.csv")
    write_feature_summary(
        output_dir / "text_prototype_visualization_summary.json",
        args,
        description_cache,
        clip_pretrained,
        rows,
        raw_sim,
        centered_sim,
        pca_sim,
        proto_to_text,
        prototypes_cpu,
        class_ids_cpu,
        debug,
    )

    if _matplotlib_available():
        import matplotlib.pyplot as plt

        plot_heatmap(
            raw_sim,
            rows,
            output_dir / "clip_similarity_raw.png",
            "CLIP text similarity before de-centering",
            args.max_label_chars,
            plt,
        )
        plot_heatmap(
            centered_sim,
            rows,
            output_dir / "clip_similarity_centered.png",
            "CLIP text similarity after de-centering",
            args.max_label_chars,
            plt,
        )
        plot_heatmap(
            pca_sim,
            rows,
            output_dir / "clip_similarity_after_pca.png",
            "CLIP text similarity after PCA component removal",
            args.max_label_chars,
            plt,
        )
        plot_proto_bars(
            proto_to_text,
            output_dir / "prototype_to_view_similarity.png",
            "P_txt cosine similarity with each text view",
            plt,
        )
        plot_pca_scatter(
            pca_cpu,
            rows,
            output_dir / "text_feature_scatter_after_pca.png",
            "Text features after de-centering and PCA removal",
            plt,
        )

    print(json.dumps({"output_dir": str(output_dir), "num_texts": len(texts), "num_classes": len(class_ids_cpu)}, ensure_ascii=False, indent=2))


def flatten_records(records):
    texts: List[str] = []
    labels: List[int] = []
    rows: List[Dict[str, object]] = []
    for record in records:
        for index, description in enumerate(record.descriptions):
            view = TEXT_VIEWS[index] if index < len(TEXT_VIEWS) else f"view_{index}"
            texts.append(description)
            labels.append(int(record.category_id))
            rows.append(
                {
                    "row_id": len(rows),
                    "dataset": record.dataset,
                    "image_id": record.image_id,
                    "annotation_id": record.annotation_id,
                    "file_name": record.file_name,
                    "category_id": int(record.category_id),
                    "category_name": record.category_name,
                    "view": view,
                    "description": description,
                }
            )
    return texts, labels, rows


def cosine_matrix(features: torch.Tensor) -> torch.Tensor:
    normalized = F.normalize(features.float(), dim=-1)
    return normalized @ normalized.T


def prototype_text_similarity(
    prototypes: torch.Tensor,
    class_ids: Sequence[int],
    text_features: torch.Tensor,
    labels: Sequence[int],
) -> List[Dict[str, object]]:
    output = []
    normalized_text = F.normalize(text_features.float(), dim=-1)
    normalized_proto = F.normalize(prototypes.float(), dim=-1)
    for proto_index, class_id in enumerate(class_ids):
        class_positions = [index for index, label in enumerate(labels) if int(label) == int(class_id)]
        similarities = normalized_text[class_positions] @ normalized_proto[proto_index]
        for local_index, text_index in enumerate(class_positions):
            view = TEXT_VIEWS[local_index % len(TEXT_VIEWS)]
            output.append(
                {
                    "class_id": int(class_id),
                    "text_index": int(text_index),
                    "view": view,
                    "similarity": float(similarities[local_index].item()),
                }
            )
    return output


def write_description_table(rows, path: Path) -> None:
    fieldnames = ["row_id", "dataset", "image_id", "annotation_id", "file_name", "category_id", "category_name", "view", "description"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_matrix_csv(matrix: torch.Tensor, path: Path, rows) -> None:
    labels = [compact_label(row, 32) for row in rows]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([""] + labels)
        for label, values in zip(labels, matrix.tolist()):
            writer.writerow([label] + [f"{value:.6f}" for value in values])


def write_proto_similarity_csv(items, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_id", "text_index", "view", "similarity"])
        writer.writeheader()
        writer.writerows(items)


def write_feature_summary(path, args, description_cache, clip_pretrained, rows, raw_sim, centered_sim, pca_sim, proto_to_text, prototypes, class_ids, debug) -> None:
    by_stage = {
        "raw_similarity_mean": off_diagonal_mean(raw_sim),
        "centered_similarity_mean": off_diagonal_mean(centered_sim),
        "after_pca_similarity_mean": off_diagonal_mean(pca_sim),
    }
    payload = {
        "description_cache": str(description_cache),
        "clip_model_name": args.clip_model_name,
        "clip_pretrained": str(clip_pretrained),
        "pca_components": args.pca_components,
        "num_texts": len(rows),
        "num_classes": len(class_ids),
        "class_ids": class_ids,
        "prototype_shape": list(prototypes.shape),
        "feature_shapes": {
            "global_center": list(debug["global_center"].shape),
            "debiased_features": list(debug["debiased_features"].shape),
            "projected_features": list(debug["projected_features"].shape),
        },
        "similarity_summary": by_stage,
        "prototype_to_view_similarity": proto_to_text,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_heatmap(matrix, rows, path: Path, title: str, max_label_chars: int, plt) -> None:
    labels = [compact_label(row, max_label_chars) for row in rows]
    size = max(7, min(18, len(labels) * 0.55))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(matrix.numpy(), vmin=-1.0, vmax=1.0, cmap="coolwarm")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_proto_bars(items, path: Path, title: str, plt) -> None:
    labels = [f"{item['class_id']}:{item['view']}" for item in items]
    values = [item["similarity"] for item in items]
    fig_width = max(8, len(labels) * 0.65)
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    ax.bar(range(len(values)), values, color="#3b82f6")
    ax.set_title(title)
    ax.set_ylim(-1.0, 1.0)
    ax.set_ylabel("cosine similarity")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_pca_scatter(features: torch.Tensor, rows, path: Path, title: str, plt) -> None:
    if features.shape[0] < 2:
        return
    centered = features.float() - features.float().mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = centered @ vh[:2].T if vh.shape[0] >= 2 else torch.cat([centered @ vh[:1].T, torch.zeros(features.shape[0], 1)], dim=1)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for view in TEXT_VIEWS:
        positions = [index for index, row in enumerate(rows) if row["view"] == view]
        if not positions:
            continue
        points = components[positions]
        ax.scatter(points[:, 0].numpy(), points[:, 1].numpy(), label=view, s=44)
    ax.set_title(title)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def compact_label(row, limit: int) -> str:
    label = f"{row['category_name']}:{row['view']}"
    return label if len(label) <= limit else label[: limit - 3] + "..."


def off_diagonal_mean(matrix: torch.Tensor) -> float:
    if matrix.numel() <= 1:
        return 1.0
    mask = ~torch.eye(matrix.shape[0], dtype=torch.bool)
    return float(matrix[mask].mean().item())


def _matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _resolve_project_path(path: str) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    return PROJECT_ROOT / raw


if __name__ == "__main__":
    main()
