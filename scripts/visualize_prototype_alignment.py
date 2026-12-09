import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.aligners import pairwise_cosine_distance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize aligned visual/text prototypes.")
    parser.add_argument("--aligned-prototype", default="outputs/alignment/fish_1shot_aligned_prototypes.pt")
    parser.add_argument("--output-dir", default="outputs/alignment_vis/fish_1shot")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aligned_path = _resolve_project_path(args.aligned_prototype)
    output_dir = _resolve_project_path(args.output_dir)
    _require_path(aligned_path, "aligned prototype checkpoint")
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = _load_checkpoint(aligned_path)
    visual_aligned = payload["visual_aligned"].float()
    text_aligned = payload["text_aligned"].float()
    class_ids = payload["class_ids"].tolist()
    labels = [str(item) for item in class_ids]

    visual_distance = pairwise_cosine_distance(visual_aligned).detach().cpu()
    text_distance = pairwise_cosine_distance(text_aligned).detach().cpu()
    cross_similarity = cosine_cross_similarity(visual_aligned, text_aligned).detach().cpu()

    write_matrix_csv(visual_distance, labels, output_dir / "visual_distance_matrix.csv")
    write_matrix_csv(text_distance, labels, output_dir / "text_distance_matrix.csv")
    write_matrix_csv(cross_similarity, labels, output_dir / "visual_text_similarity_matrix.csv")

    summary = {
        "aligned_prototype": str(aligned_path),
        "num_classes": len(class_ids),
        "class_ids": class_ids,
        "visual_aligned_shape": list(visual_aligned.shape),
        "text_aligned_shape": list(text_aligned.shape),
        "relational_loss": float(payload["relational_loss"]),
        "relational_valid": bool(payload["relational_valid"]),
        "visual_text_diagonal_similarity": diagonal_values(cross_similarity),
        "visual_distance_matrix": visual_distance.tolist(),
        "text_distance_matrix": text_distance.tolist(),
        "visual_text_similarity_matrix": cross_similarity.tolist(),
    }
    (output_dir / "alignment_visualization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if _matplotlib_available():
        import matplotlib.pyplot as plt

        plot_matrix(
            visual_distance,
            labels,
            output_dir / "visual_distance_matrix.png",
            "Aligned visual prototype cosine distance",
            "viridis",
            plt,
        )
        plot_matrix(
            text_distance,
            labels,
            output_dir / "text_distance_matrix.png",
            "Aligned text prototype cosine distance",
            "viridis",
            plt,
        )
        plot_matrix(
            cross_similarity,
            labels,
            output_dir / "visual_text_similarity_matrix.png",
            "Visual-text prototype cosine similarity",
            "coolwarm",
            plt,
            vmin=-1.0,
            vmax=1.0,
        )

    print(json.dumps({"output_dir": str(output_dir), "num_classes": len(class_ids)}, ensure_ascii=False, indent=2))


def cosine_cross_similarity(visual: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    visual_norm = F.normalize(visual.float(), dim=-1)
    text_norm = F.normalize(text.float(), dim=-1)
    return visual_norm @ text_norm.transpose(-1, -2)


def diagonal_values(matrix: torch.Tensor):
    if matrix.dim() == 2:
        return torch.diag(matrix).tolist()
    return []


def write_matrix_csv(matrix: torch.Tensor, labels, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([""] + labels)
        for label, values in zip(labels, matrix.tolist()):
            writer.writerow([label] + [f"{value:.6f}" for value in values])


def plot_matrix(matrix: torch.Tensor, labels, path: Path, title: str, cmap: str, plt, vmin=None, vmax=None) -> None:
    size = max(4.5, min(12, len(labels) * 0.75 + 2))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(matrix.numpy(), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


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


def _require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


if __name__ == "__main__":
    main()
