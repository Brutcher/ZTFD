import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rng = np.random.default_rng(42)
    num_classes = 20
    views_per_class = 6
    dim = 512

    features, labels = simulate_clip_text_features(
        rng=rng,
        num_classes=num_classes,
        views_per_class=views_per_class,
        dim=dim,
    )
    raw_prototypes = class_prototypes(features, labels, num_classes)

    global_center = features.mean(axis=0, keepdims=True)
    centered = features - global_center
    centered_prototypes = class_prototypes(centered, labels, num_classes)

    pca_removed, explained_ratio, cumulative_ratio = remove_top_pca_components(centered, components=1)
    pca_prototypes = class_prototypes(pca_removed, labels, num_classes)

    matrices = {
        "Raw CLIP text prototypes": cosine_matrix(raw_prototypes),
        "After global de-centering": cosine_matrix(centered_prototypes),
        "After PCA component removal": cosine_matrix(pca_prototypes),
    }
    stats = {
        "num_classes": num_classes,
        "views_per_class": views_per_class,
        "feature_dim": dim,
        "top_pca_explained_variance_ratio": explained_ratio[:15].tolist(),
        "top_pca_cumulative_variance_ratio": cumulative_ratio[:15].tolist(),
        "mean_offdiag_similarity": {
            name: float(mean_offdiag(matrix)) for name, matrix in matrices.items()
        },
        "max_offdiag_similarity": {
            name: float(max_offdiag(matrix)) for name, matrix in matrices.items()
        },
    }

    output_dir = PROJECT_ROOT / "outputs" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "text_prototype_pca_statistics_simulation.png"
    json_path = output_dir / "text_prototype_pca_statistics_simulation.json"

    draw_report(
        image_path=image_path,
        explained_ratio=explained_ratio,
        cumulative_ratio=cumulative_ratio,
        matrices=matrices,
        stats=stats,
    )
    json_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"image": str(image_path), "stats": str(json_path)}, ensure_ascii=False, indent=2))


def simulate_clip_text_features(rng, num_classes: int, views_per_class: int, dim: int):
    common_prompt_direction = normalize(rng.normal(size=dim))
    residual_seed = rng.normal(size=dim)
    residual_common_direction = normalize(
        residual_seed - common_prompt_direction * np.dot(residual_seed, common_prompt_direction)
    )
    class_directions = normalize(rng.normal(size=(num_classes, dim)))
    view_directions = normalize(rng.normal(size=(views_per_class, dim)))
    class_residual_strength = rng.normal(loc=0.0, scale=0.85, size=num_classes)

    features = []
    labels = []
    for class_id in range(num_classes):
        for view_id in range(views_per_class):
            noise = normalize(rng.normal(size=dim))
            sample_residual = class_residual_strength[class_id] + rng.normal(loc=0.0, scale=0.12)
            feature = (
                1.70 * common_prompt_direction
                + sample_residual * residual_common_direction
                + 1.00 * class_directions[class_id]
                + 0.35 * view_directions[view_id]
                + 0.18 * noise
            )
            features.append(normalize(feature))
            labels.append(class_id)
    return np.stack(features, axis=0), np.array(labels, dtype=np.int64)


def remove_top_pca_components(features: np.ndarray, components: int):
    _, singular_values, vh = np.linalg.svd(features, full_matrices=False)
    variance = singular_values**2
    explained_ratio = variance / np.maximum(variance.sum(), 1e-12)
    cumulative_ratio = np.cumsum(explained_ratio)
    basis = vh[:components]
    cleaned = features - (features @ basis.T) @ basis
    return cleaned, explained_ratio, cumulative_ratio


def class_prototypes(features: np.ndarray, labels: np.ndarray, num_classes: int):
    prototypes = []
    for class_id in range(num_classes):
        prototype = features[labels == class_id].mean(axis=0)
        prototypes.append(normalize(prototype))
    return np.stack(prototypes, axis=0)


def cosine_matrix(features: np.ndarray):
    normalized = normalize(features)
    return normalized @ normalized.T


def mean_offdiag(matrix: np.ndarray):
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return matrix[mask].mean()


def max_offdiag(matrix: np.ndarray):
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return matrix[mask].max()


def normalize(x: np.ndarray):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def draw_report(image_path: Path, explained_ratio, cumulative_ratio, matrices, stats):
    width, height = 1700, 1120
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    draw.text((50, 30), "Simulated PCA Statistics for Text Prototype Construction", fill=(20, 30, 45), font=font)
    draw.text(
        (50, 58),
        "Synthetic CLIP text features = class semantics + common prompt bias + six-view description noise",
        fill=(70, 80, 95),
        font=font,
    )

    draw_pca_panel(draw, font, explained_ratio, cumulative_ratio, x=50, y=105, w=760, h=350)
    draw_similarity_bar_panel(draw, font, stats, x=880, y=105, w=730, h=350)

    heatmap_y = 540
    heatmap_w = 430
    gap = 75
    for idx, (name, matrix) in enumerate(matrices.items()):
        x = 50 + idx * (heatmap_w + gap)
        draw_heatmap_panel(draw, font, name, matrix, x=x, y=heatmap_y, w=heatmap_w, h=430)

    draw.text(
        (50, 1035),
        "Interpretation: de-centering removes shared prompt direction; PCA removal suppresses the strongest residual common component, lowering inter-class prototype similarity.",
        fill=(45, 55, 70),
        font=font,
    )
    image.save(image_path)


def draw_pca_panel(draw, font, explained_ratio, cumulative_ratio, x, y, w, h):
    draw.rectangle([x, y, x + w, y + h], outline=(210, 215, 225), width=2)
    draw.text((x + 18, y + 15), "Top PCA components after global de-centering", fill=(20, 30, 45), font=font)

    chart_x, chart_y = x + 55, y + 60
    chart_w, chart_h = w - 95, h - 105
    draw.line([chart_x, chart_y + chart_h, chart_x + chart_w, chart_y + chart_h], fill=(70, 80, 95), width=2)
    draw.line([chart_x, chart_y, chart_x, chart_y + chart_h], fill=(70, 80, 95), width=2)

    values = explained_ratio[:15]
    max_value = max(float(values.max()), 1e-6)
    bar_gap = 8
    bar_w = (chart_w - bar_gap * (len(values) - 1)) / len(values)
    for i, value in enumerate(values):
        bx = chart_x + i * (bar_w + bar_gap)
        bh = chart_h * float(value) / max_value
        draw.rectangle([bx, chart_y + chart_h - bh, bx + bar_w, chart_y + chart_h], fill=(72, 120, 205))
        draw.text((bx + 2, chart_y + chart_h + 8), str(i + 1), fill=(70, 80, 95), font=font)

    points = []
    for i, value in enumerate(cumulative_ratio[:15]):
        px = chart_x + i * (bar_w + bar_gap) + bar_w / 2
        py = chart_y + chart_h - chart_h * float(value)
        points.append((px, py))
    for start, end in zip(points, points[1:]):
        draw.line([start, end], fill=(215, 88, 78), width=3)
    for px, py in points:
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(215, 88, 78))

    draw.text((chart_x, y + h - 30), "Blue bars: explained variance ratio; red line: cumulative ratio", fill=(70, 80, 95), font=font)


def draw_similarity_bar_panel(draw, font, stats, x, y, w, h):
    draw.rectangle([x, y, x + w, y + h], outline=(210, 215, 225), width=2)
    draw.text((x + 18, y + 15), "Inter-class cosine similarity statistics", fill=(20, 30, 45), font=font)

    names = list(stats["mean_offdiag_similarity"].keys())
    means = [stats["mean_offdiag_similarity"][name] for name in names]
    maxes = [stats["max_offdiag_similarity"][name] for name in names]
    labels = ["Raw", "Centered", "PCA removed"]

    chart_x, chart_y = x + 65, y + 65
    chart_w, chart_h = w - 120, h - 105
    all_values = means + maxes
    min_v = min(all_values) - 0.05
    max_v = max(all_values) + 0.05
    zero_y = value_to_y(0, min_v, max_v, chart_y, chart_h)
    draw.line([chart_x, zero_y, chart_x + chart_w, zero_y], fill=(120, 130, 145), width=2)
    draw.line([chart_x, chart_y, chart_x, chart_y + chart_h], fill=(70, 80, 95), width=2)

    group_w = chart_w / len(labels)
    bar_w = 52
    for i, label in enumerate(labels):
        cx = chart_x + group_w * i + group_w / 2
        for offset, value, color, metric in [
            (-bar_w / 1.6, means[i], (73, 145, 110), "mean"),
            (bar_w / 1.6, maxes[i], (225, 145, 67), "max"),
        ]:
            bx = cx + offset - bar_w / 2
            by = value_to_y(value, min_v, max_v, chart_y, chart_h)
            draw.rectangle([bx, min(by, zero_y), bx + bar_w, max(by, zero_y)], fill=color)
            draw.text((bx - 4, by - 16), f"{value:.2f}", fill=(40, 45, 55), font=font)
        draw.text((cx - 36, chart_y + chart_h + 10), label, fill=(70, 80, 95), font=font)

    draw.rectangle([x + 520, y + 58, x + 535, y + 73], fill=(73, 145, 110))
    draw.text((x + 542, y + 58), "mean off-diagonal", fill=(70, 80, 95), font=font)
    draw.rectangle([x + 520, y + 82, x + 535, y + 97], fill=(225, 145, 67))
    draw.text((x + 542, y + 82), "max off-diagonal", fill=(70, 80, 95), font=font)


def draw_heatmap_panel(draw, font, title, matrix, x, y, w, h):
    draw.rectangle([x, y, x + w, y + h], outline=(210, 215, 225), width=2)
    draw.text((x + 15, y + 15), title, fill=(20, 30, 45), font=font)
    draw.text((x + 15, y + 35), f"mean offdiag={mean_offdiag(matrix):.3f}, max offdiag={max_offdiag(matrix):.3f}", fill=(70, 80, 95), font=font)

    n = matrix.shape[0]
    cell = int((w - 70) / n)
    hx, hy = x + 35, y + 75
    for i in range(n):
        for j in range(n):
            color = cosine_color(matrix[i, j])
            draw.rectangle([hx + j * cell, hy + i * cell, hx + (j + 1) * cell, hy + (i + 1) * cell], fill=color)
    draw.rectangle([hx, hy, hx + n * cell, hy + n * cell], outline=(90, 100, 115), width=1)
    draw.text((hx, hy + n * cell + 15), "Class prototype cosine similarity matrix", fill=(70, 80, 95), font=font)


def value_to_y(value, min_v, max_v, chart_y, chart_h):
    ratio = (value - min_v) / max(max_v - min_v, 1e-12)
    return chart_y + chart_h - ratio * chart_h


def cosine_color(value):
    value = float(np.clip(value, -1.0, 1.0))
    if value >= 0:
        t = value
        r = int(245 * (1 - t) + 190 * t)
        g = int(245 * (1 - t) + 60 * t)
        b = int(245 * (1 - t) + 55 * t)
    else:
        t = -value
        r = int(245 * (1 - t) + 55 * t)
        g = int(245 * (1 - t) + 105 * t)
        b = int(245 * (1 - t) + 190 * t)
    return r, g, b


if __name__ == "__main__":
    main()
