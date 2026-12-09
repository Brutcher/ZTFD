from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "outputs" / "visualizations" / "text_prototype_pca_3d_vector.png"


def main() -> None:
    width, height = 1800, 1050
    img = Image.new("RGB", (width, height), "#f3f6fb")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((70, 45), "Text Prototype PCA Purification: 3D Illustration", fill="#172033", font=font)
    draw.text(
        (70, 78),
        "Raw CLIP text embeddings -> global de-centering -> PCA component removal",
        fill="#5b6475",
        font=font,
    )

    panels = [(70, 145), (650, 145), (1230, 145)]
    titles = [
        "1. Raw CLIP Text Prototypes",
        "2. Global De-centering",
        "3. PCA Component Removal",
    ]
    subtitles = [
        "Class vectors share a dominant prompt/caption direction.",
        "Subtract the global text center to remove common offset.",
        "Remove the strongest residual PCA direction.",
    ]

    for (x, y), title, subtitle in zip(panels, titles, subtitles):
        rounded_rect(draw, (x, y, x + 500, y + 755), 24, "#ffffff", "#d7deea")
        draw.text((x + 35, y + 45), title, fill="#172033", font=font)
        draw.text((x + 35, y + 78), subtitle, fill="#5b6475", font=font)

    draw_raw_panel(draw, 120, 275, font)
    draw_centered_panel(draw, 700, 275, font)
    draw_pca_panel(draw, 1280, 275, font)

    arrow(draw, (585, 520), (635, 520), "#475569")
    draw.text((585, 490), "subtract global center", fill="#5b6475", font=font)
    arrow(draw, (1165, 520), (1215, 520), "#475569")
    draw.text((1160, 490), "remove top PCA component", fill="#5b6475", font=font)

    rounded_rect(draw, (145, 930, 1655, 1004), 18, "#172033", "#172033")
    draw.text((175, 953), "Simulated statistic", fill="#ffffff", font=font)
    draw.text(
        (175, 980),
        "Mean off-diagonal cosine: Raw 0.669 -> Centered -0.052 -> PCA removed -0.052",
        fill="#d7deea",
        font=font,
    )
    draw.text(
        (785, 980),
        "Max off-diagonal cosine: Raw 0.821 -> Centered 0.560 -> PCA removed 0.177",
        fill="#d7deea",
        font=font,
    )
    draw.text((1345, 980), "Top PC variance: 30.1%", fill="#d7deea", font=font)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUTPUT)
    print(OUTPUT)


def draw_axes(draw, x, y):
    base = (x + 115, y + 405)
    draw.polygon([(x + 45, y + 450), (x + 395, y + 450), (x + 465, y + 405), (x + 115, y + 405)], fill="#ecf2fb", outline="#cbd5e1")
    arrow(draw, base, (x + 400, y + 405), "#243044")
    arrow(draw, base, (x + 115, y + 90), "#243044")
    arrow(draw, base, (x + 285, y + 300), "#243044")
    draw.text((x + 405, y + 420), "x", fill="#5b6475")
    draw.text((x + 95, y + 80), "y", fill="#5b6475")
    draw.text((x + 292, y + 300), "z", fill="#5b6475")
    return base


def draw_raw_panel(draw, x, y, font):
    base = draw_axes(draw, x, y)
    arrow(draw, base, (x + 362, y + 150), "#dc4c43", width=5)
    draw.text((x + 270, y + 138), "common prompt direction", fill="#dc4c43", font=font)
    points = [
        (300, 205, "#e5534b"), (316, 218, "#ed7a43"), (286, 232, "#f2b84b"),
        (330, 238, "#6dbb73"), (304, 252, "#4fb4b6"), (343, 208, "#4e83d8"),
        (278, 210, "#8865d8"), (351, 258, "#c6579a"), (315, 186, "#db5c5c"),
    ]
    draw.line([(260 + x, 160 + y), (382 + x, 172 + y), (394 + x, 226 + y), (310 + x, 331 + y), (246 + x, 292 + y), (260 + x, 160 + y)], fill="#dc4c43", width=2)
    for px, py, color in points:
        draw.ellipse((x + px - 13, y + py - 13, x + px + 13, y + py + 13), fill=color, outline="#ffffff", width=2)
    draw.text((x + 95, y + 510), "Effect: different class prototypes are pulled close together.", fill="#5b6475", font=font)


def draw_centered_panel(draw, x, y, font):
    base = draw_axes(draw, x, y)
    draw.polygon([(x + 95, y + 375), (x + 385, y + 325), (x + 435, y + 212), (x + 145, y + 265)], fill="#cfe9ff", outline="#73a7dc")
    arrow(draw, base, (x + 290, y + 210), "#3478c9", width=5)
    draw.text((x + 246, y + 202), "residual PC1", fill="#3478c9", font=font)
    points = [
        (163, 336, "#e5534b"), (208, 292, "#ed7a43"), (252, 344, "#f2b84b"),
        (294, 250, "#6dbb73"), (330, 326, "#4fb4b6"), (372, 235, "#4e83d8"),
        (395, 290, "#8865d8"), (220, 386, "#c6579a"), (342, 370, "#db5c5c"),
    ]
    for px, py, color in points:
        draw.ellipse((x + px - 12, y + py - 12, x + px + 12, y + py + 12), fill=color, outline="#ffffff", width=2)
    draw.text((x + 170, y + 510), "Centered around origin, but still stretched along PC1.", fill="#5b6475", font=font)


def draw_pca_panel(draw, x, y, font):
    base = draw_axes(draw, x, y)
    draw.polygon([(x + 80, y + 386), (x + 400, y + 386), (x + 455, y + 318), (x + 135, y + 318)], fill="#d7f3e5", outline="#76bd9a")
    draw.line((x + 162, y + 378, x + 395, y + 202), fill="#8ab7e8", width=4)
    draw.text((x + 292, y + 198), "PC1 suppressed", fill="#3478c9", font=font)
    points = [
        (166, 355, "#e5534b"), (214, 333, "#ed7a43"), (273, 356, "#f2b84b"),
        (324, 332, "#6dbb73"), (377, 358, "#4fb4b6"), (397, 324, "#4e83d8"),
        (245, 314, "#8865d8"), (185, 300, "#c6579a"), (342, 294, "#db5c5c"),
    ]
    for px, py, color in points:
        draw.ellipse((x + px - 12, y + py - 12, x + px + 12, y + py + 12), fill=color, outline="#ffffff", width=2)
    draw.text((x + 78, y + 510), "Effect: class prototypes are more separable in semantic space.", fill="#5b6475", font=font)


def arrow(draw, start, end, color, width=4):
    draw.line((start, end), fill=color, width=width)
    sx, sy = start
    ex, ey = end
    dx, dy = ex - sx, ey - sy
    length = max((dx * dx + dy * dy) ** 0.5, 1)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    size = 14
    p1 = (ex, ey)
    p2 = (ex - ux * size + px * size * 0.45, ey - uy * size + py * size * 0.45)
    p3 = (ex - ux * size - px * size * 0.45, ey - uy * size - py * size * 0.45)
    draw.polygon([p1, p2, p3], fill=color)


def rounded_rect(draw, box, radius, fill, outline):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)


if __name__ == "__main__":
    main()
