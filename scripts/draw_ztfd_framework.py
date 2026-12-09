from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "论文编写" / "figures"
SVG_PATH = OUT_DIR / "ztfd_framework.svg"
PNG_PATH = OUT_DIR / "ztfd_framework.png"
PDF_PATH = OUT_DIR / "ztfd_framework.pdf"

W, H = 2200, 1320

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
]
BOLD_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
]

COLORS = {
    "ink": "#1F2937",
    "muted": "#5F6B7A",
    "line": "#CBD5E1",
    "panel": "#F8FAFC",
    "support": "#E8F3FF",
    "support_border": "#2F80C9",
    "text": "#FFF4D8",
    "text_border": "#C47A00",
    "fusion": "#EAF7EE",
    "fusion_border": "#1F8A4C",
    "det": "#F2EDFF",
    "det_border": "#6B4ECF",
    "head": "#E9EEF5",
    "white": "#FFFFFF",
    "red": "#FCE8E6",
    "red_border": "#C24135",
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = BOLD_FONT_CANDIDATES if bold else FONT_CANDIDATES
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_text(text: str, max_chars: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def svg_text_lines(
    x: float,
    y: float,
    lines: Sequence[str],
    size: int,
    fill: str = COLORS["ink"],
    weight: str = "400",
    anchor: str = "middle",
    line_gap: float = 1.2,
) -> str:
    escaped = [html.escape(line) for line in lines]
    chunks = [
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">'
    ]
    for i, line in enumerate(escaped):
        dy = 0 if i == 0 else size * line_gap
        chunks.append(f'<tspan x="{x:.1f}" dy="{dy:.1f}">{line}</tspan>')
    chunks.append("</text>")
    return "".join(chunks)


def svg_round_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    sw: float = 2.0,
    r: float = 18.0,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{r:.1f}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw:.1f}"{dash_attr}/>'
    )


def svg_arrow(x1: float, y1: float, x2: float, y2: float, color: str = COLORS["ink"], sw: float = 2.8) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{sw:.1f}" marker-end="url(#arrow)"/>'
    )


def svg_polyline(points: Sequence[tuple[float, float]], color: str = COLORS["ink"], sw: float = 2.8) -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{sw:.1f}" marker-end="url(#arrow)"/>'


def node_svg(x: float, y: float, w: float, h: float, title: str, subtitle: str, fill: str, stroke: str) -> str:
    max_chars = max(10, int(w / 10))
    title_lines = wrap_text(title, max_chars)
    sub_lines = wrap_text(subtitle, max_chars + 4) if subtitle else []
    text_y = y + 36
    parts = [svg_round_rect(x, y, w, h, fill, stroke, sw=2.4, r=16)]
    parts.append(svg_text_lines(x + w / 2, text_y, title_lines, 21, COLORS["ink"], "700"))
    if sub_lines:
        parts.append(svg_text_lines(x + w / 2, text_y + 28 * len(title_lines), sub_lines, 16, COLORS["muted"], "400"))
    return "\n".join(parts)


def draw_svg() -> None:
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<marker id="arrow" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="9" markerHeight="9" orient="auto-start-reverse">',
        f'<path d="M 0 0 L 12 6 L 0 12 z" fill="{COLORS["ink"]}"/>',
        "</marker>",
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="{COLORS["white"]}"/>',
    ]

    # Panels
    panels = [
        (60, 80, 1000, 470, "Support visual stream", COLORS["panel"], COLORS["support_border"]),
        (1140, 80, 1000, 470, "Text prototype stream", COLORS["panel"], COLORS["text_border"]),
        (410, 610, 1380, 270, "Text-guided visual prototype construction", COLORS["panel"], COLORS["fusion_border"]),
        (60, 940, 2080, 300, "Prototype-guided DINO detection", COLORS["panel"], COLORS["det_border"]),
    ]
    for x, y, w, h, title, fill, stroke in panels:
        parts.append(svg_round_rect(x, y, w, h, fill, stroke, sw=2.6, r=24))
        parts.append(svg_text_lines(x + 28, y + 42, [title], 26, stroke, "700", anchor="start"))

    # Top-left support stream
    support_nodes = [
        (95, 165, 175, 115, "Support set", "K-shot boxes"),
        (310, 165, 190, 115, "DINOv2", "feature extractor"),
        (540, 165, 190, 115, "RoIAlign", "ROI features"),
        (770, 165, 230, 115, "Z-Entropy", "visual purifier"),
        (385, 365, 250, 115, "Instance pooling", "ROI vectors"),
        (705, 365, 285, 115, "Role subprototypes", "multi-center aggregation"),
    ]
    for x, y, w, h, title, sub in support_nodes:
        parts.append(node_svg(x, y, w, h, title, sub, COLORS["support"], COLORS["support_border"]))
    parts += [
        svg_arrow(270, 222, 310, 222),
        svg_arrow(500, 222, 540, 222),
        svg_arrow(730, 222, 770, 222),
        svg_polyline([(885, 280), (885, 322), (510, 322), (510, 365)]),
        svg_arrow(635, 422, 705, 422),
    ]
    parts.append(svg_text_lines(848, 514, ["P_vis, {s_n,m}"], 25, COLORS["support_border"], "700"))

    # Top-right text stream
    text_nodes = [
        (1175, 165, 250, 130, "Class descriptions", "six semantic views"),
        (1465, 165, 205, 130, "CLIP encoder", "text features"),
        (1710, 165, 200, 130, "De-centering", "remove global center"),
        (1945, 165, 170, 130, "PCA removal", "PCA debias"),
    ]
    for x, y, w, h, title, sub in text_nodes:
        parts.append(node_svg(x, y, w, h, title, sub, COLORS["text"], COLORS["text_border"]))
    parts += [
        svg_arrow(1425, 230, 1465, 230),
        svg_arrow(1670, 230, 1710, 230),
        svg_arrow(1910, 230, 1945, 230),
    ]
    parts.append(svg_text_lines(2012, 370, ["P_txt"], 25, COLORS["text_border"], "700"))

    # Fusion module
    parts.append(node_svg(455, 688, 260, 110, "Visual subprototypes", "{s_n,m}", COLORS["support"], COLORS["support_border"]))
    parts.append(node_svg(790, 688, 345, 110, "Text-guided attention", "softmax(P_txt * s_n,m)", COLORS["fusion"], COLORS["fusion_border"]))
    parts.append(node_svg(1210, 688, 245, 110, "Dynamic gate", "reweight visual evidence", COLORS["fusion"], COLORS["fusion_border"]))
    parts.append(node_svg(1535, 688, 205, 110, "P_TGV", "text-guided visual prototype", COLORS["fusion"], COLORS["fusion_border"]))
    parts += [
        svg_polyline([(845, 480), (845, 610), (585, 610), (585, 688)], COLORS["support_border"], 3.0),
        svg_polyline([(2012, 370), (2012, 610), (963, 610), (963, 688)], COLORS["text_border"], 3.0),
        svg_arrow(715, 743, 790, 743),
        svg_arrow(1135, 743, 1210, 743),
        svg_arrow(1455, 743, 1535, 743),
    ]

    # Detection stream
    det_nodes = [
        (95, 1025, 170, 105, "Query image", ""),
        (305, 1025, 190, 105, "DINO encoder", "multi-scale tokens"),
        (535, 1025, 205, 105, "Encoder tokens", "candidate regions"),
        (780, 1025, 250, 105, "Query selection", "prototype-guided"),
        (1070, 1025, 240, 105, "Content enhancement", "prototype-guided"),
        (1350, 1025, 190, 105, "DINO decoder", ""),
        (1575, 1025, 185, 105, "H_obj", "object feature"),
        (1800, 970, 230, 95, "Prototype classifier", "cos(H_obj, P_TGV)"),
        (1800, 1095, 230, 95, "Box regressor", "L1 + GIoU"),
    ]
    for x, y, w, h, title, sub in det_nodes:
        fill = COLORS["det"] if title not in {"Cosine classifier", "Box regression"} else COLORS["white"]
        stroke = COLORS["det_border"] if title not in {"Cosine classifier", "Box regression"} else COLORS["line"]
        parts.append(node_svg(x, y, w, h, title, sub, fill, stroke))
    parts += [
        svg_arrow(265, 1078, 305, 1078),
        svg_arrow(495, 1078, 535, 1078),
        svg_arrow(740, 1078, 780, 1078),
        svg_arrow(1030, 1078, 1070, 1078),
        svg_arrow(1310, 1078, 1350, 1078),
        svg_arrow(1540, 1078, 1580, 1078),
        svg_polyline([(1770, 1078), (1790, 1078), (1790, 1018), (1810, 1018)]),
        svg_polyline([(1770, 1078), (1790, 1078), (1790, 1142), (1810, 1142)]),
    ]
    parts.append(node_svg(2048, 1032, 95, 120, "Final detections", "", COLORS["red"], COLORS["red_border"]))
    parts += [
        svg_arrow(2030, 1018, 2048, 1060, COLORS["ink"], 2.4),
        svg_arrow(2030, 1142, 2048, 1126, COLORS["ink"], 2.4),
    ]

    # Prototype injections from P_TGV to DINO stages.
    parts += [
        svg_polyline([(1638, 798), (1638, 910), (905, 910), (905, 1025)], COLORS["fusion_border"], 3.2),
        svg_polyline([(1638, 798), (1638, 910), (1190, 910), (1190, 1025)], COLORS["fusion_border"], 3.2),
        svg_polyline([(1638, 798), (1638, 910), (1935, 910), (1935, 970)], COLORS["fusion_border"], 3.2),
    ]
    parts.append(svg_text_lines(1710, 914, ["prototype prior"], 21, COLORS["fusion_border"], "700", anchor="start"))

    # Training box.
    parts.append(svg_round_rect(90, 1248, 2020, 46, "#FFFFFF", COLORS["line"], sw=1.8, r=12, dash="8 8"))
    parts.append(
        svg_text_lines(
            1100,
            1279,
            ["Training: Hungarian matching + classification loss + L1/GIoU box loss + prototype relational alignment"],
            23,
            COLORS["muted"],
            "600",
        )
    )

    parts.append("</svg>")
    SVG_PATH.write_text("\n".join(parts), encoding="utf-8")


def pil_color(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    subtitle: str,
    title_font: ImageFont.FreeTypeFont,
    sub_font: ImageFont.FreeTypeFont,
    fill: str = COLORS["ink"],
) -> None:
    x, y, w, h = box
    max_chars = max(8, int(w / 18))
    title_lines = wrap_text(title, max_chars)
    sub_lines = wrap_text(subtitle, max_chars + 4) if subtitle else []
    title_line_height = int(title_font.size * 1.08)
    sub_line_height = int(sub_font.size * 1.12)
    total_height = len(title_lines) * title_line_height + (len(sub_lines) * sub_line_height if sub_lines else 0)
    cursor_y = y + (h - total_height) / 2
    for line in title_lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        draw.text((x + w / 2 - (bbox[2] - bbox[0]) / 2, cursor_y), line, font=title_font, fill=pil_color(fill))
        cursor_y += title_line_height
    for line in sub_lines:
        bbox = draw.textbbox((0, 0), line, font=sub_font)
        draw.text((x + w / 2 - (bbox[2] - bbox[0]) / 2, cursor_y), line, font=sub_font, fill=pil_color(COLORS["muted"]))
        cursor_y += sub_line_height


def draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = COLORS["ink"], width: int = 4) -> None:
    draw.line([start, end], fill=pil_color(color), width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    length = 18
    spread = 0.45
    points = [
        end,
        (end[0] - length * math.cos(angle - spread), end[1] - length * math.sin(angle - spread)),
        (end[0] - length * math.cos(angle + spread), end[1] - length * math.sin(angle + spread)),
    ]
    draw.polygon(points, fill=pil_color(color))


def draw_polyline_arrow(draw: ImageDraw.ImageDraw, points: Sequence[tuple[int, int]], color: str = COLORS["ink"], width: int = 4) -> None:
    draw.line(points, fill=pil_color(color), width=width, joint="curve")
    draw_arrow(draw, points[-2], points[-1], color, width)


def draw_png() -> None:
    scale = 2
    img = Image.new("RGB", (W * scale, H * scale), "white")
    draw = ImageDraw.Draw(img)

    def s_rect(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x, y, w, h = rect
        return x * scale, y * scale, (x + w) * scale, (y + h) * scale

    def rr(rect: tuple[int, int, int, int], fill: str, outline: str, width: int = 3, radius: int = 20) -> None:
        draw.rounded_rectangle(s_rect(rect), radius=radius * scale, fill=pil_color(fill), outline=pil_color(outline), width=width * scale)

    def text(x: int, y: int, content: str, font: ImageFont.FreeTypeFont, fill: str = COLORS["ink"], anchor: str = "mm") -> None:
        draw.text((x * scale, y * scale), content, font=font, fill=pil_color(fill), anchor=anchor)

    def node(rect: tuple[int, int, int, int], title: str, subtitle: str, fill: str, stroke: str) -> None:
        rr(rect, fill, stroke, 3, 16)
        x, y, w, h = rect
        draw_wrapped_text(
            draw,
            (x * scale, y * scale, w * scale, h * scale),
            title,
            subtitle,
            load_font(21 * scale, True),
            load_font(16 * scale, False),
        )

    # Panels and headers
    for rect, title, stroke in [
        ((60, 80, 1000, 470), "Support visual stream", COLORS["support_border"]),
        ((1140, 80, 1000, 470), "Text prototype stream", COLORS["text_border"]),
        ((410, 610, 1380, 270), "Text-guided visual prototype construction", COLORS["fusion_border"]),
        ((60, 940, 2080, 300), "Prototype-guided DINO detection", COLORS["det_border"]),
    ]:
        rr(rect, COLORS["panel"], stroke, 3, 24)
        x, y, _, _ = rect
        draw.text(((x + 28) * scale, (y + 20) * scale), title, font=load_font(26 * scale, True), fill=pil_color(stroke))

    for x, y, w, h, title, sub in [
        (95, 165, 175, 115, "Support set", "K-shot boxes"),
        (310, 165, 190, 115, "DINOv2", "feature extractor"),
        (540, 165, 190, 115, "RoIAlign", "ROI features"),
        (770, 165, 230, 115, "Z-Entropy", "visual purifier"),
        (385, 365, 250, 115, "Instance pooling", "ROI vectors"),
        (705, 365, 285, 115, "Role subprototypes", "multi-center aggregation"),
    ]:
        node((x, y, w, h), title, sub, COLORS["support"], COLORS["support_border"])
    for a, b in [((270, 222), (310, 222)), ((500, 222), (540, 222)), ((730, 222), (770, 222)), ((635, 422), (705, 422))]:
        draw_arrow(draw, (a[0] * scale, a[1] * scale), (b[0] * scale, b[1] * scale), width=4 * scale)
    draw_polyline_arrow(draw, [(885 * scale, 280 * scale), (885 * scale, 322 * scale), (510 * scale, 322 * scale), (510 * scale, 365 * scale)], width=4 * scale)
    text(848, 514, "P_vis, {s_n,m}", load_font(25 * scale, True), COLORS["support_border"])

    for x, y, w, h, title, sub in [
        (1175, 165, 250, 130, "Class descriptions", "six semantic views"),
        (1465, 165, 205, 130, "CLIP encoder", "text features"),
        (1710, 165, 200, 130, "De-centering", "remove global center"),
        (1945, 165, 170, 130, "PCA removal", "PCA debias"),
    ]:
        node((x, y, w, h), title, sub, COLORS["text"], COLORS["text_border"])
    for a, b in [((1425, 230), (1465, 230)), ((1670, 230), (1710, 230)), ((1910, 230), (1945, 230))]:
        draw_arrow(draw, (a[0] * scale, a[1] * scale), (b[0] * scale, b[1] * scale), width=4 * scale)
    text(2012, 370, "P_txt", load_font(25 * scale, True), COLORS["text_border"])

    for x, y, w, h, title, sub, fill, stroke in [
        (455, 688, 260, 110, "Visual subprototypes", "{s_n,m}", COLORS["support"], COLORS["support_border"]),
        (790, 688, 345, 110, "Text-guided attention", "softmax(P_txt * s_n,m)", COLORS["fusion"], COLORS["fusion_border"]),
        (1210, 688, 245, 110, "Dynamic gate", "reweight visual evidence", COLORS["fusion"], COLORS["fusion_border"]),
        (1535, 688, 205, 110, "P_TGV", "text-guided visual prototype", COLORS["fusion"], COLORS["fusion_border"]),
    ]:
        node((x, y, w, h), title, sub, fill, stroke)
    draw_polyline_arrow(draw, [(845 * scale, 480 * scale), (845 * scale, 610 * scale), (585 * scale, 610 * scale), (585 * scale, 688 * scale)], COLORS["support_border"], 5 * scale)
    draw_polyline_arrow(draw, [(2012 * scale, 370 * scale), (2012 * scale, 610 * scale), (963 * scale, 610 * scale), (963 * scale, 688 * scale)], COLORS["text_border"], 5 * scale)
    for a, b in [((715, 743), (790, 743)), ((1135, 743), (1210, 743)), ((1455, 743), (1535, 743))]:
        draw_arrow(draw, (a[0] * scale, a[1] * scale), (b[0] * scale, b[1] * scale), width=4 * scale)

    for x, y, w, h, title, sub in [
        (95, 1025, 170, 105, "Query image", ""),
        (305, 1025, 190, 105, "DINO encoder", "multi-scale tokens"),
        (535, 1025, 205, 105, "Encoder tokens", "candidate regions"),
        (780, 1025, 250, 105, "Query selection", "prototype-guided"),
        (1070, 1025, 240, 105, "Content enhancement", "prototype-guided"),
        (1350, 1025, 190, 105, "DINO decoder", ""),
        (1575, 1025, 185, 105, "H_obj", "object feature"),
        (1800, 970, 230, 95, "Prototype classifier", "cos(H_obj, P_TGV)"),
        (1800, 1095, 230, 95, "Box regressor", "L1 + GIoU"),
        (2048, 1032, 95, 120, "Final detections", ""),
    ]:
        fill = COLORS["det"] if title not in {"Cosine classifier", "Box regression"} else COLORS["white"]
        stroke = COLORS["det_border"] if title not in {"Cosine classifier", "Box regression"} else COLORS["line"]
        if title == "Final detections":
            fill, stroke = COLORS["red"], COLORS["red_border"]
        node((x, y, w, h), title, sub, fill, stroke)
    for a, b in [
        ((265, 1078), (305, 1078)),
        ((495, 1078), (535, 1078)),
        ((740, 1078), (780, 1078)),
        ((1030, 1078), (1070, 1078)),
        ((1310, 1078), (1350, 1078)),
        ((1540, 1078), (1580, 1078)),
    ]:
        draw_arrow(draw, (a[0] * scale, a[1] * scale), (b[0] * scale, b[1] * scale), width=4 * scale)
    draw_polyline_arrow(draw, [(1770 * scale, 1078 * scale), (1790 * scale, 1078 * scale), (1790 * scale, 1018 * scale), (1810 * scale, 1018 * scale)], width=4 * scale)
    draw_polyline_arrow(draw, [(1770 * scale, 1078 * scale), (1790 * scale, 1078 * scale), (1790 * scale, 1142 * scale), (1810 * scale, 1142 * scale)], width=4 * scale)
    draw_arrow(draw, (2030 * scale, 1018 * scale), (2048 * scale, 1060 * scale), width=4 * scale)
    draw_arrow(draw, (2030 * scale, 1142 * scale), (2048 * scale, 1126 * scale), width=4 * scale)

    for pts in [
        [(1638, 798), (1638, 910), (905, 910), (905, 1025)],
        [(1638, 798), (1638, 910), (1190, 910), (1190, 1025)],
        [(1638, 798), (1638, 910), (1935, 910), (1935, 970)],
    ]:
        draw_polyline_arrow(draw, [(x * scale, y * scale) for x, y in pts], COLORS["fusion_border"], 5 * scale)
    draw.text((1710 * scale, 895 * scale), "prototype prior", font=load_font(21 * scale, True), fill=pil_color(COLORS["fusion_border"]))

    rr((90, 1248, 2020, 46), COLORS["white"], COLORS["line"], 2, 12)
    text(
        1100,
        1279,
        "Training: Hungarian matching + classification loss + L1/GIoU box loss + prototype relational alignment",
        load_font(23 * scale, True),
        COLORS["muted"],
    )

    img.save(PNG_PATH, "PNG", optimize=True)


def draw_pdf() -> None:
    page_w, page_h = landscape((W, H))
    c = canvas.Canvas(str(PDF_PATH), pagesize=(page_w, page_h))
    # Keep the vector PDF simple and faithful by embedding the high-resolution PNG.
    c.drawImage(str(PNG_PATH), 0, 0, width=page_w, height=page_h, preserveAspectRatio=True, mask="auto")
    c.showPage()
    c.save()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_svg()
    draw_png()
    draw_pdf()
    print(f"SVG: {SVG_PATH}")
    print(f"PNG: {PNG_PATH}")
    print(f"PDF: {PDF_PATH}")


if __name__ == "__main__":
    main()
