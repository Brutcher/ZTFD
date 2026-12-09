from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "论文编写" / "figures"
SVG_PATH = OUT_DIR / "ztfd_framework_optimized.svg"
PNG_PATH = OUT_DIR / "ztfd_framework_optimized.png"
PDF_PATH = OUT_DIR / "ztfd_framework_optimized.pdf"

W, H = 2400, 1350

INK = "#1E293B"
MUTED = "#64748B"
GRID = "#D7DEE8"
BG = "#FFFFFF"
PANEL = "#F8FAFC"
BLUE = "#2563A8"
BLUE_FILL = "#EAF4FF"
AMBER = "#B77905"
AMBER_FILL = "#FFF7E1"
GREEN = "#16814A"
GREEN_FILL = "#EAF8EF"
VIOLET = "#684BD8"
VIOLET_FILL = "#F0ECFF"
RED = "#C24135"
RED_FILL = "#FDEBE9"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["arialbd.ttf", "calibrib.ttf"] if bold else ["arial.ttf", "calibri.ttf"]
    for name in names:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def wrap(text: str, max_chars: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def svg_text(x: float, y: float, lines: Sequence[str], size: int, color: str = INK, weight: str = "400", anchor: str = "middle") -> str:
    out = [
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}">'
    ]
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else size * 1.18
        out.append(f'<tspan x="{x:.1f}" dy="{dy:.1f}">{esc(line)}</tspan>')
    out.append("</text>")
    return "".join(out)


def svg_rect(x: float, y: float, w: float, h: float, fill: str, stroke: str, sw: float = 2.2, r: float = 18) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def svg_node(x: float, y: float, w: float, h: float, title: str, sub: str, fill: str, stroke: str) -> str:
    title_lines = wrap(title, max(10, int(w / 11)))
    sub_lines = wrap(sub, max(12, int(w / 9))) if sub else []
    total = len(title_lines) * 24 + len(sub_lines) * 18
    start_y = y + (h - total) / 2 + 18
    parts = [svg_rect(x, y, w, h, fill, stroke, 2.5, 17)]
    parts.append(svg_text(x + w / 2, start_y, title_lines, 21, INK, "700"))
    if sub_lines:
        parts.append(svg_text(x + w / 2, start_y + len(title_lines) * 27, sub_lines, 16, MUTED, "400"))
    return "\n".join(parts)


def svg_arrow(x1: float, y1: float, x2: float, y2: float, color: str = INK, sw: float = 2.7) -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#arrow)"/>'


def svg_path(points: Sequence[tuple[float, float]], color: str = INK, sw: float = 2.7) -> str:
    d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" marker-end="url(#arrow)"/>'


def draw_svg() -> None:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<marker id="arrow" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="8" markerHeight="8" orient="auto">',
        f'<path d="M0,0 L12,6 L0,12 Z" fill="{INK}"/>',
        "</marker>",
        "</defs>",
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
    ]

    panels = [
        (70, 70, 1080, 390, "A. Support visual prototype construction", BLUE),
        (1250, 70, 1080, 390, "B. Text prototype purification", AMBER),
        (345, 535, 1710, 285, "C. Text-guided visual prototype construction", GREEN),
        (70, 895, 2260, 355, "D. Prototype-guided DINO detection", VIOLET),
    ]
    for x, y, w, h, label, color in panels:
        parts.append(svg_rect(x, y, w, h, PANEL, color, 2.6, 26))
        parts.append(svg_text(x + 28, y + 43, [label], 25, color, "700", "start"))

    # A. Support stream
    support = [
        (105, 155, 170, 92, "Support set", "K-shot boxes"),
        (325, 155, 170, 92, "DINOv2", "features"),
        (545, 155, 170, 92, "RoIAlign", "ROI features"),
        (765, 155, 205, 92, "Z-Entropy", "visual purifier"),
        (375, 318, 220, 92, "Instance pooling", "ROI vectors"),
        (705, 318, 255, 92, "Role subprototypes", "multi-center aggregation"),
    ]
    for item in support:
        parts.append(svg_node(*item, BLUE_FILL, BLUE))
    parts += [
        svg_arrow(275, 201, 325, 201),
        svg_arrow(495, 201, 545, 201),
        svg_arrow(715, 201, 765, 201),
        svg_path([(868, 247), (868, 282), (485, 282), (485, 318)]),
        svg_arrow(595, 364, 705, 364),
        svg_path([(833, 410), (833, 500), (645, 500), (645, 535)], BLUE, 3.2),
    ]
    parts.append(svg_text(830, 438, ["P_vis, {s_n,m}"], 23, BLUE, "700"))

    # B. Text stream
    text = [
        (1290, 155, 230, 92, "Class descriptions", "six semantic views"),
        (1570, 155, 190, 92, "CLIP encoder", "text features"),
        (1810, 155, 205, 92, "De-centering", "global center"),
        (2065, 155, 185, 92, "PCA removal", "debias"),
    ]
    for item in text:
        parts.append(svg_node(*item, AMBER_FILL, AMBER))
    parts += [
        svg_arrow(1520, 201, 1570, 201),
        svg_arrow(1760, 201, 1810, 201),
        svg_arrow(2015, 201, 2065, 201),
        svg_path([(2160, 247), (2160, 500), (1040, 500), (1040, 535)], AMBER, 3.2),
    ]
    parts.append(svg_text(2170, 340, ["P_txt"], 23, AMBER, "700"))

    # C. Prototype construction
    mid = [
        (410, 630, 245, 92, "Visual subprototypes", "{s_n,m}"),
        (760, 630, 335, 92, "Text-guided attention", "softmax(P_txt * s_n,m)"),
        (1215, 630, 230, 92, "Dynamic gate", "reweight evidence"),
        (1570, 630, 220, 92, "P_TGV", "text-guided visual prototype"),
    ]
    fills = [BLUE_FILL, GREEN_FILL, GREEN_FILL, GREEN_FILL]
    strokes = [BLUE, GREEN, GREEN, GREEN]
    for item, fill, stroke in zip(mid, fills, strokes):
        parts.append(svg_node(*item, fill, stroke))
    parts += [
        svg_arrow(655, 676, 760, 676),
        svg_arrow(1095, 676, 1215, 676),
        svg_arrow(1445, 676, 1570, 676),
        svg_path([(1680, 722), (1680, 850), (955, 850), (955, 895)], GREEN, 3.5),
        svg_path([(1680, 722), (1680, 850), (1250, 850), (1250, 895)], GREEN, 3.5),
        svg_path([(1680, 722), (1680, 850), (1980, 850), (1980, 895)], GREEN, 3.5),
    ]
    parts.append(svg_text(1745, 848, ["prototype prior"], 19, GREEN, "700", "start"))

    # D. Detection stream
    det = [
        (105, 990, 160, 92, "Query image", ""),
        (325, 990, 175, 92, "DINO encoder", "multi-scale"),
        (560, 990, 195, 92, "Encoder tokens", "regions"),
        (815, 990, 220, 92, "Query selection", "prototype-guided"),
        (1095, 990, 235, 92, "Content enhancement", "prototype-guided"),
        (1390, 990, 175, 92, "DINO decoder", ""),
        (1625, 990, 170, 92, "H_obj", "object feature"),
        (1865, 940, 230, 85, "Prototype classifier", "cos(H_obj, P_TGV)"),
        (1865, 1067, 230, 85, "Box regressor", "L1 + GIoU"),
        (2160, 1000, 115, 118, "Final detections", ""),
    ]
    for i, item in enumerate(det):
        fill, stroke = (RED_FILL, RED) if i == len(det) - 1 else (VIOLET_FILL, VIOLET)
        if i in (7, 8):
            fill = "#FFFFFF"
        parts.append(svg_node(*item, fill, stroke))
    for a, b in [
        ((265, 1036), (325, 1036)),
        ((500, 1036), (560, 1036)),
        ((755, 1036), (815, 1036)),
        ((1035, 1036), (1095, 1036)),
        ((1330, 1036), (1390, 1036)),
        ((1565, 1036), (1625, 1036)),
    ]:
        parts.append(svg_arrow(*a, *b))
    parts += [
        svg_path([(1795, 1036), (1830, 1036), (1830, 982), (1865, 982)]),
        svg_path([(1795, 1036), (1830, 1036), (1830, 1110), (1865, 1110)]),
        svg_arrow(2095, 982, 2160, 1035),
        svg_arrow(2095, 1110, 2160, 1080),
    ]
    parts.append(svg_rect(105, 1175, 2190, 44, "#FFFFFF", GRID, 1.6, 14))
    parts.append(svg_text(1200, 1204, ["Training: Hungarian matching + classification loss + L1/GIoU box loss + prototype relational alignment"], 21, MUTED, "600"))

    parts.append("</svg>")
    SVG_PATH.write_text("\n".join(parts), encoding="utf-8")


def rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def draw_png() -> None:
    scale = 2
    img = Image.new("RGB", (W * scale, H * scale), rgb(BG))
    d = ImageDraw.Draw(img)

    def sx(v: float) -> int:
        return int(v * scale)

    def rect(x: int, y: int, w: int, h: int, fill: str, stroke: str, width: int = 3, r: int = 20) -> None:
        d.rounded_rectangle((sx(x), sx(y), sx(x + w), sx(y + h)), radius=sx(r), fill=rgb(fill), outline=rgb(stroke), width=sx(width))

    def txt(x: int, y: int, text: str, size: int, color: str = INK, bold: bool = False, anchor: str = "mm") -> None:
        d.text((sx(x), sx(y)), text, font=font(size * scale, bold), fill=rgb(color), anchor=anchor)

    def node(x: int, y: int, w: int, h: int, title: str, sub: str, fill: str, stroke: str) -> None:
        rect(x, y, w, h, fill, stroke, 3, 17)
        title_lines = wrap(title, max(9, int(w / 18)))
        sub_lines = wrap(sub, max(10, int(w / 15))) if sub else []
        tf = font(21 * scale, True)
        sf = font(15 * scale, False)
        line_h1 = int(tf.size * 1.12)
        line_h2 = int(sf.size * 1.15)
        total = len(title_lines) * line_h1 + len(sub_lines) * line_h2
        cy = sx(y) + (sx(h) - total) / 2
        for line in title_lines:
            bbox = d.textbbox((0, 0), line, font=tf)
            d.text((sx(x + w / 2) - (bbox[2] - bbox[0]) / 2, cy), line, font=tf, fill=rgb(INK))
            cy += line_h1
        for line in sub_lines:
            bbox = d.textbbox((0, 0), line, font=sf)
            d.text((sx(x + w / 2) - (bbox[2] - bbox[0]) / 2, cy), line, font=sf, fill=rgb(MUTED))
            cy += line_h2

    def arrow(x1: int, y1: int, x2: int, y2: int, color: str = INK, width: int = 4) -> None:
        d.line((sx(x1), sx(y1), sx(x2), sx(y2)), fill=rgb(color), width=sx(width))
        angle = math.atan2(y2 - y1, x2 - x1)
        length = sx(16)
        spread = 0.45
        end = (sx(x2), sx(y2))
        pts = [
            end,
            (end[0] - length * math.cos(angle - spread), end[1] - length * math.sin(angle - spread)),
            (end[0] - length * math.cos(angle + spread), end[1] - length * math.sin(angle + spread)),
        ]
        d.polygon(pts, fill=rgb(color))

    def path(points: Sequence[tuple[int, int]], color: str = INK, width: int = 4) -> None:
        scaled = [(sx(x), sx(y)) for x, y in points]
        d.line(scaled, fill=rgb(color), width=sx(width), joint="curve")
        arrow(points[-2][0], points[-2][1], points[-1][0], points[-1][1], color, width)

    for x, y, w, h, label, color in [
        (70, 70, 1080, 390, "A. Support visual prototype construction", BLUE),
        (1250, 70, 1080, 390, "B. Text prototype purification", AMBER),
        (345, 535, 1710, 285, "C. Text-guided visual prototype construction", GREEN),
        (70, 895, 2260, 355, "D. Prototype-guided DINO detection", VIOLET),
    ]:
        rect(x, y, w, h, PANEL, color, 3, 26)
        txt(x + 28, y + 43, label, 25, color, True, "lm")

    for item in [
        (105, 155, 170, 92, "Support set", "K-shot boxes"),
        (325, 155, 170, 92, "DINOv2", "features"),
        (545, 155, 170, 92, "RoIAlign", "ROI features"),
        (765, 155, 205, 92, "Z-Entropy", "visual purifier"),
        (375, 318, 220, 92, "Instance pooling", "ROI vectors"),
        (705, 318, 255, 92, "Role subprototypes", "multi-center aggregation"),
    ]:
        node(*item, BLUE_FILL, BLUE)
    for p in [((275, 201), (325, 201)), ((495, 201), (545, 201)), ((715, 201), (765, 201)), ((595, 364), (705, 364))]:
        arrow(*p[0], *p[1])
    path([(868, 247), (868, 282), (485, 282), (485, 318)])
    path([(833, 410), (833, 500), (645, 500), (645, 535)], BLUE, 5)
    txt(830, 438, "P_vis, {s_n,m}", 23, BLUE, True)

    for item in [
        (1290, 155, 230, 92, "Class descriptions", "six semantic views"),
        (1570, 155, 190, 92, "CLIP encoder", "text features"),
        (1810, 155, 205, 92, "De-centering", "global center"),
        (2065, 155, 185, 92, "PCA removal", "debias"),
    ]:
        node(*item, AMBER_FILL, AMBER)
    for p in [((1520, 201), (1570, 201)), ((1760, 201), (1810, 201)), ((2015, 201), (2065, 201))]:
        arrow(*p[0], *p[1])
    path([(2160, 247), (2160, 500), (1040, 500), (1040, 535)], AMBER, 5)
    txt(2170, 340, "P_txt", 23, AMBER, True)

    for item, fill, stroke in zip(
        [
            (410, 630, 245, 92, "Visual subprototypes", "{s_n,m}"),
            (760, 630, 335, 92, "Text-guided attention", "softmax(P_txt * s_n,m)"),
            (1215, 630, 230, 92, "Dynamic gate", "reweight evidence"),
            (1570, 630, 220, 92, "P_TGV", "text-guided visual prototype"),
        ],
        [BLUE_FILL, GREEN_FILL, GREEN_FILL, GREEN_FILL],
        [BLUE, GREEN, GREEN, GREEN],
    ):
        node(*item, fill, stroke)
    for p in [((655, 676), (760, 676)), ((1095, 676), (1215, 676)), ((1445, 676), (1570, 676))]:
        arrow(*p[0], *p[1])
    for pts in [
        [(1680, 722), (1680, 850), (955, 850), (955, 895)],
        [(1680, 722), (1680, 850), (1250, 850), (1250, 895)],
        [(1680, 722), (1680, 850), (1980, 850), (1980, 895)],
    ]:
        path(pts, GREEN, 5)
    txt(1745, 848, "prototype prior", 19, GREEN, True, "lm")

    for item, fill, stroke in [
        ((105, 990, 160, 92, "Query image", ""), VIOLET_FILL, VIOLET),
        ((325, 990, 175, 92, "DINO encoder", "multi-scale"), VIOLET_FILL, VIOLET),
        ((560, 990, 195, 92, "Encoder tokens", "regions"), VIOLET_FILL, VIOLET),
        ((815, 990, 220, 92, "Query selection", "prototype-guided"), VIOLET_FILL, VIOLET),
        ((1095, 990, 235, 92, "Content enhancement", "prototype-guided"), VIOLET_FILL, VIOLET),
        ((1390, 990, 175, 92, "DINO decoder", ""), VIOLET_FILL, VIOLET),
        ((1625, 990, 170, 92, "H_obj", "object feature"), VIOLET_FILL, VIOLET),
        ((1865, 940, 230, 85, "Prototype classifier", "cos(H_obj, P_TGV)"), "#FFFFFF", VIOLET),
        ((1865, 1067, 230, 85, "Box regressor", "L1 + GIoU"), "#FFFFFF", VIOLET),
        ((2160, 1000, 115, 118, "Final detections", ""), RED_FILL, RED),
    ]:
        node(*item, fill, stroke)
    for p in [
        ((265, 1036), (325, 1036)),
        ((500, 1036), (560, 1036)),
        ((755, 1036), (815, 1036)),
        ((1035, 1036), (1095, 1036)),
        ((1330, 1036), (1390, 1036)),
        ((1565, 1036), (1625, 1036)),
    ]:
        arrow(*p[0], *p[1])
    for pts in [
        [(1795, 1036), (1830, 1036), (1830, 982), (1865, 982)],
        [(1795, 1036), (1830, 1036), (1830, 1110), (1865, 1110)],
    ]:
        path(pts)
    arrow(2095, 982, 2160, 1035)
    arrow(2095, 1110, 2160, 1080)
    rect(105, 1175, 2190, 44, "#FFFFFF", GRID, 2, 14)
    txt(1200, 1204, "Training: Hungarian matching + classification loss + L1/GIoU box loss + prototype relational alignment", 21, MUTED, True)

    img.save(PNG_PATH, "PNG", optimize=True)


def draw_pdf() -> None:
    c = canvas.Canvas(str(PDF_PATH), pagesize=(W, H))
    c.drawImage(str(PNG_PATH), 0, 0, width=W, height=H, preserveAspectRatio=True, mask="auto")
    c.showPage()
    c.save()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_svg()
    draw_png()
    draw_pdf()
    print(SVG_PATH)
    print(PNG_PATH)
    print(PDF_PATH)


if __name__ == "__main__":
    main()
