from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "论文编写" / "figures"
SVG_PATH = OUT_DIR / "ztfd_framework_left_training.svg"
PNG_PATH = OUT_DIR / "ztfd_framework_left_training.png"
PDF_PATH = OUT_DIR / "ztfd_framework_left_training.pdf"

W, H = 2500, 1350

INK = "#1E293B"
MUTED = "#64748B"
BG = "#FFFFFF"
PANEL = "#F8FAFC"
GRID = "#D7DEE8"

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
    for word in words:
        cand = word if not cur else f"{cur} {word}"
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def svg_text(
    x: float,
    y: float,
    lines: Sequence[str],
    size: int,
    color: str = INK,
    weight: str = "400",
    anchor: str = "middle",
) -> str:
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
    title_lines = wrap(title, max(8, int(w / 13)))
    sub_lines = wrap(sub, max(10, int(w / 11))) if sub else []
    total = len(title_lines) * 24 + len(sub_lines) * 18
    start_y = y + (h - total) / 2 + 18
    parts = [svg_rect(x, y, w, h, fill, stroke, 2.4, 16)]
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

    # Main panels
    parts.append(svg_rect(65, 65, 1180, 1220, PANEL, "#94A3B8", 2.8, 28))
    parts.append(svg_rect(1320, 65, 1115, 1220, PANEL, "#94A3B8", 2.8, 28))
    parts.append(svg_text(95, 112, ["Training stage"], 30, INK, "700", "start"))
    parts.append(svg_text(1350, 112, ["Detection stage"], 30, INK, "700", "start"))

    # Training sub-panels: visual upper, text lower.
    parts.append(svg_rect(105, 155, 1100, 420, "#FFFFFF", BLUE, 2.5, 24))
    parts.append(svg_rect(105, 625, 1100, 320, "#FFFFFF", AMBER, 2.5, 24))
    parts.append(svg_rect(105, 995, 1100, 230, "#FFFFFF", GREEN, 2.5, 24))
    parts.append(svg_text(135, 198, ["Visual prototype stream"], 25, BLUE, "700", "start"))
    parts.append(svg_text(135, 668, ["Text prototype stream"], 25, AMBER, "700", "start"))
    parts.append(svg_text(135, 1038, ["Text-guided visual prototype"], 25, GREEN, "700", "start"))

    # Visual row
    visual_nodes = [
        (145, 285, 155, 95, "Support set", "K-shot boxes"),
        (350, 285, 155, 95, "DINOv2", "features"),
        (555, 285, 155, 95, "RoIAlign", "ROI features"),
        (760, 285, 175, 95, "Z-Entropy", "visual purifier"),
        (365, 440, 200, 95, "Instance pooling", "ROI vectors"),
        (710, 440, 225, 95, "Role subprototypes", "{s_n,m}"),
    ]
    for item in visual_nodes:
        parts.append(svg_node(*item, BLUE_FILL, BLUE))
    parts += [
        svg_arrow(300, 332, 350, 332),
        svg_arrow(505, 332, 555, 332),
        svg_arrow(710, 332, 760, 332),
        svg_path([(848, 380), (848, 410), (465, 410), (465, 440)]),
        svg_arrow(565, 488, 710, 488),
        svg_path([(822, 535), (822, 965), (470, 965), (470, 1070)], BLUE, 3.3),
    ]
    parts.append(svg_text(915, 552, ["P_vis"], 22, BLUE, "700"))

    # Text row
    text_nodes = [
        (145, 745, 205, 95, "Class descriptions", "six semantic views"),
        (410, 745, 175, 95, "CLIP encoder", "text features"),
        (645, 745, 185, 95, "De-centering", "global center"),
        (890, 745, 170, 95, "PCA removal", "debias"),
    ]
    for item in text_nodes:
        parts.append(svg_node(*item, AMBER_FILL, AMBER))
    parts += [
        svg_arrow(350, 792, 410, 792),
        svg_arrow(585, 792, 645, 792),
        svg_arrow(830, 792, 890, 792),
        svg_path([(975, 840), (975, 965), (735, 965), (735, 1070)], AMBER, 3.3),
    ]
    parts.append(svg_text(1012, 895, ["P_txt"], 22, AMBER, "700"))

    # Fusion row
    fusion_nodes = [
        (350, 1070, 210, 90, "Visual subprototypes", "{s_n,m}"),
        (650, 1070, 245, 90, "Text-guided attention", "soft selection"),
        (985, 1070, 175, 90, "P_TGV", "guided prototype"),
    ]
    for i, item in enumerate(fusion_nodes):
        fill = BLUE_FILL if i == 0 else GREEN_FILL
        stroke = BLUE if i == 0 else GREEN
        parts.append(svg_node(*item, fill, stroke))
    parts += [
        svg_arrow(560, 1115, 650, 1115),
        svg_arrow(895, 1115, 985, 1115),
        svg_path([(1160, 1115), (1285, 1115), (1285, 230), (1370, 230)], GREEN, 4.0),
    ]
    parts.append(svg_text(1390, 255, ["prototype prior"], 19, GREEN, "700", "start"))

    # Detection stage
    det_nodes = [
        (1370, 380, 155, 95, "Query image", ""),
        (1570, 380, 170, 95, "DINO encoder", "multi-scale"),
        (1785, 380, 175, 95, "Encoder tokens", "regions"),
        (1995, 285, 210, 95, "Query selection", "guided by P_TGV"),
        (1995, 475, 210, 95, "Content enhancement", "guided by P_TGV"),
        (1570, 720, 170, 95, "DINO decoder", ""),
        (1785, 720, 175, 95, "H_obj", "object feature"),
        (1995, 670, 210, 90, "Prototype classifier", "cos(H_obj, P_TGV)"),
        (1995, 815, 210, 90, "Box regressor", "L1 + GIoU"),
        (2265, 720, 120, 145, "Final detections", ""),
    ]
    for i, item in enumerate(det_nodes):
        if i == len(det_nodes) - 1:
            parts.append(svg_node(*item, RED_FILL, RED))
        elif i in (7, 8):
            parts.append(svg_node(*item, "#FFFFFF", VIOLET))
        else:
            parts.append(svg_node(*item, VIOLET_FILL, VIOLET))
    parts += [
        svg_arrow(1525, 430, 1570, 430),
        svg_arrow(1740, 430, 1785, 430),
        svg_path([(1960, 430), (1975, 430), (1975, 333), (1995, 333)]),
        svg_path([(1960, 430), (1975, 430), (1975, 523), (1995, 523)]),
        svg_path([(2100, 570), (2100, 650), (1655, 650), (1655, 720)]),
        svg_arrow(1740, 768, 1785, 768),
        svg_path([(1960, 768), (1975, 768), (1975, 715), (1995, 715)]),
        svg_path([(1960, 768), (1975, 768), (1975, 860), (1995, 860)]),
        svg_arrow(2205, 715, 2265, 765),
        svg_arrow(2205, 860, 2265, 820),
        # P_TGV injections
        svg_path([(1370, 230), (2225, 230), (2225, 333), (2205, 333)], GREEN, 3.3),
        svg_path([(2225, 230), (2225, 523), (2205, 523)], GREEN, 3.3),
        svg_path([(2225, 230), (2225, 715), (2205, 715)], GREEN, 3.3),
    ]

    # Training objective
    parts.append(svg_rect(1350, 1120, 1040, 55, "#FFFFFF", GRID, 1.8, 15))
    parts.append(svg_text(1870, 1155, ["Training objective: Hungarian matching + classification + L1/GIoU + relational alignment"], 21, MUTED, "600"))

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

    def rect(x: int, y: int, w: int, h: int, fill: str, stroke: str, width: int = 3, r: int = 18) -> None:
        d.rounded_rectangle((sx(x), sx(y), sx(x + w), sx(y + h)), radius=sx(r), fill=rgb(fill), outline=rgb(stroke), width=sx(width))

    def txt(x: int, y: int, text: str, size: int, color: str = INK, bold: bool = False, anchor: str = "mm") -> None:
        d.text((sx(x), sx(y)), text, font=font(size * scale, bold), fill=rgb(color), anchor=anchor)

    def node(x: int, y: int, w: int, h: int, title: str, sub: str, fill: str, stroke: str) -> None:
        rect(x, y, w, h, fill, stroke, 3, 16)
        title_lines = wrap(title, max(8, int(w / 18)))
        sub_lines = wrap(sub, max(9, int(w / 16))) if sub else []
        tf = font(20 * scale, True)
        sf = font(15 * scale, False)
        lh1 = int(tf.size * 1.12)
        lh2 = int(sf.size * 1.15)
        total = len(title_lines) * lh1 + len(sub_lines) * lh2
        cy = sx(y) + (sx(h) - total) / 2
        for line in title_lines:
            bb = d.textbbox((0, 0), line, font=tf)
            d.text((sx(x + w / 2) - (bb[2] - bb[0]) / 2, cy), line, font=tf, fill=rgb(INK))
            cy += lh1
        for line in sub_lines:
            bb = d.textbbox((0, 0), line, font=sf)
            d.text((sx(x + w / 2) - (bb[2] - bb[0]) / 2, cy), line, font=sf, fill=rgb(MUTED))
            cy += lh2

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
        d.line([(sx(x), sx(y)) for x, y in points], fill=rgb(color), width=sx(width), joint="curve")
        arrow(points[-2][0], points[-2][1], points[-1][0], points[-1][1], color, width)

    # Main panels
    rect(65, 65, 1180, 1220, PANEL, "#94A3B8", 3, 28)
    rect(1320, 65, 1115, 1220, PANEL, "#94A3B8", 3, 28)
    txt(95, 112, "Training stage", 30, INK, True, "lm")
    txt(1350, 112, "Detection stage", 30, INK, True, "lm")

    rect(105, 155, 1100, 420, "#FFFFFF", BLUE, 3, 24)
    rect(105, 625, 1100, 320, "#FFFFFF", AMBER, 3, 24)
    rect(105, 995, 1100, 230, "#FFFFFF", GREEN, 3, 24)
    txt(135, 198, "Visual prototype stream", 25, BLUE, True, "lm")
    txt(135, 668, "Text prototype stream", 25, AMBER, True, "lm")
    txt(135, 1038, "Text-guided visual prototype", 25, GREEN, True, "lm")

    for item in [
        (145, 285, 155, 95, "Support set", "K-shot boxes"),
        (350, 285, 155, 95, "DINOv2", "features"),
        (555, 285, 155, 95, "RoIAlign", "ROI features"),
        (760, 285, 175, 95, "Z-Entropy", "visual purifier"),
        (365, 440, 200, 95, "Instance pooling", "ROI vectors"),
        (710, 440, 225, 95, "Role subprototypes", "{s_n,m}"),
    ]:
        node(*item, BLUE_FILL, BLUE)
    for p in [((300, 332), (350, 332)), ((505, 332), (555, 332)), ((710, 332), (760, 332)), ((565, 488), (710, 488))]:
        arrow(*p[0], *p[1])
    path([(848, 380), (848, 410), (465, 410), (465, 440)])
    path([(822, 535), (822, 965), (470, 965), (470, 1070)], BLUE, 5)
    txt(915, 552, "P_vis", 22, BLUE, True)

    for item in [
        (145, 745, 205, 95, "Class descriptions", "six semantic views"),
        (410, 745, 175, 95, "CLIP encoder", "text features"),
        (645, 745, 185, 95, "De-centering", "global center"),
        (890, 745, 170, 95, "PCA removal", "debias"),
    ]:
        node(*item, AMBER_FILL, AMBER)
    for p in [((350, 792), (410, 792)), ((585, 792), (645, 792)), ((830, 792), (890, 792))]:
        arrow(*p[0], *p[1])
    path([(975, 840), (975, 965), (735, 965), (735, 1070)], AMBER, 5)
    txt(1012, 895, "P_txt", 22, AMBER, True)

    for item, fill, stroke in [
        ((350, 1070, 210, 90, "Visual subprototypes", "{s_n,m}"), BLUE_FILL, BLUE),
        ((650, 1070, 245, 90, "Text-guided attention", "soft selection"), GREEN_FILL, GREEN),
        ((985, 1070, 175, 90, "P_TGV", "guided prototype"), GREEN_FILL, GREEN),
    ]:
        node(*item, fill, stroke)
    arrow(560, 1115, 650, 1115)
    arrow(895, 1115, 985, 1115)
    path([(1160, 1115), (1285, 1115), (1285, 230), (1370, 230)], GREEN, 6)
    txt(1390, 255, "prototype prior", 19, GREEN, True, "lm")

    for item, fill, stroke in [
        ((1370, 380, 155, 95, "Query image", ""), VIOLET_FILL, VIOLET),
        ((1570, 380, 170, 95, "DINO encoder", "multi-scale"), VIOLET_FILL, VIOLET),
        ((1785, 380, 175, 95, "Encoder tokens", "regions"), VIOLET_FILL, VIOLET),
        ((1995, 285, 210, 95, "Query selection", "guided by P_TGV"), VIOLET_FILL, VIOLET),
        ((1995, 475, 210, 95, "Content enhancement", "guided by P_TGV"), VIOLET_FILL, VIOLET),
        ((1570, 720, 170, 95, "DINO decoder", ""), VIOLET_FILL, VIOLET),
        ((1785, 720, 175, 95, "H_obj", "object feature"), VIOLET_FILL, VIOLET),
        ((1995, 670, 210, 90, "Prototype classifier", "cos(H_obj, P_TGV)"), "#FFFFFF", VIOLET),
        ((1995, 815, 210, 90, "Box regressor", "L1 + GIoU"), "#FFFFFF", VIOLET),
        ((2265, 720, 120, 145, "Final detections", ""), RED_FILL, RED),
    ]:
        node(*item, fill, stroke)
    arrow(1525, 430, 1570, 430)
    arrow(1740, 430, 1785, 430)
    path([(1960, 430), (1975, 430), (1975, 333), (1995, 333)])
    path([(1960, 430), (1975, 430), (1975, 523), (1995, 523)])
    path([(2100, 570), (2100, 650), (1655, 650), (1655, 720)])
    arrow(1740, 768, 1785, 768)
    path([(1960, 768), (1975, 768), (1975, 715), (1995, 715)])
    path([(1960, 768), (1975, 768), (1975, 860), (1995, 860)])
    arrow(2205, 715, 2265, 765)
    arrow(2205, 860, 2265, 820)
    path([(1370, 230), (2225, 230), (2225, 333), (2205, 333)], GREEN, 5)
    path([(2225, 230), (2225, 523), (2205, 523)], GREEN, 5)
    path([(2225, 230), (2225, 715), (2205, 715)], GREEN, 5)

    rect(1350, 1120, 1040, 55, "#FFFFFF", GRID, 2, 15)
    txt(1870, 1155, "Training objective: Hungarian matching + classification + L1/GIoU + relational alignment", 21, MUTED, True)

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
