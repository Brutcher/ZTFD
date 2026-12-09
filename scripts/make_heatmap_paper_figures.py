from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdf_canvas


def class_title(dirname: str) -> str:
    name = dirname
    if name.startswith("coco_"):
        name = name[len("coco_") :]
    name = re.sub(r"_5shot_seed\d+$", "", name)
    return name.replace("_", " ").title()


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def resize_to_square(image: Image.Image, tile_size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tile_size, tile_size), "white")
    x = (tile_size - image.width) // 2
    y = (tile_size - image.height) // 2
    tile.paste(image, (x, y))
    return tile


def make_panel(
    image_paths: list[Path],
    title: str,
    output_path: Path,
    tile_size: int,
    columns: int,
    gutter: int,
    margin: int,
    title_h: int,
) -> Image.Image:
    rows = (len(image_paths) + columns - 1) // columns
    width = margin * 2 + columns * tile_size + (columns - 1) * gutter
    height = margin + title_h + rows * tile_size + (rows - 1) * gutter + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(42, bold=True)
    bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width - (bbox[2] - bbox[0])) // 2, margin), title, fill=(20, 20, 20), font=title_font)

    y0 = margin + title_h
    for index, path in enumerate(image_paths):
        row, col = divmod(index, columns)
        x = margin + col * (tile_size + gutter)
        y = y0 + row * (tile_size + gutter)
        tile = resize_to_square(Image.open(path), tile_size)
        canvas.paste(tile, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(300, 300))
    save_pdf(canvas, output_path.with_suffix(".pdf"))
    return canvas


def save_pdf(image: Image.Image, output_path: Path, dpi: int = 300) -> None:
    width_pt = image.width / dpi * 72
    height_pt = image.height / dpi * 72
    pdf = pdf_canvas.Canvas(str(output_path), pagesize=(width_pt, height_pt))
    pdf.drawImage(ImageReader(image), 0, 0, width=width_pt, height=height_pt)
    pdf.showPage()
    pdf.save()


def collect_images(class_dir: Path, kind: str) -> list[Path]:
    paths = sorted(class_dir.glob(f"*_{kind}.png"))
    if not paths:
        raise FileNotFoundError(f"No {kind} images found in {class_dir}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose prototype heatmaps into paper-ready panels.")
    parser.add_argument("--input", type=Path, default=Path("outputs/prototype_heatmaps_batch"))
    parser.add_argument("--output", type=Path, default=Path("outputs/prototype_heatmaps_batch_paper_figures"))
    parser.add_argument("--tile-size", type=int, default=360)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--gutter", type=int, default=8)
    parser.add_argument("--margin", type=int, default=28)
    parser.add_argument("--title-height", type=int, default=62)
    args = parser.parse_args()

    class_dirs = sorted(path for path in args.input.iterdir() if path.is_dir())
    summary: list[str] = []
    for class_dir in class_dirs:
        title = class_title(class_dir.name)
        for kind in ("overlay", "heatmap"):
            image_paths = collect_images(class_dir, kind)
            output_path = args.output / kind / f"{class_dir.name}_{kind}_panel.png"
            make_panel(
                image_paths=image_paths,
                title=title,
                output_path=output_path,
                tile_size=args.tile_size,
                columns=args.columns,
                gutter=args.gutter,
                margin=args.margin,
                title_h=args.title_height,
            )
            summary.append(f"{output_path.as_posix()} ({len(image_paths)} images)")

    manifest = args.output / "manifest.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Generated {len(summary)} panels under {args.output}")


if __name__ == "__main__":
    main()
