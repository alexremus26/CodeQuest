"""Generate synthetic CAPTCHAs in the style of 2captcha's Normal CAPTCHA.

The real widget shows **outlined** letters (white fill + coloured stroke),
a light background with coloured dots/lines, and **4-7 characters**. Our
original dataset only has filled letters and exactly 6 characters, which is
why the CRNN failed on the live site.

This generator is deliberately *not* trained on the real 2captcha image
(which is identical on every load and must never be memorised). It draws
random characters, colours, positions and noise.

Usage::

    python -m training.data.synthetic --out data/synthetic_style --count 60000

Output filenames are ``<label>__<id>.png``; ``scan_samples`` reads the part
before ``__`` as the label, so the same label can appear many times.
"""

from __future__ import annotations

import argparse
import random
import string
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CHARSET = string.digits + string.ascii_uppercase + string.ascii_lowercase

# Dark colours for letters (outline or fill) — close to the real widget.
TEXT_COLORS = [
    (176, 24, 30),
    (150, 18, 24),
    (24, 40, 140),
    (20, 30, 90),
    (20, 20, 20),
    (30, 90, 160),
    (140, 30, 120),
    (20, 100, 60),
]

# Brighter colours for the dots and lines in the background.
NOISE_COLORS = [
    (220, 60, 60),
    (240, 120, 40),
    (220, 180, 40),
    (60, 170, 90),
    (60, 90, 220),
    (170, 70, 200),
    (200, 40, 120),
]

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]


def find_fonts(explicit: list[str] | None = None) -> list[str]:
    if explicit:
        fonts = [font for font in explicit if Path(font).exists()]
    else:
        fonts = [font for font in FONT_CANDIDATES if Path(font).exists()]
    if not fonts:
        raise SystemExit(
            "No bold TrueType font found. Pass one with --font "
            "(e.g. /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf)."
        )
    return fonts


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


def _draw_background(
    draw: ImageDraw.ImageDraw,
    rng: random.Random,
    width: int,
    height: int,
) -> None:
    """Light background with coloured dots and a few thin lines."""
    dots = rng.randint(8, 26)
    for _ in range(dots):
        x = rng.uniform(0, width)
        y = rng.uniform(0, height)
        radius = rng.uniform(1.0, 3.2)
        color = rng.choice(NOISE_COLORS)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=color,
        )
    for _ in range(rng.randint(0, 4)):
        x1 = rng.uniform(0, width)
        y1 = rng.uniform(0, height)
        x2 = x1 + rng.uniform(-width * 0.4, width * 0.4)
        y2 = y1 + rng.uniform(-height * 0.2, height * 0.2)
        draw.line(
            (x1, y1, x2, y2),
            fill=rng.choice(NOISE_COLORS),
            width=1,
        )


def _render_char(
    char: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    stroke_fill: tuple[int, int, int],
    stroke_width: int,
    angle: float,
) -> Image.Image:
    """Render one character on a transparent canvas and rotate it slightly."""
    bbox = font.getbbox(char, stroke_width=stroke_width)
    pad = stroke_width + 4
    width = max(1, bbox[2] - bbox[0] + 2 * pad)
    height = max(1, bbox[3] - bbox[1] + 2 * pad)
    tile = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    ImageDraw.Draw(tile).text(
        (pad - bbox[0], pad - bbox[1]),
        char,
        font=font,
        fill=(*fill, 255),
        stroke_width=stroke_width,
        stroke_fill=(*stroke_fill, 255),
    )
    if angle:
        tile = tile.rotate(angle, expand=True, resample=Image.BICUBIC)
    return tile


def generate_image(
    rng: random.Random,
    fonts: list[str],
    width: int = 250,
    height: int = 50,
) -> tuple[Image.Image, str]:
    """Return one synthetic CAPTCHA image and its label."""
    label = "".join(rng.choice(CHARSET) for _ in range(rng.randint(4, 7)))
    background = rng.choice([(255, 255, 255), (252, 252, 250), (248, 248, 248)])
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    _draw_background(draw, rng, width, height)

    font_size = rng.randint(36, 48) - max(0, len(label) - 5) * 2
    font = _load_font(rng.choice(fonts), font_size)

    outlined = rng.random() < 0.75
    color = rng.choice(TEXT_COLORS)
    if outlined:
        fill = rng.choice([(255, 255, 255), (250, 250, 250)])
        stroke_fill = color
        stroke_width = rng.randint(2, 3)
    else:
        fill = color
        stroke_fill = color
        stroke_width = 0

    # The live widget uses wide, bold glyphs that fill almost the whole crop.
    stretch = rng.uniform(1.0, 1.3) if outlined else rng.uniform(1.0, 1.15)
    spacing = rng.uniform(0.5, 2.5)

    entries: list[tuple[Image.Image, Image.Image | None, float]] = []
    for char in label:
        tile = _render_char(
            char,
            font,
            fill=fill,
            stroke_fill=stroke_fill,
            stroke_width=stroke_width,
            angle=rng.uniform(-8, 8),
        )
        stretched_width = max(1, int(round(tile.width * stretch)))
        tile = tile.resize((stretched_width, tile.height), Image.BICUBIC)

        shadow_tile = None
        if rng.random() < 0.5:
            shadow = tuple(max(0, channel // 2) for channel in color)
            shadow_tile = _render_char(
                char,
                font,
                fill=shadow,
                stroke_fill=shadow,
                stroke_width=max(stroke_width, 1),
                angle=rng.uniform(-8, 8),
            )
            shadow_tile = shadow_tile.resize(
                (max(1, int(round(shadow_tile.width * stretch))), shadow_tile.height),
                Image.BICUBIC,
            )

        entries.append((tile, shadow_tile, font.getlength(char) * stretch))

    total = sum(advance for _, _, advance in entries) + spacing * (len(label) - 1)
    scale = min(1.0, (width - 10) / max(total, 1))
    cursor = (width - total * scale) / 2

    for tile, shadow_tile, advance in entries:
        if scale < 1.0:
            tile = tile.resize(
                (max(1, int(tile.width * scale)), max(1, int(tile.height * scale))),
                Image.BICUBIC,
            )
            if shadow_tile is not None:
                shadow_tile = shadow_tile.resize(
                    (
                        max(1, int(shadow_tile.width * scale)),
                        max(1, int(shadow_tile.height * scale)),
                    ),
                    Image.BICUBIC,
                )

        jitter_x = rng.uniform(-1.0, 1.0) * scale
        jitter_y = rng.uniform(-3.0, 3.0) * scale
        x = int(cursor + (advance * scale - tile.width) / 2 + jitter_x)
        y = int((height - tile.height) / 2 + jitter_y)

        if shadow_tile is not None:
            offset = int(round(rng.uniform(1.5, 3.5) * scale))
            image.paste(shadow_tile, (x + offset, y + offset), shadow_tile)
        image.paste(tile, (x, y), tile)
        cursor += advance * scale + spacing * scale

    return image, label


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic real-style CAPTCHAs.")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--count", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--width", type=int, default=250)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument(
        "--font",
        action="append",
        default=[],
        help="bold TrueType font path (repeatable); autodetected if omitted",
    )
    args = parser.parse_args(argv)

    fonts = find_fonts(args.font or None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"fonts: {fonts}")
    print(f"generating {args.count} images into {out} ...")

    for index in range(args.count):
        rng = random.Random(args.seed + index)
        image, label = generate_image(rng, fonts, args.width, args.height)
        image.save(out / f"{label}__{index:06d}.png")
        if (index + 1) % 10000 == 0:
            print(f"  {index + 1}/{args.count}", flush=True)

    print("done")


if __name__ == "__main__":
    main()
