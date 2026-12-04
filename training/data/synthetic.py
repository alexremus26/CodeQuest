"""Generate synthetic CAPTCHAs in the style of 2captcha's Normal CAPTCHA.

The real widget shows **outlined** letters (white fill + coloured stroke),
a light background with coloured dots/lines, and **4-7 characters**. Our
original dataset only has filled letters and exactly 6 characters, which is
why the CRNN failed on the live site.

This generator is deliberately *not* trained on the real 2captcha image
(which is identical on every load and must never be memorised). It draws
random characters, colours, positions and noise.

**Hardcoding prohibition:** never render, copy or otherwise include the fixed
live CAPTCHA image in a training set, and never target its exact answer with
``--require-char`` / ``--require-bigram``. Those options are only for generic
hard examples (for instance a confusable character class), not for a specific
evaluation string.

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

# The live widget has a lot of small red/pink dots.
RED_NOISE = [(230, 80, 90), (220, 40, 60), (240, 130, 140), (200, 30, 50)]

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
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
    *,
    dots_range: tuple[int, int] = (15, 45),
    red_noise_prob: float = 0.7,
) -> None:
    """Light background with coloured dots and a few thin lines."""
    dots = rng.randint(*dots_range)
    for _ in range(dots):
        x = rng.uniform(0, width)
        y = rng.uniform(0, height)
        radius = rng.uniform(0.8, 2.8)
        color = (
            rng.choice(RED_NOISE)
            if rng.random() < red_noise_prob
            else rng.choice(NOISE_COLORS)
        )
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
    *,
    spacing_range: tuple[float, float] = (-2.0, 1.5),
    uppercase_prob: float = 0.3,
    shadow_prob: float = 0.75,
    shadow_offset: tuple[float, float] = (1.5, 3.5),
    stroke_range: tuple[int, int] = (2, 3),
    outline_prob: float = 0.75,
    dots_range: tuple[int, int] = (15, 45),
    red_noise_prob: float = 0.7,
    require_char: str | None = None,
    require_prob: float = 0.0,
    require_bigrams: list[str] | None = None,
    require_bigram_prob: float = 0.0,
) -> tuple[Image.Image, str]:
    """Return one synthetic CAPTCHA image and its label."""
    alphabet = (
        string.digits + string.ascii_uppercase
        if rng.random() < uppercase_prob
        else CHARSET
    )
    label = "".join(rng.choice(alphabet) for _ in range(rng.randint(4, 7)))
    if require_char and rng.random() < require_prob:
        position = rng.randrange(len(label))
        label = label[:position] + require_char + label[position + 1 :]
    if require_bigrams and rng.random() < require_bigram_prob:
        bigram = rng.choice(require_bigrams)
        if len(label) >= len(bigram):
            position = rng.randrange(len(label) - len(bigram) + 1)
            label = label[:position] + bigram + label[position + len(bigram) :]
    background = rng.choice([(255, 255, 255), (252, 252, 250), (248, 248, 248)])
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    _draw_background(
        draw,
        rng,
        width,
        height,
        dots_range=dots_range,
        red_noise_prob=red_noise_prob,
    )

    font_size = rng.randint(36, 48) - max(0, len(label) - 5) * 2
    font = _load_font(rng.choice(fonts), font_size)

    outlined = rng.random() < outline_prob
    color = rng.choice(TEXT_COLORS)
    if outlined:
        fill = rng.choice([(255, 255, 255), (250, 250, 250)])
        stroke_fill = color
        stroke_width = rng.randint(*stroke_range)
    else:
        fill = color
        stroke_fill = color
        stroke_width = 0

    # The live widget uses wide, bold glyphs that fill almost the whole crop.
    stretch = rng.uniform(1.0, 1.3) if outlined else rng.uniform(1.0, 1.15)
    spacing = rng.uniform(*spacing_range)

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
        if rng.random() < shadow_prob:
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
    # Shrink if the text overflows, then widen the glyphs to fill ~90% of the
    # crop like the live widget does (it has almost no side margins).
    max_tile_height = max(tile.height for tile, _, _ in entries)
    fit = min(
        1.0,
        (width - 10) / max(total, 1),
        (height - 6) / max(max_tile_height, 1),
    )
    fill_factor = min(1.5, max(1.0, (width * 0.90) / max(total * fit, 1)))
    scale_x = fit * fill_factor
    scale_y = fit
    cursor = (width - total * scale_x) / 2

    for tile, shadow_tile, advance in entries:
        new_width = max(1, int(round(tile.width * scale_x)))
        new_height = max(1, int(round(tile.height * scale_y)))
        if (new_width, new_height) != tile.size:
            tile = tile.resize((new_width, new_height), Image.BICUBIC)
        if shadow_tile is not None:
            shadow_tile = shadow_tile.resize(
                (
                    max(1, int(round(shadow_tile.width * scale_x))),
                    max(1, int(round(shadow_tile.height * scale_y))),
                ),
                Image.BICUBIC,
            )

        jitter_x = rng.uniform(-1.0, 1.0) * scale_x
        jitter_y = rng.uniform(-3.0, 3.0) * scale_y
        x = int(cursor + (advance * scale_x - tile.width) / 2 + jitter_x)
        y = int((height - tile.height) / 2 + jitter_y)

        if shadow_tile is not None:
            offset = int(round(rng.uniform(*shadow_offset) * scale_x))
            image.paste(shadow_tile, (x + offset, y + offset), shadow_tile)
        image.paste(tile, (x, y), tile)
        cursor += advance * scale_x + spacing * scale_x

    return image, label


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic real-style CAPTCHAs.")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--count", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--width", type=int, default=250)
    parser.add_argument("--height", type=int, default=50)
    parser.add_argument(
        "--font",
        action="append",
        default=[],
        help="bold TrueType font path (repeatable); autodetected if omitted",
    )
    parser.add_argument("--spacing-min", type=float, default=-2.0)
    parser.add_argument("--spacing-max", type=float, default=1.5)
    parser.add_argument("--uppercase-prob", type=float, default=0.3)
    parser.add_argument("--shadow-prob", type=float, default=0.75)
    parser.add_argument("--shadow-offset-min", type=float, default=1.5)
    parser.add_argument("--shadow-offset-max", type=float, default=3.5)
    parser.add_argument("--stroke-min", type=int, default=2)
    parser.add_argument("--stroke-max", type=int, default=3)
    parser.add_argument("--outline-prob", type=float, default=0.75)
    parser.add_argument("--dots-min", type=int, default=15)
    parser.add_argument("--dots-max", type=int, default=45)
    parser.add_argument("--red-noise-prob", type=float, default=0.7)
    parser.add_argument(
        "--require-char",
        default=None,
        help="force a generic character into a fraction of labels "
        "(hard-example mining; never a fixed live CAPTCHA answer)",
    )
    parser.add_argument("--require-prob", type=float, default=0.0)
    parser.add_argument(
        "--require-bigram",
        action="append",
        default=[],
        help="force a generic two-character context, e.g. A1 (repeatable; "
        "never a fixed live CAPTCHA answer)",
    )
    parser.add_argument("--require-bigram-prob", type=float, default=0.0)
    args = parser.parse_args(argv)

    fonts = find_fonts(args.font or None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"fonts: {fonts}")
    print(f"generating {args.count} images into {out} ...")

    for index in range(args.count):
        rng = random.Random(args.seed + index)
        image, label = generate_image(
            rng,
            fonts,
            args.width,
            args.height,
            spacing_range=(args.spacing_min, args.spacing_max),
            uppercase_prob=args.uppercase_prob,
            shadow_prob=args.shadow_prob,
            shadow_offset=(args.shadow_offset_min, args.shadow_offset_max),
            stroke_range=(args.stroke_min, args.stroke_max),
            outline_prob=args.outline_prob,
            dots_range=(args.dots_min, args.dots_max),
            red_noise_prob=args.red_noise_prob,
            require_char=args.require_char,
            require_prob=args.require_prob,
            require_bigrams=args.require_bigram,
            require_bigram_prob=args.require_bigram_prob,
        )
        image.save(out / f"{label}__{index:06d}.png")
        if (index + 1) % 10000 == 0:
            print(f"  {index + 1}/{args.count}", flush=True)

    print("done")


if __name__ == "__main__":
    main()
