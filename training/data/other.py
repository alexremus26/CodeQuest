"""Negative (`other`) examples for the CAPTCHA-type classifier.

The classifier has to say "this crop is not one of the CAPTCHA families" for
ordinary page crops: buttons, icons, navigation bars, dialogs, form fields.
Those are the *negatives* of the detector pipeline; feeding a screenshot crop
to the CAPTCHA solver is a real failure mode.

Two sources are supported:

* ``--other-dir`` -- real non-CAPTCHA screenshots (ideal).
* a deterministic PIL generator -- used when no real directory is supplied.
  It draws synthetic UI screenshots (pages, toolbars, dialogs, icon grids,
  forms) with random palettes and layouts.

**No CAPTCHA image may be used as `other`.**  The real-image loader rejects
files that are part of the CAPTCHA manifest / dataset tree, and
:func:`check_split_leakage` cross-checks exact image hashes so a copied CAPTCHA
image cannot silently become a negative.

Splits are group-aware: byte-identical images always land in the same split, so
the same screenshot cannot leak from train into val/test.  Synthetic images are
generated separately for each split with disjoint seeds.
"""

from __future__ import annotations

import json
import random
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

from training.data.split import _file_hash

OTHER_CLASS_KEY = "other"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_SYNTH_OTHER = 1500
SYNTHETIC_VERSION = 1

_SPLITS = ("train", "val", "test")

# UI-looking words.  They are drawn horizontally at normal UI sizes, never
# warped/rotated/noised like a CAPTCHA.
_UI_WORDS = (
    "Home",
    "Search",
    "Settings",
    "Profile",
    "Messages",
    "Save",
    "Cancel",
    "OK",
    "Next",
    "Back",
    "Upload",
    "Menu",
    "Dashboard",
    "Notifications",
    "Log in",
    "Sign up",
    "Help",
    "Docs",
    "Files",
    "Edit",
    "View",
    "Tools",
    "Add",
    "Remove",
    "Continue",
    "Account",
    "Projects",
    "Reports",
)

_PALETTES = (
    {
        "bg": (245, 246, 248),
        "panel": (255, 255, 255),
        "text": (32, 38, 45),
        "muted": (130, 138, 148),
        "accent": (35, 109, 224),
        "border": (218, 222, 228),
    },
    {
        "bg": (238, 241, 245),
        "panel": (250, 251, 252),
        "text": (24, 30, 38),
        "muted": (110, 118, 128),
        "accent": (0, 150, 136),
        "border": (205, 212, 220),
    },
    {
        "bg": (30, 34, 42),
        "panel": (42, 48, 58),
        "text": (236, 239, 244),
        "muted": (156, 165, 178),
        "accent": (88, 166, 255),
        "border": (62, 70, 82),
    },
    {
        "bg": (250, 247, 242),
        "panel": (255, 255, 255),
        "text": (46, 38, 32),
        "muted": (140, 126, 112),
        "accent": (219, 96, 52),
        "border": (229, 219, 208),
    },
    {
        "bg": (235, 244, 255),
        "panel": (255, 255, 255),
        "text": (24, 40, 64),
        "muted": (112, 130, 152),
        "accent": (79, 70, 229),
        "border": (204, 218, 238),
    },
)


def count_image_files(root: str | Path | None) -> int:
    """Number of image files under *root* (0 when it does not exist)."""
    if root is None:
        return 0
    path = Path(root)
    if not path.exists() or not path.is_dir():
        return 0
    return sum(
        1
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTS
    )


def list_image_files(root: str | Path) -> list[Path]:
    """Sorted recursive list of image files."""
    path = Path(root)
    if not path.exists() or not path.is_dir():
        return []
    return sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_EXTS
    )


def _resolve(path: str | Path) -> Path:
    try:
        return Path(path).resolve()
    except OSError:
        return Path(path)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _row(image: Path, split: str, source: str, meta: dict[str, Any] | None = None) -> dict[str, str]:
    return {
        "image": str(image),
        "class_key": OTHER_CLASS_KEY,
        "label_json": "{}",
        "instruction": "",
        "source": str(image),
        "meta_json": json.dumps(meta or {"other_source": source}, ensure_ascii=False),
        "split": split,
    }


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------


def _split_targets(
    total: int, ratios: Sequence[float] = (0.8, 0.1, 0.1)
) -> dict[str, int]:
    """Image-level targets, with one sample in val/test whenever possible."""
    if total <= 0:
        return {name: 0 for name in _SPLITS}
    if total == 1:
        return {"train": 1, "val": 0, "test": 0}
    if total == 2:
        # Validation matters more than test for threshold selection.
        return {"train": 1, "val": 1, "test": 0}

    n_train = max(1, int(total * ratios[0]))
    n_val = max(1, int(total * ratios[1]))
    n_test = max(1, total - n_train - n_val)

    # Shrink train first if the three minimums overshoot a tiny dataset.
    while n_train + n_val + n_test > total and n_train > 1:
        n_train -= 1
    n_test = max(1, total - n_train - n_val)
    return {"train": n_train, "val": n_val, "test": n_test}


def assign_other_splits(
    rows: list[dict[str, Any]],
    *,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Assign splits to real `other` rows without splitting duplicate groups.

    Exact duplicates (same file hash) are kept together.  A greedy pass fills
    the three splits near the requested ratios; a repair pass makes sure val
    and test are not empty when there are enough distinct groups to allow it.
    """
    if not rows:
        return rows

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_file_hash(row["image"])].append(row)

    group_list = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(group_list)
    group_list.sort(key=len, reverse=True)

    targets = _split_targets(len(rows), ratios)
    current = {name: 0 for name in _SPLITS}
    assigned: list[tuple[list[dict[str, Any]], str]] = []

    for group in group_list:
        split = max(
            _SPLITS,
            key=lambda name: (targets[name] - current[name], name != "train"),
        )
        for row in group:
            row["split"] = split
        current[split] += len(group)
        assigned.append((group, split))

    def count(split: str) -> int:
        return sum(len(group) for group, name in assigned if name == split)

    # A large duplicate group can make the greedy pass fill train only.  Move
    # the smallest group from a non-empty source so val/test get examples too.
    for wanted in ("val", "test"):
        if count(wanted) > 0:
            continue
        candidates = [
            index
            for index, (group, split) in enumerate(assigned)
            if split != wanted and count(split) > len(group)
        ]
        if not candidates:
            continue
        index = min(candidates, key=lambda i: (len(assigned[i][0]), assigned[i][1] != "train"))
        group, _ = assigned[index]
        for row in group:
            row["split"] = wanted
        assigned[index] = (group, wanted)

    if len(groups) >= 3 and (count("val") == 0 or count("test") == 0):
        warnings.warn(
            "other: duplicate groups are too large to populate val/test safely",
            stacklevel=2,
        )
    return rows


# ---------------------------------------------------------------------------
# Real screenshots
# ---------------------------------------------------------------------------


def real_other_rows(
    other_dir: str | Path,
    *,
    captcha_rows: Iterable[dict[str, Any]] = (),
    dataset_root: str | Path | None = None,
    real_eval_dir: str | Path | None = None,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load real non-CAPTCHA images and assign leakage-free splits.

    Raises ``ValueError`` for CAPTCHA images (manifest/dataset root), for
    ``data/real_eval`` itself, and for any image byte-identical to a real-eval
    fixture, even if copied into another directory.
    """
    other_root = _resolve(other_dir)
    protected_root = _resolve(real_eval_dir) if real_eval_dir else None
    if protected_root is not None and (
        other_root == protected_root or _is_relative_to(other_root, protected_root)
    ):
        raise ValueError(
            f"--other-dir points at/inside the real-eval fixtures ({protected_root}); "
            "real-eval images are test-only and cannot be used as `other`."
        )

    files = list_image_files(other_dir)
    if not files:
        return []

    captcha_paths = {
        _resolve(row["image"])
        for row in captcha_rows
        if row.get("image")
    }
    root = None
    if dataset_root:
        candidate = Path(dataset_root)
        if candidate.exists():
            root = _resolve(candidate)
    protected_hashes = (
        {_file_hash(path) for path in list_image_files(protected_root)}
        if protected_root is not None and protected_root.exists()
        else set()
    )

    rejected: list[tuple[str, Path]] = []
    for path in files:
        resolved = _resolve(path)
        if resolved in captcha_paths or (root is not None and _is_relative_to(resolved, root)):
            rejected.append(("CAPTCHA image", path))
        elif protected_root is not None and _is_relative_to(resolved, protected_root):
            rejected.append(("real-eval fixture", path))
        elif protected_hashes and _file_hash(path) in protected_hashes:
            rejected.append(("byte-identical real-eval fixture", path))

    if rejected:
        examples = ", ".join(f"{reason}: {path}" for reason, path in rejected[:5])
        raise ValueError(
            f"{len(rejected)} forbidden image(s) found in --other-dir; "
            f"refusing to use them as 'other': {examples}. "
            "Use only non-CAPTCHA, non-real-eval screenshots."
        )

    rows = [_row(path, "", "real", {"other_source": "real"}) for path in files]
    return assign_other_splits(rows, ratios=ratios, seed=seed)


# ---------------------------------------------------------------------------
# Synthetic screenshots
# ---------------------------------------------------------------------------


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    value: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    draw.text(xy, value, font=font, fill=fill)


def _rounded(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _safe_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    left, top, right, bottom = box
    left, right = sorted((left, right))
    top, bottom = sorted((top, bottom))
    if right - left < 1 or bottom - top < 1:
        return
    draw.rectangle((left, top, right, bottom), fill=fill, outline=outline, width=width)


def _icon(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    rng: random.Random,
) -> None:
    left, top, right, bottom = box
    if right - left < 8 or bottom - top < 8:
        return
    kind = rng.choice(("circle", "square", "triangle", "lines", "plus", "grid"))
    if kind == "circle":
        draw.ellipse(box, outline=color, width=2)
    elif kind == "square":
        _safe_rect(
            draw,
            (left + 3, top + 3, right - 3, bottom - 3),
            outline=color,
            width=2,
        )
    elif kind == "triangle":
        draw.polygon(
            [(left + (right - left) // 2, top + 3), (right - 3, bottom - 3), (left + 3, bottom - 3)],
            outline=color,
            width=2,
        )
    elif kind == "lines":
        for step in range(3):
            y = top + 4 + step * max(1, (bottom - top - 8) // 2)
            draw.line((left + 3, y, right - 3, y), fill=color, width=2)
    elif kind == "plus":
        cx, cy = (left + right) // 2, (top + bottom) // 2
        draw.line((left + 4, cy, right - 4, cy), fill=color, width=2)
        draw.line((cx, top + 4, cx, bottom - 4), fill=color, width=2)
    else:
        cx, cy = (left + right) // 2, (top + bottom) // 2
        draw.line((left + 4, cy, right - 4, cy), fill=color, width=2)
        draw.line((cx, top + 4, cx, bottom - 4), fill=color, width=2)
        _safe_rect(
            draw,
            (left + 5, top + 5, cx - 2, cy - 2),
            outline=color,
            width=1,
        )
        _safe_rect(
            draw,
            (cx + 2, cy + 2, right - 5, bottom - 5),
            outline=color,
            width=1,
        )


def _draw_page(draw, width, height, palette, rng) -> None:
    font = _font(max(9, min(18, width // 40)))
    small = _font(max(8, min(14, width // 55)))
    header = max(28, height // 9)
    draw.rectangle((0, 0, width, header), fill=palette["panel"])
    draw.line((0, header, width, header), fill=palette["border"], width=1)
    _icon(draw, (10, header // 2 - 7, 24, header // 2 + 7), palette["accent"], rng)
    _text(draw, (32, header // 2 - font.size // 2), rng.choice(_UI_WORDS), font, palette["text"])

    if width > 280 and rng.random() < 0.6:
        sidebar = max(64, int(width * rng.uniform(0.18, 0.3)))
        draw.rectangle((0, header, sidebar, height), fill=palette["panel"])
        draw.line((sidebar, header, sidebar, height), fill=palette["border"], width=1)
        for index in range(rng.randint(2, 5)):
            y = header + 16 + index * 26
            if y + 10 > height:
                break
            _icon(draw, (12, y, 24, y + 12), palette["muted"], rng)
            _text(draw, (32, y - 2), rng.choice(_UI_WORDS), small, palette["text"])
        left = sidebar + 14
    else:
        left = 14

    right = width - 14
    top = header + 14
    for index in range(rng.randint(2, 5)):
        card_h = max(28, rng.randint(30, max(31, (height - top) // 3)))
        if top + card_h > height - 8:
            break
        _rounded(
            draw,
            (left, top, right, top + card_h),
            8,
            palette["panel"],
            palette["border"],
        )
        _text(draw, (left + 12, top + 8), rng.choice(_UI_WORDS), font, palette["text"])
        for line in range(rng.randint(1, 2)):
            y = top + 26 + line * 10
            if y < top + card_h - 4:
                draw.rectangle(
                    (left + 12, y, left + 12 + rng.randint(20, max(21, (right - left) // 2)), y + 4),
                    fill=palette["muted"],
                )
        top += card_h + 10


def _draw_dialog(draw, width, height, palette, rng) -> None:
    font = _font(max(10, min(20, width // 32)))
    small = _font(max(8, min(14, width // 50)))
    draw.rectangle((0, 0, width, height), fill=palette["bg"])
    box_w = max(120, int(width * rng.uniform(0.55, 0.82)))
    box_h = max(80, int(height * rng.uniform(0.45, 0.72)))
    left = (width - box_w) // 2
    top = (height - box_h) // 2
    # Soft shadow + panel.
    _rounded(draw, (left + 4, top + 5, left + box_w + 4, top + box_h + 5), 12, palette["border"])
    _rounded(draw, (left, top, left + box_w, top + box_h), 12, palette["panel"], palette["border"])
    title_h = max(28, box_h // 5)
    _rounded(draw, (left, top, left + box_w, top + title_h), 12, palette["panel"])
    draw.line((left, top + title_h, left + box_w, top + title_h), fill=palette["border"], width=1)
    _text(draw, (left + 14, top + 8), rng.choice(_UI_WORDS), font, palette["text"])
    for index in range(rng.randint(2, 4)):
        y = top + title_h + 14 + index * 18
        if y + 6 < top + box_h - 44:
            draw.rectangle(
                (left + 14, y, left + 14 + rng.randint(30, max(31, box_w - 40)), y + 5),
                fill=palette["muted"],
            )
    button_w = max(48, box_w // 4)
    button_h = max(22, min(30, box_h // 6))
    for index, word in enumerate(("Cancel", "OK")):
        bx = left + box_w - (2 - index) * (button_w + 10) - 10
        by = top + box_h - button_h - 10
        if bx > left:
            fill = palette["accent"] if word == "OK" else palette["panel"]
            color = (255, 255, 255) if word == "OK" else palette["text"]
            _rounded(draw, (bx, by, bx + button_w, by + button_h), 6, fill, palette["border"])
            _text(draw, (bx + 8, by + 5), word, small, color)


def _draw_icons(draw, width, height, palette, rng) -> None:
    font = _font(max(9, min(16, width // 40)))
    _text(draw, (12, 10), rng.choice(_UI_WORDS), font, palette["text"])
    cols = rng.randint(2, 5)
    gap = max(8, width // 30)
    cell = max(28, (width - gap * (cols + 1)) // cols)
    top = max(34, height // 8)
    rows = max(1, (height - top - gap) // (cell + gap))
    for row in range(rows):
        for col in range(cols):
            left = gap + col * (cell + gap)
            y = top + row * (cell + gap)
            if y + cell > height - gap or left + cell > width - gap:
                continue
            shade = rng.randint(0, 12)
            fill = tuple(max(0, min(255, channel + shade)) for channel in palette["panel"])
            _rounded(draw, (left, y, left + cell, y + cell), max(6, cell // 6), fill, palette["border"])
            pad = max(6, cell // 5)
            _icon(draw, (left + pad, y + pad, left + cell - pad, y + cell - pad), palette["accent"], rng)
            word = rng.choice(_UI_WORDS)
            if cell >= 46:
                _text(draw, (left + 4, y + cell - 13), word[: max(3, cell // 8)], _font(8), palette["muted"])


def _draw_form(draw, width, height, palette, rng) -> None:
    font = _font(max(10, min(18, width // 36)))
    small = _font(max(8, min(13, width // 52)))
    _text(draw, (14, 12), rng.choice(_UI_WORDS), font, palette["text"])
    top = max(38, height // 7)
    left = max(14, width // 10)
    right = width - left
    for index in range(rng.randint(2, 4)):
        if top + 42 > height - 10:
            break
        _text(draw, (left, top), rng.choice(_UI_WORDS), small, palette["muted"])
        _rounded(
            draw,
            (left, top + 14, right, top + 34),
            5,
            palette["panel"],
            palette["border"],
        )
        top += 44
    button_w = max(56, min(120, (right - left) // 3))
    button_h = 26
    by = min(height - button_h - 10, top + 6)
    _rounded(draw, (right - button_w, by, right, by + button_h), 6, palette["accent"])
    _text(draw, (right - button_w + 12, by + 6), rng.choice(("Save", "Continue", "Next")), small, (255, 255, 255))


def _draw_toolbar(draw, width, height, palette, rng) -> None:
    font = _font(max(8, min(14, width // 45)))
    bar_h = max(26, height // 8)
    draw.rectangle((0, 0, width, bar_h), fill=palette["panel"])
    draw.line((0, bar_h, width, bar_h), fill=palette["border"], width=1)
    x = 8
    for _ in range(rng.randint(2, 5)):
        if x + 18 > width - 8:
            break
        _icon(draw, (x, bar_h // 2 - 7, x + 14, bar_h // 2 + 7), palette["accent"], rng)
        x += 24
    top = bar_h + 10
    for index in range(rng.randint(2, 5)):
        if top + 22 > height - 8:
            break
        _icon(draw, (10, top, 26, top + 16), palette["muted"], rng)
        _text(draw, (34, top + 1), rng.choice(_UI_WORDS), font, palette["text"])
        draw.line((34, top + 20, width - 10, top + 20), fill=palette["border"], width=1)
        top += 28


def _draw_gallery(draw, width, height, palette, rng) -> None:
    font = _font(max(9, min(15, width // 42)))
    _text(draw, (12, 10), rng.choice(_UI_WORDS), font, palette["text"])
    cols = rng.randint(2, 3)
    gap = max(8, width // 28)
    cell_w = max(40, (width - gap * (cols + 1)) // cols)
    cell_h = max(38, int(cell_w * rng.uniform(0.55, 0.85)))
    top = max(34, height // 9)
    rows = max(1, (height - top - gap) // (cell_h + gap))
    for row in range(rows):
        for col in range(cols):
            left = gap + col * (cell_w + gap)
            y = top + row * (cell_h + gap)
            if y + cell_h > height - gap or left + cell_w > width - gap:
                continue
            _rounded(draw, (left, y, left + cell_w, y + cell_h), 6, palette["panel"], palette["border"])
            if cell_h < 36:
                continue
            inner = (left + 6, y + 6, left + cell_w - 6, y + cell_h - 20)
            if inner[2] <= inner[0] or inner[3] <= inner[1]:
                continue
            _safe_rect(
                draw,
                inner,
                fill=tuple(max(0, c - 14) for c in palette["bg"]),
            )
            _icon(
                draw,
                (inner[0] + 4, inner[1] + 4, inner[2] - 4, inner[3] - 4),
                palette["accent"],
                rng,
            )
            _text(draw, (left + 6, y + cell_h - 15), rng.choice(_UI_WORDS)[:10], _font(9), palette["muted"])


def synthesize_other_image(rng: random.Random, *, max_width: int = 512, max_height: int = 384) -> Image.Image:
    """Draw one deterministic synthetic UI screenshot (RGB PIL image)."""
    width = rng.randint(140, max(141, max_width))
    height = rng.randint(90, max(91, max_height))
    palette = rng.choice(_PALETTES)
    image = Image.new("RGB", (width, height), palette["bg"])
    draw = ImageDraw.Draw(image)
    layout = rng.choice(("page", "dialog", "icons", "form", "toolbar", "gallery"))
    {
        "page": _draw_page,
        "dialog": _draw_dialog,
        "icons": _draw_icons,
        "form": _draw_form,
        "toolbar": _draw_toolbar,
        "gallery": _draw_gallery,
    }[layout](draw, width, height, palette, rng)
    return image


def generate_synthetic_other(
    out_dir: str | Path,
    count: int,
    *,
    seed: int = 42,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
) -> list[dict[str, str]]:
    """Generate *count* synthetic screenshots, with disjoint seeds per split."""
    if count <= 0:
        return []

    out_dir = Path(out_dir)
    targets = _split_targets(count, ratios)
    offsets = {"train": 0, "val": 10_000_000, "test": 20_000_000}
    rows: list[dict[str, str]] = []

    for split in _SPLITS:
        amount = targets[split]
        if amount <= 0:
            continue
        folder = out_dir / split
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(amount):
            image_seed = seed * 100_000_019 + offsets[split] + index
            rng = random.Random(image_seed)
            image = synthesize_other_image(rng)
            path = folder / f"other_synth_{index:06d}.png"
            image.save(path, format="PNG")
            rows.append(
                _row(
                    path,
                    split,
                    "synthetic",
                    {
                        "other_source": "synthetic",
                        "generator_version": SYNTHETIC_VERSION,
                        "seed": image_seed,
                    },
                )
            )
    return rows


def collect_other_rows(
    *,
    other_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    synth_count: int = DEFAULT_SYNTH_OTHER,
    captcha_rows: Iterable[dict[str, Any]] = (),
    dataset_root: str | Path | None = None,
    real_eval_dir: str | Path | None = "data/real_eval",
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> tuple[list[dict[str, str]], str]:
    """Return ``(rows, source)`` for the `other` class.

    Real screenshots win when ``other_dir`` contains images; otherwise the
    deterministic synthetic generator is used.  ``source`` is ``"real"``,
    ``"synthetic"`` or ``"none"``.
    """
    real_rows = (
        real_other_rows(
            other_dir,
            captcha_rows=captcha_rows,
            dataset_root=dataset_root,
            real_eval_dir=real_eval_dir,
            ratios=ratios,
            seed=seed,
        )
        if other_dir
        else []
    )
    if real_rows:
        return real_rows, "real"

    if synth_count > 0:
        if cache_dir is None:
            raise ValueError("cache_dir is required when generating synthetic 'other' images")
        return (
            generate_synthetic_other(cache_dir, synth_count, seed=seed, ratios=ratios),
            "synthetic",
        )

    return [], "none"


def check_split_leakage(
    rows: Iterable[dict[str, Any]],
    *,
    other_class_key: str = OTHER_CLASS_KEY,
) -> None:
    """Reject exact-duplicate leakage and CAPTCHA images used as `other`.

    * An image hash may not appear in two different splits.
    * An image hash may not be both a CAPTCHA class and `other`.
    """
    seen: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        image = row.get("image")
        if not image:
            continue
        path = Path(image)
        if not path.exists():
            raise ValueError(f"Manifest image does not exist: {path}")
        digest = _file_hash(path)
        split = row.get("split", "")
        kind = "other" if row.get("class_key") == other_class_key else "captcha"

        previous = seen.get(digest)
        if previous is None:
            seen[digest] = (split, kind, str(path))
            continue

        previous_split, previous_kind, previous_path = previous
        if previous_split != split:
            raise ValueError(
                "Train/val/test leakage: identical image in "
                f"{previous_split} ({previous_path}) and {split} ({path}). "
                "Rebuild the manifest with training.data.split --dedupe."
            )
        if previous_kind != kind:
            raise ValueError(
                "CAPTCHA image used as 'other': "
                f"{previous_path} ({previous_kind}) == {path} ({kind}). "
                "Use non-CAPTCHA screenshots only."
            )
