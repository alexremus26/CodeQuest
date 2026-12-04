"""Parsers for the official Code Quest dataset.

The dataset has one folder per CAPTCHA family, and **each family stores its
labels in a different format**. Examples:

    classic character CAPTCHA/002Bf9.png
        -> the label is the file name: "002Bf9"

    inverted-letter selection/00000.txt
        -> bbox lines: "(128,177,172,218);"

    3x3 grid selection/<id>/instruction.txt
        -> "Position coordinates: [4, 6, 8]"

    arithmetic-character CAPTCHA/<expr>/<expr>.txt
        -> "result: Eleven"

    sequential-letter ordering/YOC/YOC.txt
        -> "Y (128, 66, 158, 104)" lines

This module hides all of that behind one function, `iter_samples(root)`, which
returns a flat stream of `Sample` objects with the same shape. The rest of
`training/` never has to care about the per-class formats.

Run it directly to see what it finds:

    python -m training.data.parsers --root dataset/dataset
"""

from __future__ import annotations

import argparse
import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Common record
# ---------------------------------------------------------------------------


@dataclass
class Sample:
    """One dataset item, regardless of which folder it comes from.

    Attributes:
        class_key:  stable ASCII name of the class (e.g. "classic_character").
        image:      path to the image, or None for text-only classes (CSVs).
        label:      class-specific label (str, list, or dict -- see parsers).
        instruction: the human instruction line, when the class has one.
        source:     the file the label was read from (txt/csv/image).
        meta:       extra fields that do not fit anywhere else.
    """

    class_key: str
    image: Path | None
    label: Any
    instruction: str | None = None
    source: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Class registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassSpec:
    key: str
    folder: str
    kind: str  # "image" or "text"


# The archive uses typographic characters in folder names (×, ‐). They are
# written here with plain ASCII; `_norm()` makes the match insensitive to that.
CLASS_SPECS: tuple[ClassSpec, ...] = (
    ClassSpec("grid_3x3_selection", "3x3 grid selection", "image"),
    ClassSpec("jigsaw_swap_selection", "3x3 jigsaw-swap selection", "image"),
    ClassSpec("alignment_sliders", "alignment sliders", "image"),
    ClassSpec("arithmetic_character", "arithmetic-character CAPTCHA", "image"),
    ClassSpec("arithmetic_selection", "arithmetic-selection", "image"),
    ClassSpec("brightness_discrimination", "brightness discrimination", "image"),
    ClassSpec("classic_character", "classic character CAPTCHA", "image"),
    ClassSpec("color_discrimination", "color discrimination", "image"),
    ClassSpec("commonsense_reasoning", "commonsense reasoning", "text"),
    ClassSpec("distorted_word", "distorted-word CAPTCHA", "image"),
    ClassSpec("full_image_grid_selection", "full-image grid selection", "image"),
    ClassSpec("geometric_shape", "geometric-shape recognition", "image"),
    ClassSpec("hollow_pattern", "hollow-pattern recognition", "image"),
    ClassSpec("inverted_letter", "inverted-letter selection", "image"),
    ClassSpec("rotated_letter", "rotated-letter selection", "image"),
    ClassSpec("rotation_block", "rotation-block", "image"),
    ClassSpec("sequential_letter", "sequential-letter ordering", "image"),
    ClassSpec("sliding_block", "sliding-block", "image"),
    ClassSpec("text_arithmetic", "text-based arithmetic", "text"),
    ClassSpec("vowel_selection", "vowel selection", "image"),
)

IMAGE_CLASS_KEYS: tuple[str, ...] = tuple(s.key for s in CLASS_SPECS if s.kind == "image")
TEXT_CLASS_KEYS: tuple[str, ...] = tuple(s.key for s in CLASS_SPECS if s.kind == "text")


# ---------------------------------------------------------------------------
# Small text/file helpers
# ---------------------------------------------------------------------------


def _norm(name: str) -> str:
    """Normalize a folder name so '×' / 'x' and '‐' / '-' match."""
    name = (
        name.replace("×", "x")
        .replace("‐", "-")  # U+2010
        .replace("‑", "-")  # U+2011
        .replace("–", "-")  # en dash
        .replace("—", "-")  # em dash
    )
    name = unicodedata.normalize("NFKD", name)
    name = "".join(ch for ch in name if not unicodedata.combining(ch))
    name = name.lower()
    return re.sub(r"[^a-z0-9]+", " ", name).strip()


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")


def _subdirs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_dir())


def _first_file(folder: Path, exts: set[str]) -> Path | None:
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in exts:
            return path
    return None


_INSTRUCTION_KEYWORDS = (
    "click",
    "write",
    "calculate",
    "pick",
    "select",
    "type",
    "order",
    "solve",
    "identify",
)


def _instruction(text: str) -> str | None:
    """Return the line that looks like the task instruction."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines:
        if any(word in line.lower() for word in _INSTRUCTION_KEYWORDS):
            return line
    for line in lines:
        if re.search(r"[A-Za-z]{3}", line):
            return line
    return None


_QUAD_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")
_PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def _tag_before(line: str) -> str | None:
    """Text before the first '(' on a line, e.g. '680' from '680: (..)'."""
    head = line.split("(", 1)[0].strip().strip(":：,，;；")
    return head or None


def parse_bboxes(text: str) -> list[dict[str, Any]]:
    """Extract every bounding box from a label file.

    Supports all formats seen in the dataset:
        (x1, y1, x2, y2)
        (x1, y1, x2, y2);
        (x1, y1) to (x2, y2)
        U: (x1, y1, x2, y2)
        Y (x1, y1, x2, y2)

    Returns a list of {"bbox": [x1, y1, x2, y2], "tag": str | None}.
    """
    items: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        quads = _QUAD_RE.findall(line)
        if quads:
            for quad in quads:
                items.append(
                    {"bbox": [int(v) for v in quad], "tag": _tag_before(line)}
                )
            continue

        # "(x1, y1) to (x2, y2)" -> one box built from two pairs
        pairs = _PAIR_RE.findall(line)
        if len(pairs) >= 2:
            box = [
                int(pairs[0][0]),
                int(pairs[0][1]),
                int(pairs[1][0]),
                int(pairs[1][1]),
            ]
            items.append({"bbox": box, "tag": _tag_before(line)})

    return items


def _ints_in_brackets(text: str) -> list[int]:
    match = re.search(r"\[([^\]]*)\]", text)
    return [int(v) for v in re.findall(r"\d+", match.group(1))] if match else []


def _last_int_list(text: str) -> list[int]:
    """Last line that is only digits/commas, e.g. '3,4,5,7' or '1   0'."""
    for line in reversed([ln.strip() for ln in text.splitlines() if ln.strip()]):
        if re.fullmatch(r"[\d,\s]+", line) and re.search(r"\d", line):
            return [int(v) for v in re.findall(r"\d+", line)]
    return []


def _first_int(text: str) -> int | None:
    match = re.search(r"\d+", text)
    return int(match.group(0)) if match else None


def _maybe_int(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


# ---------------------------------------------------------------------------
# Per-class parsers
# ---------------------------------------------------------------------------


def _parse_grid_3x3_selection(folder: Path) -> Iterator[Sample]:
    """Each sample: <id>/collage.jpg + <id>/instruction.txt.

    Label: grid cells to click, from "Position coordinates: [4, 6, 8]".
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        yield Sample(
            class_key="grid_3x3_selection",
            image=image,
            label={"cells": _ints_in_brackets(text)},
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_jigsaw_swap_selection(folder: Path) -> Iterator[Sample]:
    """Each sample: <id>/<id>.jpg + <id>/<id>.txt.

    Label: the two misplaced tile indices, from the last line ("1   0").
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        yield Sample(
            class_key="jigsaw_swap_selection",
            image=image,
            label={"cells": _last_int_list(text)},
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_alignment_sliders(folder: Path) -> Iterator[Sample]:
    """One background image per slider sample: <id>_CONCAT_bg.png.

    The mouse trajectories live in the CSV (used by browser/humanize.py, not
    by the classifier), so we only expose the image here.
    """
    images = sorted(folder.glob("*_CONCAT_bg.png"))
    if not images:
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for image in images:
        yield Sample(
            class_key="alignment_sliders",
            image=image,
            label={"data_id": image.name.split("_", 1)[0]},
            source=image,
        )


def _parse_arithmetic_character(folder: Path) -> Iterator[Sample]:
    """Each sample: <expr>/<expr>.png + <expr>/<expr>.txt.

    The folder/file name is the expression ("7+1-5+8=11"); the txt holds the
    spoken answer ("result: Eleven").
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        expression = image.stem
        answer = expression.rsplit("=", 1)[-1] if "=" in expression else None
        words = re.search(r"result\s*:\s*([A-Za-z\- ]+)", text, re.I)
        yield Sample(
            class_key="arithmetic_character",
            image=image,
            label={
                "expression": expression,
                "answer": answer,
                "answer_words": words.group(1).strip() if words else None,
            },
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_arithmetic_selection(folder: Path) -> Iterator[Sample]:
    """Each sample: <id>_<k>/<id>.png + <id>_<k>/<id>.txt.

    Label: the target sum plus the selected numbers and their boxes:
        "Click on the three numbers ... add up to 1438"
        " 680: (27, 124, 91, 153)"
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        target_match = re.search(r"add up to\s+(\d+)", text, re.I)
        target = int(target_match.group(1)) if target_match else None
        selected = [
            {"value": _maybe_int(item["tag"]), "bbox": item["bbox"]}
            for item in parse_bboxes(text)
        ]
        yield Sample(
            class_key="arithmetic_selection",
            image=image,
            label={"target": target, "selected": selected},
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_brightness_discrimination(folder: Path) -> Iterator[Sample]:
    """Each sample: <id>/<id>.png + <id>/<id>.txt.

    Label: two boxes, in order: darkest star, then brightest star.
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        boxes = [item["bbox"] for item in parse_bboxes(text)]
        yield Sample(
            class_key="brightness_discrimination",
            image=image,
            label={"bboxes": boxes, "order": ["darkest", "brightest"]},
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_classic_character(folder: Path) -> Iterator[Sample]:
    """Flat folder: <label>.png. The label is the file stem."""
    for image in sorted(folder.iterdir()):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTS:
            yield Sample(
                class_key="classic_character",
                image=image,
                label=image.stem,
                source=image,
            )


def _parse_color_discrimination(folder: Path) -> Iterator[Sample]:
    """Each sample: <id>/<id>_0.png + <id>/<id>_1.txt.

    Label: colour + shape + box, from
        "Please click on the yellow star in the image."
        "(141, 110) to (189, 158)"
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        match = re.search(r"click on the (\w+) (\w+)", text, re.I)
        boxes = [item["bbox"] for item in parse_bboxes(text)]
        yield Sample(
            class_key="color_discrimination",
            image=image,
            label={
                "color": match.group(1) if match else None,
                "shape": match.group(2) if match else None,
                "bboxes": boxes,
            },
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_distorted_word(folder: Path) -> Iterator[Sample]:
    """Each sample: folder_N/generated_image.png + generated_text.txt.

    Label: the words on the last line, e.g. "world beauty".
    """
    for sub in _subdirs(folder):
        image = sub / "generated_image.png"
        txt = sub / "generated_text.txt"
        if not image.exists():
            image = _first_file(sub, IMAGE_EXTS)
        if image is None:
            continue
        text = _read(txt) if txt.exists() else ""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        words = lines[-1].split() if lines else []
        yield Sample(
            class_key="distorted_word",
            image=image,
            label={"words": words, "text": " ".join(words)},
            instruction=_instruction(text),
            source=txt if txt.exists() else sub,
            meta={"sample_id": sub.name},
        )


def _parse_full_image_grid_selection(folder: Path) -> Iterator[Sample]:
    """Each sample: <id>_<k>/<id>_<k>.jpg + .txt.

    Label: target object + grid cells, from
        "Please click the parts of the grid that contain a goose."
        "3,4,5,7"
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        instruction = _instruction(text)
        target_match = re.search(
            r"contain\s+(?:a |an )?([A-Za-z][A-Za-z ]*?)\.", instruction or ""
        )
        yield Sample(
            class_key="full_image_grid_selection",
            image=image,
            label={
                "target": target_match.group(1).strip() if target_match else None,
                "cells": _last_int_list(text),
            },
            instruction=instruction,
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_geometric_shape(folder: Path) -> Iterator[Sample]:
    """Each sample: <shape>_<id>/<shape>_<id>.png + .txt.

    Label: shape name + all boxes.
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        shape = sub.name.rsplit("_", 1)[0]
        yield Sample(
            class_key="geometric_shape",
            image=image,
            label={
                "shape": shape,
                "bboxes": [item["bbox"] for item in parse_bboxes(text)],
            },
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_hollow_pattern(folder: Path) -> Iterator[Sample]:
    """Each sample: folder_N/output.png + output.txt. Label: all boxes."""
    for sub in _subdirs(folder):
        image = sub / "output.png"
        txt = sub / "output.txt"
        if not image.exists():
            image = _first_file(sub, IMAGE_EXTS)
        if image is None:
            continue
        text = _read(txt) if txt.exists() else ""
        yield Sample(
            class_key="hollow_pattern",
            image=image,
            label={"bboxes": [item["bbox"] for item in parse_bboxes(text)]},
            instruction=_instruction(text),
            source=txt if txt.exists() else sub,
            meta={"sample_id": sub.name},
        )


def _parse_inverted_letter(folder: Path) -> Iterator[Sample]:
    """Flat folder: <id>.jpg + <id>.txt with "(x1,y1,x2,y2);" lines."""
    for image in sorted(folder.iterdir()):
        if not (image.is_file() and image.suffix.lower() in IMAGE_EXTS):
            continue
        txt = image.with_suffix(".txt")
        text = _read(txt) if txt.exists() else ""
        yield Sample(
            class_key="inverted_letter",
            image=image,
            label={"bboxes": [item["bbox"] for item in parse_bboxes(text)]},
            instruction=_instruction(text),
            source=txt if txt.exists() else image,
            meta={"sample_id": image.stem},
        )


def _parse_rotated_letter(folder: Path) -> Iterator[Sample]:
    """Each sample: <letter>_<angle>/<letter>.jpg + <letter>.txt.

    Label: letter + rotation angle + box.
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        letter = sub.name.rsplit("_", 1)[0]
        angle_match = re.search(r"by\s+(\d+)\s+degrees", text, re.I)
        angle = int(angle_match.group(1)) if angle_match else None
        if angle is None:
            first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
            angle = _first_int(first_line)
        boxes = [item["bbox"] for item in parse_bboxes(text)]
        yield Sample(
            class_key="rotated_letter",
            image=image,
            label={"letter": letter, "angle": angle, "bbox": boxes[0] if boxes else None},
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_rotation_block(folder: Path) -> Iterator[Sample]:
    """Pairs <id>_ROTATE_bg.png / <id>_ROTATE_tg.png.

    The classifier sees the background; the target is kept in meta.
    """
    for image in sorted(folder.glob("*_ROTATE_bg.png")):
        data_id = image.name.split("_", 1)[0]
        target = folder / f"{data_id}_ROTATE_tg.png"
        yield Sample(
            class_key="rotation_block",
            image=image,
            label={"data_id": data_id},
            source=image,
            meta={"template": str(target) if target.exists() else None},
        )


def _parse_sequential_letter(folder: Path) -> Iterator[Sample]:
    """Each sample: <seq>/<seq>.png + <seq>/<seq>.txt.

    Label: the ordered letters + their boxes:
        "Y (128, 66, 158, 104)"
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        items = parse_bboxes(text)
        sequence = [item["tag"] for item in items if item["tag"]]
        yield Sample(
            class_key="sequential_letter",
            image=image,
            label={"sequence": sequence, "items": items},
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_sliding_block(folder: Path) -> Iterator[Sample]:
    """Pairs <id>_SLIDER_bg.png / <id>_SLIDER_tg.png."""
    for image in sorted(folder.glob("*_SLIDER_bg.png")):
        data_id = image.name.split("_", 1)[0]
        target = folder / f"{data_id}_SLIDER_tg.png"
        yield Sample(
            class_key="sliding_block",
            image=image,
            label={"data_id": data_id},
            source=image,
            meta={"template": str(target) if target.exists() else None},
        )


def _parse_vowel_selection(folder: Path) -> Iterator[Sample]:
    """Each sample: <id>/vowel_1.jpg + <id>/vowel_1.txt.

    Label: vowel letters + boxes, from lines like "U: (165, 118, 191, 148)".
    """
    for sub in _subdirs(folder):
        image = _first_file(sub, IMAGE_EXTS)
        txt = _first_file(sub, {".txt"})
        if image is None:
            continue
        text = _read(txt) if txt else ""
        items = parse_bboxes(text)
        yield Sample(
            class_key="vowel_selection",
            image=image,
            label={
                "letters": [item["tag"] for item in items if item["tag"]],
                "bboxes": [item["bbox"] for item in items],
            },
            instruction=_instruction(text),
            source=txt or sub,
            meta={"sample_id": sub.name},
        )


def _parse_csv_qa(folder: Path, class_key: str) -> Iterator[Sample]:
    """Text-only classes: one CSV with 'question,answer' columns."""
    import csv

    csv_path = _first_file(folder, {".csv"})
    if csv_path is None:
        return
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            question = (row.get("question") or "").strip()
            answer = (row.get("answer") or "").strip()
            if question and answer:
                yield Sample(
                    class_key=class_key,
                    image=None,
                    label={"question": question, "answer": answer},
                    source=csv_path,
                )


_PARSERS = {
    "grid_3x3_selection": _parse_grid_3x3_selection,
    "jigsaw_swap_selection": _parse_jigsaw_swap_selection,
    "alignment_sliders": _parse_alignment_sliders,
    "arithmetic_character": _parse_arithmetic_character,
    "arithmetic_selection": _parse_arithmetic_selection,
    "brightness_discrimination": _parse_brightness_discrimination,
    "classic_character": _parse_classic_character,
    "color_discrimination": _parse_color_discrimination,
    "distorted_word": _parse_distorted_word,
    "full_image_grid_selection": _parse_full_image_grid_selection,
    "geometric_shape": _parse_geometric_shape,
    "hollow_pattern": _parse_hollow_pattern,
    "inverted_letter": _parse_inverted_letter,
    "rotated_letter": _parse_rotated_letter,
    "rotation_block": _parse_rotation_block,
    "sequential_letter": _parse_sequential_letter,
    "sliding_block": _parse_sliding_block,
    "vowel_selection": _parse_vowel_selection,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def discover_folders(root: str | Path) -> tuple[dict[str, Path], list[str]]:
    """Map each class key to its real folder on disk.

    Returns (found, missing) so callers can report what is absent.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    by_norm = {_norm(p.name): p for p in root.iterdir() if p.is_dir()}
    found: dict[str, Path] = {}
    missing: list[str] = []
    for spec in CLASS_SPECS:
        folder = by_norm.get(_norm(spec.folder))
        if folder is None:
            missing.append(spec.folder)
        else:
            found[spec.key] = folder
    return found, missing


def iter_samples(
    root: str | Path,
    *,
    include_text: bool = True,
    strict: bool = False,
) -> Iterator[Sample]:
    """Yield every sample in the dataset, class by class.

    Args:
        root: path to `dataset/dataset`.
        include_text: also yield the two CSV-only classes.
        strict: raise if a class folder is missing (default: warn and skip).
    """
    folders, missing = discover_folders(root)
    if missing:
        message = "Missing dataset folders: " + ", ".join(missing)
        if strict:
            raise FileNotFoundError(message)
        warnings.warn(message, stacklevel=2)

    for spec in CLASS_SPECS:
        folder = folders.get(spec.key)
        if folder is None:
            continue
        if spec.kind == "text" and not include_text:
            continue
        if spec.key in _PARSERS:
            yield from _PARSERS[spec.key](folder)
        elif spec.key in TEXT_CLASS_KEYS:
            yield from _parse_csv_qa(folder, spec.key)


# ---------------------------------------------------------------------------
# CLI: quick sanity check
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect the dataset via parsers.")
    parser.add_argument("--root", default="dataset/dataset", help="dataset root")
    parser.add_argument(
        "--show",
        type=int,
        default=0,
        help="also print N example labels per class (0 = only counts)",
    )
    args = parser.parse_args(argv)

    counts: Counter[str] = Counter()
    examples: dict[str, list[Sample]] = {}

    for sample in iter_samples(args.root, strict=True):
        counts[sample.class_key] += 1
        if args.show:
            examples.setdefault(sample.class_key, [])
            if len(examples[sample.class_key]) < args.show:
                examples[sample.class_key].append(sample)

    print(f"{'class':32} {'samples':>8}")
    print("-" * 42)
    for key in sorted(counts):
        print(f"{key:32} {counts[key]:>8}")
        for sample in examples.get(key, []):
            print(f"    image={sample.image}")
            print(f"    label={sample.label!r}")
    print("-" * 42)
    print(f"Total: {sum(counts.values())} samples in {len(counts)} classes")


if __name__ == "__main__":
    main()
