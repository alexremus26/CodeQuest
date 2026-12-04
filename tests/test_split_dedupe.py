"""Teste pentru split-ul deduplicat (fără leakage train/test)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from training.data.split import _file_hash, assign_splits_dedup


def _make_rows(tmp_path: Path) -> list[dict]:
    rows = []
    # 6 imagini unicat + 3 duplicate exacte ale primeia
    for index in range(6):
        path = tmp_path / f"unique_{index}.png"
        path.write_bytes(f"unique-{index}".encode())
        rows.append(
            {
                "image": str(path),
                "class_key": "class_a",
                "label_json": "{}",
                "instruction": "",
                "source": str(path),
                "meta_json": "{}",
            }
        )
    duplicate_source = tmp_path / "unique_0.png"
    for copy in range(3):
        path = tmp_path / f"copy_{copy}.png"
        path.write_bytes(duplicate_source.read_bytes())
        rows.append(
            {
                "image": str(path),
                "class_key": "class_a",
                "label_json": "{}",
                "instruction": "",
                "source": str(path),
                "meta_json": "{}",
            }
        )
    return rows


def test_file_hash_is_stable(tmp_path: Path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"same bytes")
    assert _file_hash(path) == _file_hash(path)


def test_dedupe_keeps_duplicate_groups_in_one_split(tmp_path: Path):
    rows = _make_rows(tmp_path)
    assign_splits_dedup(rows, seed=7)

    assert all(row["split"] in {"train", "val", "test"} for row in rows)

    by_hash: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_hash[_file_hash(row["image"])].add(row["split"])

    # nicio imagine (hash) nu apare în două split-uri
    assert all(len(splits) == 1 for splits in by_hash.values())


def test_dedupe_duplicate_copies_follow_the_original(tmp_path: Path):
    rows = _make_rows(tmp_path)
    assign_splits_dedup(rows, seed=7)

    original = rows[0]
    copies = [row for row in rows if "copy_" in row["image"]]
    assert all(row["split"] == original["split"] for row in copies)
