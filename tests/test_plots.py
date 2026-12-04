"""Tests for staged OCR learning-curve plotting."""

from __future__ import annotations

from pathlib import Path

from training.plots import _parse_stage_log, plot_ocr_stages


def _write_log(path: Path, epochs: int) -> None:
    lines = []
    for epoch in range(1, epochs + 1):
        lines.append(
            f"epoch {epoch}/{epochs}  train loss 1.0000 em 0.5000  "
            f"val loss 2.0000 em 0.4000 cer 0.3000  (10s)"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_parse_stage_log_reads_epoch_metrics(tmp_path: Path) -> None:
    log = tmp_path / "stage.log"
    _write_log(log, 3)
    rows = _parse_stage_log(log)
    assert rows == [
        (1.0, 0.5, 2.0, 0.4, 0.3),
        (1.0, 0.5, 2.0, 0.4, 0.3),
        (1.0, 0.5, 2.0, 0.4, 0.3),
    ]


def test_plot_ocr_stages_writes_figure(tmp_path: Path) -> None:
    first = tmp_path / "stage-a.log"
    second = tmp_path / "stage-b.log"
    _write_log(first, 2)
    _write_log(second, 2)
    out = tmp_path / "stages.png"

    plot_ocr_stages([("stage-a", first), ("stage-b", second)], out)

    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_source_has_no_hardcoded_final_metrics() -> None:
    source = Path("training/plots.py").read_text(encoding="utf-8")
    for forbidden in ("97.37", "95.3", "Final:"):
        assert forbidden not in source
