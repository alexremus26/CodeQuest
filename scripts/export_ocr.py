"""Export the trained CRNN OCR model to TorchScript and ONNX.

Both files are self-contained model graphs; preprocessing and CTC decoding
stay in ``perception.crnn_ocr`` (prepare_image / image_to_tensor /
greedy_decode).

Usage (from the repo root)::

    python -m scripts.export_ocr
    python -m scripts.export_ocr --weights weights/ocr.pt --out-dir weights

Outputs::

    weights/ocr_ts.pt            TorchScript traced model
    weights/ocr.onnx             ONNX graph (dynamic batch dimension)
    weights/ocr_export_meta.json charset, input/output names, check diffs

The script checks that TorchScript and ONNX produce the same log-probabilities
as the eager PyTorch model (max abs diff is written to the metadata).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from perception.ocr import CRNN, IMG_HEIGHT, IMG_WIDTH


def load_model(weights: str | Path) -> tuple[CRNN, dict]:
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = CRNN(
        len(checkpoint["chars"]) + 1,
        hidden_size=checkpoint.get("hidden_size", 256),
        lstm_layers=checkpoint.get("lstm_layers", 2),
        aux_length=checkpoint.get("aux_length"),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def export_torchscript(
    model: CRNN, dummy: torch.Tensor, out_path: Path
) -> float:
    with torch.no_grad():
        eager = model(dummy)
        traced = torch.jit.trace(model, dummy, strict=False)
        traced.save(str(out_path))
        reference = traced(dummy)
    return float((eager - reference).abs().max())


def export_onnx(model: CRNN, dummy: torch.Tensor, out_path: Path) -> float:
    export_kwargs = {
        "input_names": ["images"],
        "output_names": ["log_probs"],
        "dynamic_axes": {"images": {0: "batch"}, "log_probs": {1: "batch"}},
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:  # older/newer torch without the ``dynamo`` switch
        torch.onnx.export(model, dummy, str(out_path), **export_kwargs)

    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        eager = model(dummy).numpy()
    onnx_out = session.run(None, {"images": dummy.numpy()})[0]
    return float(np.abs(eager - onnx_out).max())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the OCR model.")
    parser.add_argument("--weights", default="weights/ocr.pt")
    parser.add_argument("--out-dir", default="weights")
    args = parser.parse_args(argv)

    weights = Path(args.weights)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint = load_model(weights)
    img_height = int(checkpoint.get("img_height", IMG_HEIGHT))
    img_width = int(checkpoint.get("img_width", IMG_WIDTH))
    dummy = torch.randn(2, 1, img_height, img_width)

    ts_path = out_dir / "ocr_ts.pt"
    onnx_path = out_dir / "ocr.onnx"
    ts_diff = export_torchscript(model, dummy, ts_path)
    onnx_diff = export_onnx(model, dummy, onnx_path)

    meta = {
        "source_weights": str(weights),
        "torchscript": str(ts_path),
        "onnx": str(onnx_path),
        "chars": checkpoint["chars"],
        "img_height": img_height,
        "img_width": img_width,
        "input_name": "images",
        "output_name": "log_probs",
        "input_shape": ["batch", 1, img_height, img_width],
        "dynamic_batch": True,
        "torchscript_max_abs_diff": ts_diff,
        "onnx_max_abs_diff": onnx_diff,
    }
    meta_path = out_dir / "ocr_export_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"TorchScript -> {ts_path}  (max |diff| vs eager: {ts_diff:.2e})")
    print(f"ONNX        -> {onnx_path}  (max |diff| vs eager: {onnx_diff:.2e})")
    print(f"Metadata    -> {meta_path}")


if __name__ == "__main__":
    main()
