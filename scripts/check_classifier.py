"""Smoke test: check that the classifier weights load and predict.

Run from the repo root:

    python scripts/check_classifier.py
    python scripts/check_classifier.py --image poza.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this file directly: python scripts/check_classifier.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image

from perception.classifier import CaptchaClassifier


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check the classifier.")
    parser.add_argument("--weights", default="weights/classifier.pt")
    parser.add_argument("--class-map", default="weights/class_map.json")
    parser.add_argument("--image", default=None, help="opțional: o poză reală")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    if not Path(args.weights).exists():
        raise SystemExit(
            f"Lipsește {args.weights}. Extrage outputs.tar.gz în rădăcina repo-ului."
        )

    classifier = CaptchaClassifier(
        args.weights, args.class_map, device=args.device
    )

    if args.image:
        with Image.open(args.image) as image:
            result = classifier.predict(image)
    else:
        result = classifier.predict(Image.new("RGB", (320, 80), "white"))

    print("OK")
    print(f"  class_key:    {result['class_key']}")
    print(f"  confidence:   {result['confidence']:.4f}")
    print(f"  captcha_type: {result['captcha_type'].value}")


if __name__ == "__main__":
    main()
