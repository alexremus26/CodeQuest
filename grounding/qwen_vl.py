"""Visual grounding cu Qwen2.5-VL-3B (4-bit, MLX), rulat local.

Primește un screenshot + o descriere text și întoarce bbox-urile elementului.
DEBUG=1 → salvează fiecare apel, cu box-ul desenat, în runs/debug/.
"""
import json
import os
import re
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

from core.types import BBox

MODEL_PATH = "weights/qwen2.5-vl-3b-4bit"
# Imaginea trimisă are laturile multiplu de 28 (patch-ul Qwen) → modelul nu mai redimensionează
# intern, deci coordonatele pe care le dă sunt exact în imaginea noastră.
# Buget de pixeli: 1176×840 (testat: 9/9 corecte; 896×644 → doar 6/9).
# Crop-urile mici sunt MĂRITE până la buget → efect de zoom.
MAX_PIXELS = 1176 * 840
PROMPT = 'Locate the element whose text is exactly "{query}" and output its bbox coordinates in JSON format.'
REGION_PROMPT = "Locate the {query} and output its bbox coordinates in JSON format."


def _fit(w: int, h: int) -> tuple[int, int]:
    """Dimensiune multiplu de 28, cu aceleași proporții, cât mai aproape de MAX_PIXELS."""
    s = (MAX_PIXELS / (w * h)) ** 0.5
    return max(28, round(w * s / 28) * 28), max(28, round(h * s / 28) * 28)

_BOX_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")


class QwenGrounder:
    def __init__(self, model_path: str = MODEL_PATH, debug: bool | None = None):
        from mlx_vlm import load  # import lent → doar când chiar folosim Qwen

        self.model, self.processor = load(model_path)
        self.debug = os.getenv("DEBUG") == "1" if debug is None else debug
        self.debug_dir = Path("runs/debug")
        self._n = 0
        self._tmp = Path(tempfile.mkdtemp()) / "in.png"

    def ask(self, img: Image.Image, text: str, max_tokens: int = 128) -> str:
        """Întrebare liberă despre imagine (ex. citirea unei instrucțiuni). Întoarce textul brut."""
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        img.convert("RGB").resize(_fit(*img.size)).save(self._tmp)
        prompt = apply_chat_template(self.processor, self.model.config, text, num_images=1)
        out = generate(self.model, self.processor, prompt, [str(self._tmp)],
                       max_tokens=max_tokens, temperature=0.0, verbose=False)
        return getattr(out, "text", out).strip()

    def locate(self, img: Image.Image, query: str, prompt: str = PROMPT) -> list[BBox]:
        t0 = time.time()
        raw = self.ask(img, prompt.format(query=query))
        in_w, in_h = _fit(*img.size)
        sx, sy = img.width / in_w, img.height / in_h
        boxes = []
        for m in _BOX_RE.finditer(raw):
            x1, y1, x2, y2 = (float(v) for v in m.groups())
            box = BBox(
                max(0, x1 * sx), max(0, y1 * sy),
                min(img.width, x2 * sx), min(img.height, y2 * sy),
            )
            if box.width > 0 and box.height > 0:
                boxes.append(box)
        if self.debug:
            self._save_debug(img, query, boxes, time.time() - t0, raw)
        return boxes

    def locate_region(self, img: Image.Image, description: str) -> list[BBox]:
        """Găsește o ZONĂ descrisă liber (ex. "sidebar navigation menu"), nu un text exact."""
        return self.locate(img, description, prompt=REGION_PROMPT)

    def _save_debug(self, img, query, boxes, dt, raw):
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        self._n += 1
        vis = img.convert("RGB").copy()
        d = ImageDraw.Draw(vis)
        for b in boxes:
            d.rectangle(b.as_tuple(), outline="red", width=3)
            cx, cy = b.center
            d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill="red")
        d.text((10, 10), f"{query!r}  {dt:.1f}s  {len(boxes)} box(es)", fill="red")
        slug = re.sub(r"[^A-Za-z0-9]+", "-", query)[:40]
        vis.save(self.debug_dir / f"{self._n:04d}_{slug}.png")
        with (self.debug_dir / "calls.jsonl").open("a") as f:
            f.write(json.dumps({"n": self._n, "query": query, "dt": round(dt, 2),
                                "boxes": [b.as_tuple() for b in boxes], "raw": raw}) + "\n")
