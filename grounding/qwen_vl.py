"""Visual grounding cu Qwen2.5-VL-3B prin Ollama, rulat local.

Primește un screenshot + o descriere text și întoarce bbox-urile elementului.
Backend-ul e Ollama (HTTP, `POST /api/generate`), deci merge pe orice platformă —
nu mai depinde de MLX / Apple Silicon. Necesită `ollama serve` pornit și modelul
tras local (`ollama pull qwen2.5vl:3b`).
DEBUG=1 → salvează fiecare apel, cu box-ul desenat, în runs/debug/.
"""
import base64
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

from core.types import BBox

MODEL_PATH = "qwen2.5vl:3b"
LEGACY_MODEL_PATH = "weights/qwen2.5-vl-3b-4bit"
FACTOR = 28  # patch-ul Qwen
# Bugetul nostru de pixeli: 1176×840 (testat: 9/9 corecte; 896×644 → doar 6/9).
# Crop-urile mici sunt MĂRITE până la buget → efect de zoom.
MAX_PIXELS = 1176 * 840
# Ollama (model/qwen2vl/imageproc.go) face smartResize(factor=28),
# cu max_pixels = 14*14*4*1280. Dacă imaginea trimisă e deja multiplu de 28 și
# sub această limită, smartResize e identitate → coordonatele rămân în același cadru.
OLLAMA_MAX_PIXELS = 14 * 14 * 4 * 1280
MAX_ASPECT = 200  # limita din smartResize-ul Ollama/Qwen
PROMPT = 'Locate the element whose text is exactly "{query}" and output its bbox coordinates in JSON format.'
REGION_PROMPT = "Locate the {query} and output its bbox coordinates in JSON format."


def _fit(w: int, h: int) -> tuple[int, int]:
    """Dimensiune multiplu de 28, cât mai aproape de MAX_PIXELS, garantat ≤ bugetul Ollama.

    Replică ramura de limitare din smartResize-ul Ollama/Qwen: altfel rotunjirea
    independentă a laturilor poate depăși limita (ex. 900×80 → 3332×308 = 1.026.256 px),
    Ollama ar redimensiona din nou, iar bbox-urile ar fi scalate greșit.
    """
    if w <= 0 or h <= 0:
        raise ValueError(f"imagine invalidă: {w}×{h}")
    if max(w, h) / min(w, h) > MAX_ASPECT:
        raise ValueError(
            f"raport de aspect {max(w, h) / min(w, h):.0f}:1 > {MAX_ASPECT}:1 — "
            "Ollama/Qwen nu poate procesa o asemenea imagine"
        )
    s = (MAX_PIXELS / (w * h)) ** 0.5
    w_bar = max(FACTOR, round(w * s / FACTOR) * FACTOR)
    h_bar = max(FACTOR, round(h * s / FACTOR) * FACTOR)
    if w_bar * h_bar > MAX_PIXELS:
        beta = math.sqrt(w * h / MAX_PIXELS)
        w_bar = max(FACTOR, int(w / beta / FACTOR) * FACTOR)
        h_bar = max(FACTOR, int(h / beta / FACTOR) * FACTOR)
    # Forțarea laturii mici la 28 poate ridica raportul peste 200:1 chiar dacă
    # intrarea era validă; Ollama verifică raportul imaginii primite.
    if w_bar > h_bar * MAX_ASPECT:
        w_bar = max(FACTOR, int(h_bar * MAX_ASPECT / FACTOR) * FACTOR)
    elif h_bar > w_bar * MAX_ASPECT:
        h_bar = max(FACTOR, int(w_bar * MAX_ASPECT / FACTOR) * FACTOR)
    return w_bar, h_bar

_BOX_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")


class QwenGrounder:
    def __init__(self, model_path: str | None = None, debug: bool | None = None):
        self.model = self._resolve_model(model_path)
        host = (os.getenv("OLLAMA_HOST") or "").strip().rstrip("/")
        host = host or "http://localhost:11434"
        self.host = host if "://" in host else f"http://{host}"
        raw_timeout = os.getenv("OLLAMA_TIMEOUT", "120")
        try:
            self.timeout = float(raw_timeout)
        except ValueError:
            self.timeout = 0.0
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError(
                f"OLLAMA_TIMEOUT invalid: {raw_timeout!r}; aștept un număr de secunde > 0"
            )
        self.debug = os.getenv("DEBUG") == "1" if debug is None else debug
        self.debug_dir = Path("runs/debug")
        self._n = 0

    @staticmethod
    def _resolve_model(model_path: str | None) -> str:
        """Fără argument / path-ul MLX vechi → VLM_MODEL sau tag-ul implicit.

        Numele Ollama explicite (inclusiv namespace, ex. `team/qwen2.5vl:3b`) se păstrează.
        """
        default = (os.getenv("VLM_MODEL") or "").strip() or MODEL_PATH
        if model_path is None or not str(model_path).strip():
            return default
        value = str(model_path).strip()
        legacy = value.replace("\\", "/").rstrip("/")
        if legacy == LEGACY_MODEL_PATH or Path(value).is_dir():
            return default
        return value

    def _hint(self, connection: bool = False) -> str:
        """Sufix comun pentru erori: model, host și comenzile de remediere."""
        parts = [f"model={self.model!r}", f"host={self.host!r}",
                 f"încearcă `ollama pull {self.model}`"]
        if connection:
            parts.append("și asigură-te că rulează `ollama serve`")
        return ", ".join(parts)

    def ask(self, img: Image.Image, text: str, max_tokens: int = 128) -> str:
        """Întrebare liberă despre imagine (ex. citirea unei instrucțiuni). Întoarce textul brut."""
        fitted = img.convert("RGB").resize(_fit(*img.size))
        buf = io.BytesIO()
        fitted.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "model": self.model,
            "prompt": text,
            "images": [b64],
            "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(
                f"Ollama a răspuns cu HTTP {e.code}: {detail} ({self._hint()})"
            ) from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise RuntimeError(
                f"Nu pot contacta Ollama la {self.host}: {e} ({self._hint(connection=True)})"
            ) from e
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as e:
            raise RuntimeError(
                f"Răspuns Ollama nu e UTF-8: {body[:200]!r} ({self._hint()})"
            ) from e
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Răspuns invalid de la Ollama: {text[:200]!r} ({self._hint()})"
            ) from e
        if not isinstance(data, dict):
            raise RuntimeError(
                f"Răspuns Ollama neașteptat (nu e obiect JSON): {text[:200]!r} ({self._hint()})"
            )
        if data.get("error"):
            raise RuntimeError(f"Ollama: {data['error']} ({self._hint()})")
        response = data.get("response")
        if not isinstance(response, str):
            raise RuntimeError(
                f"Răspuns Ollama fără câmpul 'response': {text[:200]!r} ({self._hint()})"
            )
        return response.strip()

    def locate(self, img: Image.Image, query: str, prompt: str = PROMPT) -> list[BBox]:
        t0 = time.time()
        raw = self.ask(img, prompt.format(query=query))
        # _fit ne garantează multiplu de 28 + arie ≤ OLLAMA_MAX_PIXELS, deci smartResize-ul
        # din Ollama e identitate: modelul vede exact imaginea trimisă, iar bbox-urile
        # sunt în pixeli ai acelei imagini.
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
