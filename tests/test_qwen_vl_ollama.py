"""Teste pentru backend-ul Ollama al grounder-ului Qwen (grounding/qwen_vl.py).

Fără rețea, fără MLX: `urllib.request.urlopen` este întotdeauna înlocuit.
"""

from __future__ import annotations

import base64
import importlib
import io
import json
import sys
import urllib.error
import urllib.request

import pytest
from PIL import Image

import grounding.qwen_vl as qwen_vl
from core.types import BBox


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _image(w: int = 320, h: int = 200) -> Image.Image:
    return Image.new("RGB", (w, h), "white")


class FakeResponse:
    """Răspuns HTTP minimal: merge și cu `with`, și cu `.read()`."""

    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc) -> bool:
        return False


def _request_body(request) -> dict:
    """Extrage payload-ul JSON din Request (sau din kwargs, pentru apeluri simple)."""
    data = getattr(request, "data", None)
    assert data, "urlopen a fost apelat fără body JSON"
    return json.loads(data)


def _request_url(request) -> str:
    return getattr(request, "full_url", request)


class FakeOllama:
    """Înlocuiește urlopen și ține minte ultimul payload trimis."""

    def __init__(self, payload: dict):
        self.response_payload = payload
        self.calls: list[dict] = []
        self.urls: list[str] = []

    def __call__(self, request, *args, **kwargs):
        self.calls.append(_request_body(request))
        self.urls.append(_request_url(request))
        return FakeResponse(self.response_payload)

    @property
    def last(self) -> dict:
        assert self.calls, "nu a fost trimis niciun request"
        return self.calls[-1]


@pytest.fixture
def fake_ollama(monkeypatch):
    """Patch pe urlopen; acoperă și cazul `from urllib.request import urlopen`."""
    fake = FakeOllama({"response": "ok"})

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    # Implementarea are voie să fi legat numele direct în modul.
    if hasattr(qwen_vl, "urlopen"):
        monkeypatch.setattr(qwen_vl, "urlopen", fake)

    # Izolăm constructorul de environment-ul dezvoltatorului.
    monkeypatch.delenv("VLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)
    monkeypatch.delenv("DEBUG", raising=False)
    return fake


def _sent_model(fake: FakeOllama, grounder) -> str:
    """Modelul ajunge efectiv în request (nu depindem de un atribut intern)."""
    grounder.ask(_image(), "ce model folosești?")
    return fake.last["model"]


# --------------------------------------------------------------------------- #
# 1. Fără MLX
# --------------------------------------------------------------------------- #

def test_module_does_not_import_mlx(monkeypatch):
    for name in [n for n in sys.modules if n == "mlx" or n.startswith("mlx")]:
        monkeypatch.delitem(sys.modules, name, raising=False)

    importlib.reload(qwen_vl)

    mlx_modules = [n for n in sys.modules if n == "mlx" or n.startswith("mlx")]
    assert mlx_modules == [], f"modulul importă MLX: {mlx_modules}"
    assert not hasattr(qwen_vl, "mlx")


# --------------------------------------------------------------------------- #
# 2-3. ask()
# --------------------------------------------------------------------------- #

def test_ask_posts_expected_payload(fake_ollama):
    fake_ollama.response_payload = {"response": "  salut  "}
    grounder = qwen_vl.QwenGrounder()

    out = grounder.ask(_image(64, 48), "descrie imaginea")

    assert out == "salut"
    payload = fake_ollama.last
    assert payload["model"] == "qwen2.5vl:3b"
    assert payload["prompt"] == "descrie imaginea"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0

    images = payload["images"]
    assert isinstance(images, list) and len(images) == 1
    raw = base64.b64decode(images[0])
    with Image.open(io.BytesIO(raw)) as decoded:
        assert decoded.format == "PNG"

    assert fake_ollama.urls[-1].rstrip("/").endswith("/api/generate")


def test_ask_respects_max_tokens(fake_ollama):
    grounder = qwen_vl.QwenGrounder()

    grounder.ask(_image(), "întrebare", max_tokens=7)

    assert fake_ollama.last["options"]["num_predict"] == 7


# --------------------------------------------------------------------------- #
# 4-5. locate()
# --------------------------------------------------------------------------- #

def test_locate_parses_and_scales_boxes(fake_ollama):
    fake_ollama.response_payload = {
        "response": "boxes: [[10, 20, 110, 220], [300, 40, 400, 140]]"
    }
    img = _image(900, 600)  # nu e dimensiunea „fit”, deci scalarea contează
    grounder = qwen_vl.QwenGrounder()

    boxes = grounder.locate(img, "butonul de login")

    fit_w, fit_h = qwen_vl._fit(*img.size)
    sx, sy = img.width / fit_w, img.height / fit_h
    expected = [
        BBox(10 * sx, 20 * sy, 110 * sx, 220 * sy),
        BBox(300 * sx, 40 * sy, 400 * sx, 140 * sy),
    ]

    assert len(boxes) == 2
    for got, want in zip(boxes, expected):
        assert got.x1 == pytest.approx(want.x1)
        assert got.y1 == pytest.approx(want.y1)
        assert got.x2 == pytest.approx(want.x2)
        assert got.y2 == pytest.approx(want.y2)

    # Scalarea nu e identitate pentru această imagine.
    assert sx != 1.0 and sy != 1.0


def test_locate_returns_empty_when_no_boxes(fake_ollama):
    fake_ollama.response_payload = {"response": "Nu văd niciun astfel de element."}
    grounder = qwen_vl.QwenGrounder()

    assert grounder.locate(_image(), "inexistent") == []


@pytest.mark.parametrize(
    "size", [(900, 80), (1176, 40), (128, 800), (64, 64), (320, 200), (1920, 1080)]
)
def test_fit_stays_within_ollama_smart_resize_budget(size):
    """Altfel Ollama redimensionează din nou și bbox-urile sunt scalate greșit."""
    w, h = qwen_vl._fit(*size)

    assert w % qwen_vl.FACTOR == 0 and h % qwen_vl.FACTOR == 0
    assert w >= qwen_vl.FACTOR and h >= qwen_vl.FACTOR
    assert w * h <= qwen_vl.OLLAMA_MAX_PIXELS
    assert w * h <= qwen_vl.MAX_PIXELS
    assert max(w, h) / min(w, h) <= qwen_vl.MAX_ASPECT


def test_fit_output_ratio_stays_valid_for_all_extreme_inputs():
    # Input valid (≤200:1), dar forțarea laturii mici la 28 poate ridica raportul.
    for ratio in range(1, qwen_vl.MAX_ASPECT + 1):
        w, h = qwen_vl._fit(ratio, 1)
        assert w % qwen_vl.FACTOR == 0 and h % qwen_vl.FACTOR == 0
        assert w * h <= qwen_vl.MAX_PIXELS
        assert max(w, h) / min(w, h) <= qwen_vl.MAX_ASPECT


def test_fit_rejects_aspect_ratio_ollama_cannot_process():
    # Ollama/Qwen panic la > 200:1; dăm un mesaj clar în loc de HTTP 500.
    with pytest.raises(ValueError, match="200:1"):
        qwen_vl._fit(5000, 10)


# --------------------------------------------------------------------------- #
# 6. Erori de conexiune
# --------------------------------------------------------------------------- #

def _raise_http_error(request, *args, **kwargs):
    raise urllib.error.HTTPError(
        request.full_url, 404, "Not Found", {},
        io.BytesIO(b'{"error":"model \\"qwen2.5vl:3b\\" not found"}'),
    )


def test_http_error_is_wrapped(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _raise_http_error)
    monkeypatch.delenv("VLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)
    monkeypatch.delenv("DEBUG", raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        qwen_vl.QwenGrounder().ask(_image(), "test")

    msg = str(excinfo.value)
    assert "HTTP 404" in msg
    assert "ollama pull qwen2.5vl:3b" in msg


def test_error_body_is_wrapped(fake_ollama):
    fake_ollama.response_payload = {"error": "model not found"}

    with pytest.raises(RuntimeError, match="model not found"):
        qwen_vl.QwenGrounder().ask(_image(), "test")


def test_unexpected_json_shape_is_wrapped(fake_ollama):
    fake_ollama.response_payload = []

    with pytest.raises(RuntimeError, match="obiect JSON"):
        qwen_vl.QwenGrounder().ask(_image(), "test")


def test_missing_response_field_is_wrapped(fake_ollama):
    fake_ollama.response_payload = {"done": True}

    with pytest.raises(RuntimeError, match="response"):
        qwen_vl.QwenGrounder().ask(_image(), "test")


def test_host_without_scheme_is_normalized(fake_ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1234/")
    grounder = qwen_vl.QwenGrounder()

    grounder.ask(_image(), "test")

    assert fake_ollama.urls[-1] == "http://127.0.0.1:1234/api/generate"


def test_blank_env_values_fall_back_to_defaults(fake_ollama, monkeypatch):
    monkeypatch.setenv("VLM_MODEL", "   ")
    monkeypatch.setenv("OLLAMA_HOST", "   ")
    grounder = qwen_vl.QwenGrounder()

    grounder.ask(_image(), "test")

    assert fake_ollama.last["model"] == "qwen2.5vl:3b"
    assert fake_ollama.urls[-1] == "http://localhost:11434/api/generate"


def test_invalid_timeout_is_a_config_error(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT", "not-a-number")

    with pytest.raises(ValueError, match="OLLAMA_TIMEOUT"):
        qwen_vl.QwenGrounder()


def test_connection_error_mentions_pull_and_host(monkeypatch):
    def boom(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    if hasattr(qwen_vl, "urlopen"):
        monkeypatch.setattr(qwen_vl, "urlopen", boom)
    monkeypatch.delenv("VLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)

    grounder = qwen_vl.QwenGrounder()
    with pytest.raises(RuntimeError) as excinfo:
        grounder.ask(_image(), "test")

    msg = str(excinfo.value)
    assert "ollama pull qwen2.5vl:3b" in msg
    assert "qwen2.5vl:3b" in msg
    assert "http://localhost:11434" in msg


# --------------------------------------------------------------------------- #
# 7. Maparea modelului
# --------------------------------------------------------------------------- #

def test_legacy_path_maps_to_default_tag(fake_ollama):
    grounder = qwen_vl.QwenGrounder(model_path="weights/qwen2.5-vl-3b-4bit")

    assert _sent_model(fake_ollama, grounder) == "qwen2.5vl:3b"


def test_explicit_ollama_tag_is_honored(fake_ollama):
    grounder = qwen_vl.QwenGrounder(model_path="qwen2.5vl:7b")

    assert _sent_model(fake_ollama, grounder) == "qwen2.5vl:7b"


def test_namespaced_ollama_model_is_honored(fake_ollama):
    grounder = qwen_vl.QwenGrounder(model_path="team/qwen2.5vl:3b")

    assert _sent_model(fake_ollama, grounder) == "team/qwen2.5vl:3b"


def test_vlm_model_env_is_used_by_default(fake_ollama, monkeypatch):
    monkeypatch.setenv("VLM_MODEL", "qwen2.5vl:7b")
    grounder = qwen_vl.QwenGrounder()

    assert _sent_model(fake_ollama, grounder) == "qwen2.5vl:7b"
