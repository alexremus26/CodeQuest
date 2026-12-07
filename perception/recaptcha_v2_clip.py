"""Clasificare zero-shot a tile-urilor reCAPTCHA cu CLIP (open-weights, local, pe MPS/CPU).

Pentru fiecare tile: softmax peste promptul țintei + prompturi pentru celelalte clase
reCAPTCHA și pentru „fundal” (drum, copaci, clădire...). Tile-ul e pozitiv dacă
probabilitatea țintei trece de un prag.
"""
from functools import lru_cache

import torch
from PIL import Image

MODEL = "openai/clip-vit-large-patch14"

# clasele care apar în challenge-urile reCAPTCHA (canonic, singular)
CLASSES = {
    "bus": ["bus"], "car": ["car", "cars", "vehicle", "vehicles"], "taxi": ["taxi", "taxis"], "bicycle": ["bicycle", "bicycles", "bike"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "scooter"], "fire hydrant": ["fire hydrant", "hydrant"],
    "traffic light": ["traffic light", "traffic lights"], "crosswalk": ["crosswalk", "crosswalks", "zebra crossing"],
    "stairs": ["stair", "stairs"], "bridge": ["bridge", "bridges"], "boat": ["boat", "boats"],
    "tractor": ["tractor", "tractors"], "chimney": ["chimney", "chimneys"], "palm tree": ["palm tree", "palm trees"],
    "mountain": ["mountain", "mountains or hills", "hill"], "parking meter": ["parking meter", "parking meters"],
    # neal.fun „I'm Not a Robot”
    "vegetable": ["vegetable", "vegetables"], "stop sign": ["stop sign", "stop signs"],
}
BACKGROUND = ["an empty road", "trees and vegetation", "a building", "the sky", "grass", "a sidewalk",
              "a parking lot", "a street",
              # pentru nivelul „Vegetable”: fructele și non-mâncarea trebuie să piardă
              "a fruit", "a banana", "grapes", "an apple", "a toy", "a cartoon character"]
# prompturi mai descriptive pentru unele clase (CLIP le leagă mai bine de imagine)
PROMPT = {
    "crosswalk": "a pedestrian crosswalk with white zebra stripes painted on the road",
    "fire hydrant": "a fire hydrant on the sidewalk",
    "stairs": "outdoor stairs with steps",
    "mountain": "mountains or hills in the distance",
    "taxi": "a yellow taxi cab",
    "vegetable": "a vegetable such as a carrot, onion, corn, eggplant or pepper",
}


def canonical(target: str) -> str | None:
    """Mapează textul din antet („a fire hydrant”, „crosswalks”) la o clasă cunoscută."""
    t = target.lower().strip().strip(".")
    for pre in ("a ", "an ", "the "):
        if t.startswith(pre):
            t = t[len(pre):]
    for c, names in sorted(CLASSES.items(), key=lambda kv: -max(len(n) for n in kv[1])):
        if any(n == t for n in names):
            return c
    for c, names in CLASSES.items():
        if any(n in t for n in names):
            return c
    return None


@lru_cache(maxsize=1)
def _load():
    from transformers import CLIPModel, CLIPProcessor

    import os

    dev = os.getenv("RV2_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    return model, CLIPProcessor.from_pretrained(MODEL), dev


@lru_cache(maxsize=32)
def _text_feats(target: str):
    model, proc, dev = _load()
    # pentru mașini/autobuze „stradă”/„parcare” sunt aproape sinonime cu ținta → le scoatem
    bg = [b for b in BACKGROUND if not (target in ("car", "bus") and b in ("a street", "a parking lot"))]
    names = [target] + [c for c in CLASSES if c != target] + bg
    prompts = [f"a photo of {PROMPT.get(n, n if n in BACKGROUND else 'a ' + n)}" for n in names]
    with torch.no_grad():
        t = proc(text=prompts, return_tensors="pt", padding=True).to(dev)
        f = model.get_text_features(**t)
        f = getattr(f, "pooler_output", f)
    return f / f.norm(dim=-1, keepdim=True)


def probs(tiles: list[Image.Image], target: str) -> list[float]:
    """Probabilitatea ca fiecare tile să conțină `target` (clasă canonică): maximul dintre
    tile-ul brut și tile-ul cu filtru median 3×3. Google adaugă zgomot granulat peste unele poze;
    medianul îl scoate (ex. mașini: 0.16 → 0.71), fără să strice pozele curate."""
    from PIL import ImageFilter

    raw = _probs(tiles, target)
    med = _probs([t.filter(ImageFilter.MedianFilter(3)) for t in tiles], target)
    return [max(a, b) for a, b in zip(raw, med)]


def _probs(tiles: list[Image.Image], target: str) -> list[float]:
    model, proc, dev = _load()
    tf = _text_feats(target)
    with torch.no_grad():
        x = proc(images=[t.convert("RGB") for t in tiles], return_tensors="pt").to(dev)
        f = model.get_image_features(**x)
        f = getattr(f, "pooler_output", f)
        f = f / f.norm(dim=-1, keepdim=True)
        logits = 100.0 * f @ tf.T
        p = logits.softmax(dim=-1)[:, 0]
    return p.cpu().tolist()
