"""Grounder-e de test, până e gata grounding/qwen_vl.py (omul B).

DomGrounder citește poziția din DOM — DOAR pentru dezvoltare, ca să putem testa
navigarea reală. În versiunea finală se înlocuiește cu QwenGrounder (pe pixeli).
"""
from PIL.Image import Image

from core.types import BBox


class MockGrounder:
    def locate(self, img: Image, query: str) -> list[BBox]:
        w, h = img.size
        return [BBox(w / 2 - 20, h / 2 - 20, w / 2 + 20, h / 2 + 20)]


class DomGrounder:
    def __init__(self, page):
        self.page = page

    def locate(self, img: Image, query: str) -> list[BBox]:
        boxes = []
        for el in self.page.get_by_text(query, exact=True).all():
            b = el.bounding_box()
            if b and el.is_visible():
                boxes.append(BBox(b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]))
        return boxes
