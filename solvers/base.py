"""Helpere comune pentru toate solverele (doar prin grounding, fără DOM)."""
from core.types import BBox, Grounder


def find(browser, grounder: Grounder, label: str, max_scrolls: int = 2) -> BBox | None:
    """Caută vizual `label` pe ecran; face scroll dacă nu-l vede."""
    for i in range(max_scrolls + 1):
        boxes = grounder.locate(browser.screenshot(), label)
        if boxes:
            return boxes[0]
        if i < max_scrolls:
            browser.scroll(300)
    return None


def click_label(browser, grounder: Grounder, label: str) -> bool:
    """Găsește `label` (buton, link, câmp) și dă click pe centru. True dacă l-a găsit."""
    box = find(browser, grounder, label)
    if box is None:
        return False
    browser.click(*box.center)
    return True
