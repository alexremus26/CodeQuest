"""Detector universal: screenshot → Challenge (familie + țintă + zonă), pe orice site.

Combină: YOLO (widget 2captcha), clasificatorul (18+1 clase dataset), neal_layout (grilă),
grounder (citește instrucțiunea). Fără DOM. Mapează orice provocare la o familie din capabilities.Family.
"""
from __future__ import annotations

import re

from agent.capabilities import Challenge, Family
from core.types import BBox, Grounder

READ_INSTRUCTION = ("Read the main instruction or question of the CAPTCHA challenge on this page, "
                    "and any checkbox label. Output only that text.")

# cuvinte-cheie → familie (din instrucțiunea citită)
_GRID_RE = re.compile(r"select all .*?(?:squares|images) with (?:a |an |the )?(.+?)(?:\.|$)", re.I)
_TEXT_HINT = ("enter the text", "type the text", "text from the image", "characters")
_CHECK_HINT = ("not a robot", "verify you are human", "i am human")
_ROT_HINT = ("rotat", "reassemble", "upright", "arrange")
_ORDER_HINT = ("in order", "in this order", "click the", "select in")


def _classifier_family(crop) -> tuple[str, str | None, float]:
    """Clasificatorul dataset → (familie, țintă, conf). Mapare clasă-dataset → familie."""
    try:
        from perception.classifier import classify
        c = classify(crop)
    except Exception:
        return Family.UNKNOWN, None, 0.0
    key, conf = c["class_key"], c["confidence"]
    text = {"classic_character", "distorted_word", "arithmetic_character"}
    grid = {"grid_3x3_selection", "full_image_grid_selection"}
    rot = {"rotation_block", "jigsaw_swap_selection", "rotated_letter"}
    click = {"vowel_selection", "inverted_letter", "geometric_shape", "hollow_pattern",
             "color_discrimination", "brightness_discrimination", "arithmetic_selection", "sequential_letter"}
    if key in text: return Family.TEXT, None, conf
    if key in grid: return Family.IMAGE_GRID, None, conf
    if key in rot: return Family.ROTATE, None, conf
    if key in click: return Family.CLICK_ORDER, None, conf
    return Family.UNKNOWN, None, conf


def detect(browser, grounder: Grounder) -> Challenge:
    """Întoarce Challenge pentru pagina curentă. Strategie: instrucțiune (text) + indicii vizuale."""
    img = browser.screenshot()
    instr = ""
    if hasattr(grounder, "ask"):
        instr = grounder.ask(img.crop((0, 0, img.width, img.height // 2)), READ_INSTRUCTION, max_tokens=60)
    low = " ".join(instr.split()).lower()

    # 1) checkbox
    if any(h in low for h in _CHECK_HINT):
        return Challenge(Family.CHECKBOX, conf=0.8, extra={"instruction": instr})

    # 2) grilă de imagini („select all … with X”)
    m = _GRID_RE.search(low)
    if m or "select all" in low:
        from solvers.web_agent import neal_layout
        L = neal_layout(img)
        target = m.group(1).strip() if m else None
        region = L.grid if L else None
        return Challenge(Family.IMAGE_GRID, target=target, region=region,
                         submit_label="Verify", conf=0.8, extra={"n": L.n if L else None, "instruction": instr})

    # 3a) întrebare de răspuns (Text Captcha): o propoziție-întrebare, fără imagine de citit
    if "?" in low and "select" not in low and not any(h in low for h in _TEXT_HINT):
        return Challenge(Family.QUESTION, submit_label="Check", conf=0.7, extra={"instruction": instr})

    # 3) text distorsionat
    if any(h in low for h in _TEXT_HINT):
        return Challenge(Family.TEXT, submit_label="Submit", conf=0.7, extra={"instruction": instr})

    # 4) rotație
    if any(h in low for h in _ROT_HINT):
        return Challenge(Family.ROTATE, conf=0.7, extra={"instruction": instr})

    # 5) click în ordine
    if any(h in low for h in _ORDER_HINT):
        return Challenge(Family.CLICK_ORDER, conf=0.6, extra={"instruction": instr})

    # 6) fallback: YOLO (widget 2captcha) + clasificator pe zona centrală
    try:
        from perception.detector import YoloDetector
        import os
        if os.path.exists("weights/detector.pt"):
            dets = YoloDetector().detect(img)
            if dets and dets[0].conf >= 0.5:
                fam = {"normal": Family.TEXT, "mtcaptcha": Family.TEXT, "text": Family.TEXT,
                       "rotate": Family.ROTATE, "click": Family.CLICK_ORDER,
                       "recaptcha_v2": Family.CHECKBOX, "turnstile": Family.CHECKBOX,
                       "recaptcha_v3": Family.PASSIVE}.get(dets[0].type.value, Family.UNKNOWN)
                return Challenge(fam, region=dets[0].bbox, conf=dets[0].conf, extra={"yolo": dets[0].type.value})
    except Exception:
        pass

    # 7) clasificator pe zona centrală
    region = img.crop((img.width // 3, img.height // 4, 2 * img.width // 3, 3 * img.height // 4))
    fam, target, conf = _classifier_family(region)
    if conf < 0.6:  # clasificatorul ghicește din lipsă de altceva (ex. pagină index cu link-uri) → necunoscut
        fam = Family.UNKNOWN
    return Challenge(fam, target=target, conf=conf, extra={"instruction": instr})
