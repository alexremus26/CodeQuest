"""Navigare prin visual grounding, în doi pași (coarse-to-fine):

  1. Qwen găsește ZONA de navigare (meniul lateral) pe tot screenshot-ul.
  2. Decupăm zona, o mărim și căutăm link-ul exact doar acolo.

De ce: pe tot ecranul, modelul de 3B încurcă etichete similare
("reCAPTCHA v3" vs "reCAPTCHA v3 Enterprise") → ~3/4 corecte.
Cu zoom pe meniu → 8/8 corecte.
"""
from core.types import BBox, CaptchaType, Grounder

DEMO_URL = "https://2captcha.com/demo/"
MENU_REGION = "sidebar navigation menu"

# Tipurile cerute în Tabelul 1 și textul link-ului pe care îl caută grounding-ul.
# Ordinea = de la cel mai sigur la cel mai riscant: reCAPTCHA v2 ultimul (Google cere multe grile,
# minute întregi) ca să nu blocheze restul.
TARGETS: dict[CaptchaType, str] = {
    CaptchaType.RECAPTCHA_V3: "reCAPTCHA v3",
    CaptchaType.NORMAL: "Normal Captcha",
    CaptchaType.TEXT: "Text Captcha",
    CaptchaType.TURNSTILE: "Cloudflare Turnstile",
    CaptchaType.ROTATE: "Rotate captcha",
    CaptchaType.CLICK: "Click captcha",
    CaptchaType.MTCAPTCHA: "MTCaptcha",
    CaptchaType.RECAPTCHA_V2: "reCAPTCHA v2",
}

_region_cache: dict[str, BBox] = {}  # url → zona meniului (nu se mută între vizite)


def _find_region(browser, grounder, img) -> BBox | None:
    if not hasattr(grounder, "locate_region"):
        return None
    if browser.url not in _region_cache:
        boxes = grounder.locate_region(img, MENU_REGION)
        if not boxes:
            return None
        _region_cache[browser.url] = boxes[0]
    return _region_cache[browser.url]


def locate_link(browser, grounder: Grounder, label: str) -> BBox | None:
    img = browser.screenshot()
    region = _find_region(browser, grounder, img)
    if region is not None:
        # pad generos pe orizontală: Qwen tinde să încadreze meniul prea îngust
        x0, y0 = max(0, region.x1 - 15), max(0, region.y1 - 15)
        x1, y1 = min(img.width, region.x2 + 60), min(img.height, region.y2 + 15)
        boxes = grounder.locate(img.crop((x0, y0, x1, y1)), label)
        if boxes:
            b = boxes[0]
            return BBox(b.x1 + x0, b.y1 + y0, b.x2 + x0, b.y2 + y0)
    boxes = grounder.locate(img, label)  # fallback: tot ecranul
    return boxes[0] if boxes else None


def open_link(browser, grounder: Grounder, label: str, max_scrolls: int = 2) -> bool:
    """Găsește vizual link-ul `label` și îl deschide. True dacă s-a schimbat pagina."""
    for _ in range(max_scrolls + 1):
        box = locate_link(browser, grounder, label)
        if box is None:
            browser.scroll(600)
            _region_cache.pop(browser.url, None)  # după scroll meniul nu mai e în același loc
            continue
        before = browser.url
        browser.click(*box.center)
        try:  # unele pagini se încarcă greu: așteptăm efectiv schimbarea URL-ului
            browser.page.wait_for_url(lambda u: u != before, timeout=10_000)
        except Exception:
            return False  # link găsit dar click-ul nu a navigat → nu mai ghicim
        browser.page.wait_for_load_state("domcontentloaded")
        browser.wait(1.5)
        return True
    return False
