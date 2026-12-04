"""Navigare pe pagina demo prin visual grounding: găsește link-ul după text și dă click."""
from core.types import CaptchaType, Grounder

DEMO_URL = "https://2captcha.com/demo/"

# Tipurile cerute în Tabelul 1 și textul link-ului pe care îl caută grounding-ul.
TARGETS: dict[CaptchaType, str] = {
    CaptchaType.NORMAL: "Normal Captcha",
    CaptchaType.CLICK: "Click captcha",
    CaptchaType.ROTATE: "Rotate captcha",
    CaptchaType.TEXT: "Text Captcha",
    CaptchaType.TURNSTILE: "Cloudflare Turnstile",
    CaptchaType.RECAPTCHA_V2: "reCAPTCHA v2",
    CaptchaType.RECAPTCHA_V3: "reCAPTCHA v3",
    CaptchaType.MTCAPTCHA: "MTCaptcha",
}


def open_link(browser, grounder: Grounder, label: str, max_scrolls: int = 4) -> bool:
    """Caută vizual link-ul `label`; dacă nu e pe ecran, face scroll. True dacă a navigat."""
    for _ in range(max_scrolls + 1):
        boxes = grounder.locate(browser.screenshot(), label)
        if boxes:
            before = browser.url
            browser.click(*boxes[0].center)
            browser.page.wait_for_load_state("domcontentloaded")
            browser.wait(1.5)
            return browser.url != before
        browser.scroll(600)
    return False
