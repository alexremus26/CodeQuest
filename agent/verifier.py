"""Verifică dacă CAPTCHA-ul a trecut, după mesajul afișat de pagină."""
SUCCESS = ("captcha is passed successfully",)  # mesaj confirmat pe 2captcha demo
FAILURE = ("incorrect", "try again", "failed", "error")


def check(browser) -> bool | None:
    """True = trecut, False = picat, None = niciun mesaj încă."""
    main = browser.page.locator("main")
    if main.count() == 0:  # ex. about:blank → nu așteptăm 30s după un <main> care nu există
        return None
    text = main.inner_text().lower()
    head = text[:600]  # mesajul de rezultat apare sus, lângă widget
    # succesul primul: JSON-ul afișat după succes conține "error-codes": [] (fals FAIL pe Turnstile)
    if any(s in head for s in SUCCESS):
        return True
    if any(s in head for s in FAILURE):
        return False
    return None


# ---------- verificare universală (orice site) ----------
import hashlib


def page_signature(browser) -> str:
    """Amprentă a stării vizibile: subtitlu nivel + hash al textului principal. Pentru „s-a schimbat?”."""
    try:
        main = browser.page.locator("main, body").first
        txt = main.inner_text()[:2000] if main.count() else ""
    except Exception:
        txt = ""
    return hashlib.md5(txt.encode()).hexdigest()


def advanced(browser, before_sig: str) -> bool | None:
    """True dacă provocarea a fost trecută, pe orice site:
    mesaj de succes explicit → True; mesaj de eșec → False; altfel: pagina s-a schimbat mult → True."""
    v = check(browser)            # 2captcha: mesaj explicit
    if v is not None:
        return v
    return page_signature(browser) != before_sig  # neal & restul: conținutul s-a schimbat
