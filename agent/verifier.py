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
