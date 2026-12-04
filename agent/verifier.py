"""Verifică dacă CAPTCHA-ul a trecut, după mesajul afișat de pagină."""
SUCCESS = ("captcha is passed successfully",)  # mesaj confirmat pe 2captcha demo
FAILURE = ("incorrect", "try again", "failed", "error")


def check(browser) -> bool | None:
    """True = trecut, False = picat, None = niciun mesaj încă."""
    text = browser.page.locator("main").inner_text().lower()
    head = text[:600]  # mesajul de rezultat apare sus, lângă widget
    if any(s in head for s in FAILURE):
        return False
    if any(s in head for s in SUCCESS):
        return True
    return None
