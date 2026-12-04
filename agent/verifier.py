"""Verifică dacă CAPTCHA-ul a trecut, după mesajul afișat de pagină."""
SUCCESS = ("passed successfully", "captcha is passed", "success")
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
