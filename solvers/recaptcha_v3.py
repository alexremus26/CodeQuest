"""reCAPTCHA v3: invizibil, fără challenge — Google dă un scor pe baza comportamentului.
Agentul doar găsește butonul de trimitere și apasă; verificarea o face verifier-ul."""
from core.types import CaptchaType, Detection, Grounder, SolveResult, Solver
from solvers.base import click_label


class RecaptchaV3Solver(Solver):
    type = CaptchaType.RECAPTCHA_V3

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def solve(self, browser, det: Detection) -> SolveResult:
        browser.wait(2.0)  # lăsăm scriptul Google să se încarce și să observe pagina
        if not click_label(browser, self.grounder, "Check"):
            return SolveResult(success=False, steps=1, error="'Check' button not found")
        browser.wait(4.0)  # verificarea scorului se face pe server
        return SolveResult(success=False, steps=1)  # verdictul final vine din verifier
