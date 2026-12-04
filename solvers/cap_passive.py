"""PASSIVE capability: provocare invizibilă (ex. reCAPTCHA v3), pe ORICE site.

Nu există nimic vizibil de rezolvat: scriptul paginii dă un scor pe baza comportamentului.
Noi doar găsim butonul de trimis cu grounding și-l apăsăm, apoi lăsăm pagina să scoreze.
Verdictul îl dă `verifier.advanced()` din orchestrator.

Logica e mutată din `solvers/recaptcha_v3.py`, generalizată ca să caute mai multe etichete de buton.
Acțiuni doar prin pixeli/grounding, fără DOM.
"""
from __future__ import annotations

import time

from agent.capabilities import Capability, Challenge, Family
from core.types import Grounder, SolveResult
from solvers.base import click_label

SUBMIT_LABELS = ("Check", "Verify", "Submit")


class PassiveCapability(Capability):
    family = Family.PASSIVE

    def __init__(self, grounder: Grounder):
        self.grounder = grounder

    def solve(self, browser, grounder: Grounder, ch: Challenge) -> SolveResult:
        t0 = time.time()
        browser.wait(2.0)  # lăsăm scriptul (ex. Google) să se încarce și să observe pagina

        # ch.submit_label întâi (dacă detectorul l-a citit), apoi etichetele standard.
        tried = []
        if ch.submit_label:
            tried.append(ch.submit_label)
        tried += [l for l in SUBMIT_LABELS if l not in tried]

        clicked = None
        for lbl in tried:
            if click_label(browser, grounder, lbl):
                clicked = lbl
                break

        if clicked is None:
            return SolveResult(success=False, steps=1,
                               error="submit button not found",
                               duration=time.time() - t0)

        browser.wait(4.0)  # scorul se verifică pe server
        return SolveResult(success=False, answer=f"clicked+{clicked}", steps=1,
                           duration=time.time() - t0)
