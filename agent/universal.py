"""Agentul universal: o singură buclă care merge pe ORICE site.

  pentru fiecare pas:
    detect() → Challenge (familie)  → capability.solve()  → verificare (pagina s-a schimbat/mesaj succes)
  se oprește când nu mai e provocare, s-a blocat de 2 ori, sau atinge max_steps.

Nu depinde de un anumit site: navigarea (dacă e nevoie) e separată, verificarea e universală.
"""
from __future__ import annotations

import json
from pathlib import Path

from agent import capabilities as caps
from agent import verifier
from core.types import SolveResult
from perception.detect import detect

DBG = Path("runs/universal")


class UniversalAgent:
    def __init__(self, browser, grounder, debug: bool = True):
        self.b, self.g = browser, grounder
        caps.init_capabilities(grounder)
        self.debug = debug
        self._n = 0

    def step(self) -> tuple[str, bool]:
        """Un pas: detectează, rezolvă, verifică. Întoarce (descriere, a_avansat)."""
        ch = detect(self.b, self.g)
        cap = caps.get(ch.family)
        if self.debug:
            DBG.mkdir(parents=True, exist_ok=True)
            self.b.screenshot().save(DBG / f"{self._n:02d}_{ch.family}.png")
        print(f"  detect: {ch.family} target={ch.target!r} conf={ch.conf:.2f}", flush=True)
        if cap is None or ch.family in (caps.Family.UNKNOWN,):
            return f"{ch.family}: nicio capability", False
        before = verifier.page_signature(self.b)
        try:
            res = cap.solve(self.b, self.g, ch)
        except Exception as e:
            return f"{ch.family}: EROARE {type(e).__name__}: {str(e)[:80]}", False
        self.b.wait(2.0)
        self._n += 1
        adv = verifier.advanced(self.b, before)
        return f"{ch.family} target={ch.target!r} → {'avansat' if adv else 'blocat'}", bool(adv)

    def run(self, max_steps: int = 10) -> list[str]:
        log, stuck = [], 0
        for _ in range(max_steps):
            desc, adv = self.step()
            log.append(desc)
            print(f"    {desc}", flush=True)
            if adv:
                stuck = 0
            else:
                stuck += 1
                if stuck >= 2:
                    break
        return log
