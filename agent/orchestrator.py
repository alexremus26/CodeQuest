"""Bucla principală: navigare → detecție → alegere solver → rezolvare → verificare → retry."""
import time

from agent import navigator, verifier
from core.logger import log_attempt
from core.types import CaptchaType, Detection, Detector, Grounder, SolveResult
from solvers.registry import get_solver

MIN_CONF = 0.5


class Orchestrator:
    def __init__(self, browser, grounder: Grounder, detector: Detector, retries: int = 2):
        self.browser = browser
        self.grounder = grounder
        self.detector = detector
        self.retries = retries

    def identify(self, nav_hint: CaptchaType) -> Detection:
        """Detectorul decide tipul; dacă nu e sigur, folosim tipul link-ului ca prior."""
        dets = self.detector.detect(self.browser.screenshot())
        if dets and dets[0].conf >= MIN_CONF:
            return dets[0]
        return Detection(type=nav_hint, bbox=None, conf=0.0)

    def solve_current(self, nav_hint: CaptchaType) -> SolveResult:
        det = self.identify(nav_hint)
        solver = get_solver(det.type)
        result = SolveResult(success=False, error="no attempt")
        for attempt in range(1, self.retries + 2):
            t0 = time.time()
            try:
                result = solver.solve(self.browser, det)
            except Exception as e:  # un solver nu are voie să oprească tot agentul
                result = SolveResult(success=False, error=f"{type(e).__name__}: {e}")
            result.duration = time.time() - t0
            verdict = verifier.check(self.browser)
            if verdict is not None:
                result.success = verdict
            log_attempt(nav_hint.value, det.type.value, det.conf, result, attempt=attempt)
            if result.success or result.error == "not implemented":
                break
        return result

    def run_demo(self, types: list[CaptchaType] | None = None) -> dict[CaptchaType, SolveResult]:
        results = {}
        for t in types or list(navigator.TARGETS):
            label = navigator.TARGETS[t]
            self.browser.goto(navigator.DEMO_URL)
            if not navigator.open_link(self.browser, self.grounder, label):
                results[t] = SolveResult(success=False, error=f"link '{label}' not found")
                log_attempt(t.value, None, 0.0, results[t])
            else:
                results[t] = self.solve_current(t)
            status = "PASS" if results[t].success else f"FAIL ({results[t].error})"
            print(f"{t.value:14s} {self.browser.url:55s} {status}")
        return results
