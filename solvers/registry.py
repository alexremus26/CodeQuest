"""CaptchaType → Solver. Fiecare om își adaugă solverele reale în `init_solvers`."""
from core.types import CaptchaType, Detection, Grounder, SolveResult, Solver


class MockSolver(Solver):
    def __init__(self, t: CaptchaType):
        self.type = t

    def solve(self, browser, det: Detection) -> SolveResult:
        return SolveResult(success=False, error="not implemented")


SOLVERS: dict[CaptchaType, Solver] = {t: MockSolver(t) for t in CaptchaType}


def register(solver: Solver) -> None:
    SOLVERS[solver.type] = solver


def init_solvers(grounder: Grounder) -> None:
    """Înregistrează solverele reale. Adăugați-le pe ale voastre aici."""
    from solvers.normal import NormalSolver
    from solvers.recaptcha_v3 import RecaptchaV3Solver
    from solvers.rotate import RotateSolver
    from solvers.text import TextSolver
    from solvers.mtcaptcha import MTCaptchaSolver
    from solvers.turnstile import TurnstileSolver
    from solvers.click import ClickSolver
    from solvers.recaptcha_v2 import RecaptchaV2Solver

    register(RecaptchaV3Solver(grounder))
    register(NormalSolver(grounder))
    register(RotateSolver(grounder))
    register(TextSolver(grounder))
    register(MTCaptchaSolver(grounder))
    register(TurnstileSolver(grounder))
    register(ClickSolver(grounder))
    register(RecaptchaV2Solver(grounder))


def get_solver(t: CaptchaType) -> Solver:
    return SOLVERS[t]
