"""CaptchaType → Solver. Fiecare om își înregistrează aici solverele reale."""
from core.types import CaptchaType, Detection, SolveResult, Solver


class MockSolver(Solver):
    def __init__(self, t: CaptchaType):
        self.type = t

    def solve(self, browser, det: Detection) -> SolveResult:
        return SolveResult(success=False, error="not implemented")


SOLVERS: dict[CaptchaType, Solver] = {t: MockSolver(t) for t in CaptchaType}


def register(solver: Solver) -> None:
    SOLVERS[solver.type] = solver


def get_solver(t: CaptchaType) -> Solver:
    return SOLVERS[t]
