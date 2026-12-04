"""Testează un singur solver direct pe pagina lui de pe 2captcha (fără navigare, fără registry).

    python -m scripts.try_solver text solvers.text:TextSolver --n 3
    python -m scripts.try_solver turnstile solvers.turnstile:TurnstileSolver --n 3 --show

Rulează sub gpu_lock (un singur test greu odată). Rezultatele: runs/try_<tip>.jsonl, imagini în runs/debug/.
"""
import argparse
import importlib
import json
import os
import time
from pathlib import Path

from scripts.gpu_lock import gpu_lock

SLUGS = {
    "normal": "normal", "click": "clickcaptcha", "rotate": "rotatecaptcha", "text": "text",
    "turnstile": "cloudflare-turnstile", "recaptcha_v2": "recaptcha-v2", "recaptcha_v3": "recaptcha-v3",
    "mtcaptcha": "mtcaptcha",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("type", choices=SLUGS)
    ap.add_argument("solver", help="modul:Clasa, ex. solvers.text:TextSolver")
    ap.add_argument("--n", type=int, default=3, help="câte încercări independente (pagină reîncărcată)")
    ap.add_argument("--show", action="store_true", help="browser vizibil")
    a = ap.parse_args()
    os.environ.setdefault("DEBUG", "1")

    from agent import verifier
    from browser.session import Browser
    from core.types import CaptchaType, Detection
    from grounding.qwen_vl import QwenGrounder

    mod, cls = a.solver.split(":")
    with gpu_lock():
        grounder = QwenGrounder()
        solver = getattr(importlib.import_module(mod), cls)(grounder)
        out = Path(f"runs/try_{a.type}.jsonl")
        out.parent.mkdir(exist_ok=True)
        passed = 0
        with Browser(headless=not a.show) as b:
            for i in range(a.n):
                b.goto(f"https://2captcha.com/demo/{SLUGS[a.type]}")
                b.wait(2)
                t0 = time.time()
                try:
                    r = solver.solve(b, Detection(CaptchaType(a.type), None, 0.0))
                    err, ans = r.error, r.answer
                except Exception as e:
                    err, ans = f"{type(e).__name__}: {e}", None
                ok = verifier.check(b) is True
                passed += ok
                row = {"i": i, "pass": ok, "answer": ans, "error": err, "sec": round(time.time() - t0, 1)}
                print(json.dumps(row, default=str), flush=True)
                with out.open("a") as f:
                    f.write(json.dumps({"type": a.type, **row}, default=str) + "\n")
        print(f"\n{a.type}: {passed}/{a.n} PASS")


if __name__ == "__main__":
    main()
