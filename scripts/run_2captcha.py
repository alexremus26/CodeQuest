"""Rulează agentul pe toate cele 8 tipuri de pe 2captcha.com/demo.

    python -m scripts.run_2captcha              # toate
    python -m scripts.run_2captcha normal text  # doar unele

Variabile de mediu:
    HEADLESS=1      fără fereastră
    DEBUG=1         salvează fiecare apel Qwen cu box-ul desenat în runs/debug/
    GROUNDER=dom    folosește DomGrounder (test rapid, fără Qwen)
"""
import os
import sys

from agent.orchestrator import Orchestrator
from browser.session import Browser
from core.types import CaptchaType
from grounding.mock import DomGrounder
from grounding.qwen_vl import QwenGrounder
from perception.detector import MockDetector
from solvers.registry import init_solvers


def main():
    types = [CaptchaType(a) for a in sys.argv[1:]] or None
    with Browser(headless=os.getenv("HEADLESS") == "1") as b:
        grounder = DomGrounder(b.page) if os.getenv("GROUNDER") == "dom" else QwenGrounder()
        detector = MockDetector()       # TODO: înlocuit cu YoloDetector (omul C)
        init_solvers(grounder)
        results = Orchestrator(b, grounder, detector).run_demo(types)
    passed = sum(r.success for r in results.values())
    print(f"\n{passed}/{len(results)} trecute")


if __name__ == "__main__":
    main()
