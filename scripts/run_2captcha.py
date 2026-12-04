"""Rulează agentul pe toate cele 8 tipuri de pe 2captcha.com/demo.

    python -m scripts.run_2captcha              # toate
    python -m scripts.run_2captcha normal text  # doar unele
"""
import os
import sys

from agent.orchestrator import Orchestrator
from browser.session import Browser
from core.types import CaptchaType
from grounding.mock import DomGrounder
from perception.detector import MockDetector
from solvers.registry import init_solvers


def main():
    types = [CaptchaType(a) for a in sys.argv[1:]] or None
    with Browser(headless=os.getenv("HEADLESS") == "1") as b:
        grounder = DomGrounder(b.page)  # TODO: înlocuit cu QwenGrounder (omul B)
        detector = MockDetector()       # TODO: înlocuit cu YoloDetector (omul C)
        init_solvers(grounder)
        results = Orchestrator(b, grounder, detector).run_demo(types)
    passed = sum(r.success for r in results.values())
    print(f"\n{passed}/{len(results)} trecute")


if __name__ == "__main__":
    main()
