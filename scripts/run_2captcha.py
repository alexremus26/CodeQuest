"""Rulează agentul pe toate cele 8 tipuri de pe 2captcha.com/demo.

    python -m scripts.run_2captcha              # toate
    python -m scripts.run_2captcha normal text  # doar unele

Variabile de mediu:
    HEADLESS=1      fără fereastră
    DEBUG=1         salvează fiecare apel Qwen cu box-ul desenat în runs/debug/
    GROUNDER=dom    folosește DomGrounder (test rapid, fără Qwen)
    ORCH=llm        orchestrator agentic (LangGraph + Ollama), cu fallback pe cel în cod
    KEEP_OPEN=1     browserul rămâne deschis la final, până apeși Enter
"""
import os
import sys
from pathlib import Path

from agent.orchestrator import Orchestrator
from browser.session import Browser
from core.types import CaptchaType
from grounding.mock import DomGrounder
from grounding.qwen_vl import QwenGrounder
from perception.detector import MockDetector, YoloDetector
from solvers.registry import init_solvers


def main():
    types = [CaptchaType(a) for a in sys.argv[1:]] or None
    # modelele se încarcă ÎNAINTE de browser, altfel fereastra stă albă ~25s și pare blocată
    print("Încarc modelele...", flush=True)
    qwen = None if os.getenv("GROUNDER") == "dom" else QwenGrounder()
    detector = YoloDetector() if Path("weights/yolo_widgets.pt").exists() else MockDetector()
    print("Modele gata, pornesc browserul.", flush=True)
    with Browser(headless=os.getenv("HEADLESS") == "1") as b:
        grounder = qwen or DomGrounder(b.page)
        init_solvers(grounder)
        if os.getenv("ORCH") == "llm":
            from agent.llm_orchestrator import LLMOrchestrator
            orch = LLMOrchestrator(b, grounder, detector)
        else:
            orch = Orchestrator(b, grounder, detector)
        results = orch.run_demo(types)
        if os.getenv("KEEP_OPEN") == "1":
            input("\nBrowserul e deschis. Apasă Enter ca să închizi...")
    passed = sum(r.success for r in results.values())
    print(f"\n{passed}/{len(results)} trecute")


if __name__ == "__main__":
    main()
