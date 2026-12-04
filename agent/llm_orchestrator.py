"""Orchestrator agentic: un LLM local (Ollama) decide pașii, folosind modelele și solverele ca tool-uri.

    creier  : ChatOllama (qwen3 4B instruct)    → alege tool-ul următor
    ochi    : Qwen2.5-VL (grounding), YOLO      → apelați DIN tool-uri
    mâini   : solvere + Playwright              → apelați DIN tool-uri

Fallback: dacă agentul depășește limita de pași sau nu reușește, preia orchestratorul în cod.
Fiecare decizie a agentului se salvează în runs/agent_trace.jsonl (pentru prezentare).
"""
import json
import os
import time
from pathlib import Path

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent import navigator, verifier
from agent.orchestrator import Orchestrator
from core.logger import log_attempt
from core.types import CaptchaType, Detection, SolveResult
from solvers.base import click_label
from solvers.registry import get_solver

TRACE = Path("runs/agent_trace.jsonl")
# Varianta "instruct" (fără thinking). qwen3:4b simplu gândește mereu → ~100s+ per decizie.
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
TYPES = ", ".join(t.value for t in CaptchaType if t != CaptchaType.UNKNOWN)

SYSTEM = f"""You are a web agent that solves CAPTCHAs on demo pages. You only act through tools.

Standard procedure:
1. open_demo_page(label) to open the page you are asked for.
2. detect_captcha() to find out which CAPTCHA type is on the page.
3. solve_captcha(captcha_type) with the detected type. Known types: {TYPES}.
4. If it failed, click_element("Reset") and try solve_captcha again (at most 2 retries).
5. If the type is unknown or there is no dedicated solver, use read_text, click_element and type_text yourself.

Be brief. When finished, answer with exactly "DONE: PASS" or "DONE: FAIL"."""


class LLMOrchestrator:
    def __init__(self, browser, grounder, detector, model: str = LLM_MODEL, max_steps: int = 12):
        self.browser, self.grounder, self.detector = browser, grounder, detector
        self.max_steps = max_steps
        self.fallback = Orchestrator(browser, grounder, detector)
        self._last_det: Detection | None = None
        self._trace: list[dict] = []
        llm = ChatOllama(
            model=model, temperature=0,
            num_predict=256,                    # o decizie = un apel de tool, nu un eseu
            client_kwargs={"timeout": 45},      # LLM blocat → excepție → fallback pe codul determinist
        )
        self.tools = {t.name: t for t in self._tools()}
        self.llm = llm.bind_tools(list(self.tools.values()))

    def _run_agent(self, task: str) -> str:
        """Bucla ReAct: LLM alege tool → îl rulăm → rezultatul înapoi la LLM.
        Proprie, nu create_react_agent: LangGraph rulează tool-urile pe alt thread, iar Playwright sync nu permite."""
        msgs = [SystemMessage(SYSTEM), HumanMessage(task)]
        for _ in range(self.max_steps):
            ai = self.llm.invoke(msgs)
            msgs.append(ai)
            if not ai.tool_calls:
                return ai.content
            for c in ai.tool_calls:
                try:
                    out = self.tools[c["name"]].invoke(c["args"])
                except Exception as e:  # eroarea ajunge la LLM, care poate încerca altceva
                    out = f"error: {type(e).__name__}: {str(e)[:150]}"
                msgs.append(ToolMessage(str(out), tool_call_id=c["id"]))
        raise RuntimeError(f"agent exceeded {self.max_steps} steps")

    # ------------------------------------------------------------------ tools
    def _tools(self):
        b, g, orch = self.browser, self.grounder, self

        def traced(name, args, result):
            orch._trace.append({"tool": name, "args": args, "result": result})
            print(f"    🔧 {name}({args}) → {result}")
            return result

        @tool
        def open_demo_page(label: str) -> str:
            """Go to the 2captcha demo index and open the demo link with this exact text (e.g. 'Normal Captcha')."""
            b.goto(navigator.DEMO_URL)
            ok = navigator.open_link(b, g, label)
            return traced("open_demo_page", label, f"opened {b.url}" if ok else f"link '{label}' not found")

        @tool
        def detect_captcha() -> str:
            """Detect the CAPTCHA widget on the current page. Returns its type and confidence."""
            dets = orch.detector.detect(b.screenshot())
            if not dets:
                orch._last_det = None
                return traced("detect_captcha", "", json.dumps({"type": "none"}))
            d = orch._last_det = dets[0]
            return traced("detect_captcha", "", json.dumps({"type": d.type.value, "conf": round(d.conf, 2)}))

        @tool
        def solve_captcha(captcha_type: str) -> str:
            """Run the dedicated solver for a CAPTCHA type, then check the result. Returns success or the error."""
            try:
                t = CaptchaType(captcha_type)
            except ValueError:
                return traced("solve_captcha", captcha_type, f"unknown type; valid: {TYPES}")
            det = orch._last_det if orch._last_det and orch._last_det.type == t else Detection(t, None, 0.0)
            try:
                r = get_solver(t).solve(b, det)
            except Exception as e:
                r = SolveResult(success=False, error=f"{type(e).__name__}: {e}")
            verdict = verifier.check(b)
            ok = verdict if verdict is not None else r.success
            return traced("solve_captcha", captcha_type, json.dumps({"success": ok, "error": r.error}))

        @tool
        def click_element(description: str) -> str:
            """Find a visible element by its text or a short description (e.g. 'Reset', 'Check') and click it."""
            ok = click_label(b, g, description)
            b.wait(1.0)
            return traced("click_element", description, "clicked" if ok else "not found")

        @tool
        def type_text(text: str) -> str:
            """Type text with the keyboard into the currently focused field."""
            b.type(text)
            return traced("type_text", text, "typed")

        @tool
        def read_text(question: str) -> str:
            """Ask the vision model a question about the current screen (e.g. 'What is the instruction text?')."""
            if not hasattr(g, "ask"):
                return traced("read_text", question, "vision model not available")
            return traced("read_text", question, g.ask(b.screenshot(), question, max_tokens=80))

        @tool
        def check_result() -> str:
            """Check whether the page says the CAPTCHA was passed."""
            v = verifier.check(b)
            return traced("check_result", "", {True: "passed", False: "failed", None: "no result shown"}[v])

        @tool
        def classify_challenge() -> str:
            """Classify the puzzle inside the detected CAPTCHA (e.g. vowel_selection, rotated_letter). Call detect_captcha first."""
            from perception.classifier import classify

            img = b.screenshot()
            if orch._last_det and orch._last_det.bbox:  # extragere: crop pe widget-ul găsit de YOLO
                img = img.crop(orch._last_det.bbox.as_tuple())
            r = classify(img)
            return traced("classify_challenge", "", json.dumps({"challenge": r["class_key"], "conf": round(r["confidence"], 2)}))

        return [open_demo_page, detect_captcha, classify_challenge, solve_captcha, click_element, type_text,
                read_text, check_result]

    # ------------------------------------------------------------------ run
    def solve_one(self, t: CaptchaType) -> SolveResult:
        label = navigator.TARGETS[t]
        self._trace, self._last_det = [], None
        t0 = time.time()
        final, error = "", None
        try:
            final = self._run_agent(f"Open the '{label}' demo page and solve its CAPTCHA.")
        except Exception as e:  # prea mulți pași, timeout Ollama etc.
            error = f"{type(e).__name__}: {str(e)[:120]}"
            print(f"    ⚠ agent error: {error}")
        success = verifier.check(self.browser) is True  # adevărul vine din pagină, nu din ce zice LLM-ul
        result = SolveResult(success=success, steps=len(self._trace), duration=time.time() - t0, error=error)

        TRACE.parent.mkdir(parents=True, exist_ok=True)
        with TRACE.open("a") as f:
            f.write(json.dumps({"captcha": t.value, "success": success, "final": final,
                                "error": error, "steps": self._trace}, default=str) + "\n")
        log_attempt(t.value, self._last_det.type.value if self._last_det else None,
                    self._last_det.conf if self._last_det else 0.0, result, orchestrator="llm")

        if not success:  # plasă de siguranță: pipeline-ul determinist
            print("    ↩ fallback: orchestrator în cod")
            self.browser.goto(navigator.DEMO_URL)
            if navigator.open_link(self.browser, self.grounder, label):
                result = self.fallback.solve_current(t)
        return result

    def run_demo(self, types: list[CaptchaType] | None = None) -> dict[CaptchaType, SolveResult]:
        results = {}
        for t in types or list(navigator.TARGETS):
            print(f"\n▶ {t.value}")
            results[t] = self.solve_one(t)
            print(f"{t.value:14s} {self.browser.url:55s} {'PASS' if results[t].success else 'FAIL'}")
        return results
